//! `fem.ref.lagrange_dg`: the Lagrange basis with every dof inside its
//! cell, so that nothing ties neighbours together (continuity L2). Order 0
//! is one constant per cell.

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

use fem_mesh::RefCellRegistry;
use fem_module_rt::{Cx, Module, Out, Reply, Res, Stop, bad_param, codes, fail};
use fem_space::{BasisTable, Element, Lagrange};
use serde_json::json;

const MAX_ORDER: u64 = 4;

/// The module.
#[derive(Debug, Default)]
pub struct LagrangeDg;

/// One element of the family.
struct Dg {
    cell: String,
    order: u8,
    dim: usize,
    /// None for order 0.
    basis: Option<Lagrange>,
    points: Vec<[f64; 3]>,
}

impl Dg {
    fn new(cx: &Cx<'_>) -> Res<Dg> {
        let cell = cx.param("cell_type").as_str().unwrap_or_default();
        let order =
            cx.param("order")
                .as_u64()
                .filter(|p| *p <= MAX_ORDER)
                .ok_or_else(|| bad_param("order", format!("0 to {MAX_ORDER}")))? as u8;
        let reg = RefCellRegistry::builtin();
        let bad = |e: String| bad_param("cell_type", format!("{cell:?}: {e}"));
        let (id, _, _) = reg.resolve(cell).map_err(|e| bad(e.to_string()))?;
        let refcell = reg.get(id).clone();
        let (basis, points) = if order == 0 {
            let n = refcell.vertices.len() as f64;
            let mut c = [0.0; 3];
            for v in &refcell.vertices {
                for (c, x) in c.iter_mut().zip(v) {
                    *c += x / n;
                }
            }
            (None, vec![c])
        } else {
            let l = Lagrange::new(id, order).map_err(|e| bad(e.to_string()))?;
            let p = l.layout().points.clone();
            (Some(l), p)
        };
        Ok(Dg {
            cell: refcell.name.clone(),
            order,
            dim: refcell.dim as usize,
            basis,
            points,
        })
    }

    fn describe(&self) -> Out {
        let n = self.points.len();
        let flat = |p: &[f64; 3]| p[..self.dim].to_vec();
        Out::new(
            "ElementSpec",
            json!({
                "family": "Lagrange",
                "order": self.order,
                "cell_type": self.cell,
                "value_shape": [],
                "dofs_per_entity": {"vertex": 0, "edge": 0, "face": 0, "cell": n},
                "continuity": "L2",
                "mapping": "identity",
            }),
        )
        .f64(
            "ref_dof_points",
            &[n, self.dim],
            Some("1"),
            self.points.iter().flat_map(flat).collect(),
        )
    }

    fn tabulate(&self, pts: &[[f64; 3]], nderiv: u8, stop: Stop<'_>) -> Res<Out> {
        let (q, n) = (pts.len(), self.points.len());
        let (values, derivs) = match &self.basis {
            None => (vec![1.0; q], vec![0.0; q * self.dim]),
            Some(l) => {
                let (mut values, mut derivs) = (Vec::new(), Vec::new());
                let mut t = BasisTable::default();
                for some in pts.chunks(4096) {
                    stop.check()?;
                    l.tabulate(some, nderiv, &mut t)
                        .map_err(|e| fail(codes::HOST_MODULE_ERROR, e.to_string()))?;
                    values.extend_from_slice(&t.values);
                    derivs.extend_from_slice(&t.derivs);
                }
                (values, derivs)
            }
        };
        let id = format!("dg.{}.{}", self.cell, self.order);
        let out = Out::new("BasisTable", json!({ "element_id": id })).f64(
            "values",
            &[q, n],
            Some("1"),
            values,
        );
        Ok(if nderiv > 0 {
            out.f64("derivs", &[q, n, self.dim], Some("1"), derivs)
        } else {
            out
        })
    }
}

impl Module for LagrangeDg {
    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        match operation {
            "describe" => Ok(Reply::new().output("spec", Dg::new(cx)?.describe())),
            "tabulate" => {
                let e = Dg::new(cx)?;
                let nderiv = cx.param("nderiv").as_u64().unwrap_or(0);
                if nderiv > 1 {
                    return Err(bad_param("nderiv", "0 or 1"));
                }
                let pts: Vec<[f64; 3]> = cx
                    .input("points")?
                    .f64("values")?
                    .chunks_exact(e.dim)
                    .map(|p| {
                        let mut x = [0.0; 3];
                        x[..e.dim].copy_from_slice(p);
                        x
                    })
                    .collect();
                Ok(Reply::new().output("table", e.tabulate(&pts, nderiv as u8, cx.stop())?))
            }
            _ => Err(fem_module_rt::no_operation(operation)),
        }
    }
}

fem_module_rt::export_module!(LagrangeDg);

#[cfg(test)]
mod tests {
    use super::*;
    use fem_module_rt::testing::Loaded;

    const CELLS: [&str; 7] = ["line", "tri", "quad", "tet", "hex", "wedge", "pyramid"];

    fn points(v: Vec<f64>, dim: usize) -> Out {
        Out::new("Array", json!({})).f64("values", &[v.len() / dim, dim], Some("1"), v)
    }

    #[test]
    fn unisolvent_and_discontinuous() {
        let mut m = Loaded::<LagrangeDg>::new(json!({})).unwrap();
        for cell in CELLS {
            for order in 0..=4 {
                let p = json!({"cell_type": cell, "order": order, "nderiv": 1});
                let d = m.run("describe", p.clone(), vec![]).unwrap();
                let s = d.output("spec");
                assert_eq!(s.meta()["continuity"], "L2");
                let shape = s.shape("ref_dof_points").unwrap().to_vec();
                assert_eq!(s.meta()["dofs_per_entity"]["cell"], shape[0]);
                let x = s.f64("ref_dof_points").unwrap().to_vec();
                let t = m
                    .run("tabulate", p, vec![("points", points(x, shape[1]))])
                    .unwrap();
                let t = t.output("table");
                // Basis function i is 1 at point i and 0 at the others.
                for (k, v) in t.f64("values").unwrap().iter().enumerate() {
                    let want = f64::from(k / shape[0] == k % shape[0]);
                    assert!((v - want).abs() < 1e-10, "{cell} {order}: {v}");
                }
                // The basis sums to 1, so its derivatives sum to 0.
                let dv = t.f64("derivs").unwrap();
                for q in 0..shape[0] {
                    for a in 0..shape[1] {
                        let s: f64 = (0..shape[0])
                            .map(|i| dv[(q * shape[0] + i) * shape[1] + a])
                            .sum();
                        assert!(s.abs() < 1e-9, "{cell} {order}: {s}");
                    }
                }
            }
        }
    }

    #[test]
    fn refuses_what_it_does_not_have() {
        let mut m = Loaded::<LagrangeDg>::new(json!({})).unwrap();
        for p in [
            json!({"cell_type": "tri", "order": 5}),
            json!({"cell_type": "blob", "order": 1}),
        ] {
            assert!(m.run("describe", p, vec![]).is_err());
        }
    }

    #[test]
    fn a_cancelled_call_ends() {
        let mut m = Loaded::<LagrangeDg>::new(json!({})).unwrap();
        m.cancelled = true;
        let p = json!({"cell_type": "quad", "order": 1, "nderiv": 1});
        let e = m.run("tabulate", p, vec![("points", points(vec![0.5; 2], 2))]);
        assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
    }
}
