//! `fem.ref.probe`: values of the fields at points.
//!
//! ```toml
//! [[postprocessor]]
//! use = "fem.ref.probe@^1"
//! params = { points = [["0.5 m", "0.25 m"]] }
//! ```
//!
//! The scalars are called `<field>[<point>]`, and
//! `<field>[<point>][<component>]` for vector fields. The field is the
//! Lagrange interpolant that its number of dofs per cell belongs to.

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

use fem_mesh::{RefCell, RefCellRegistry};
use fem_module_rt::{
    CellNodes, Cx, ErrorCode, ErrorObject, Module, Obj, Reply, Res, Stop, bad_param, codes, fail,
};
use fem_space::{BasisTable, Element, Lagrange};
use fem_units::Unit;
use serde_json::{Map, Value, json};
use std::sync::Arc;

/// How far outside the reference cell a point still counts as inside.
const EDGE: f64 = 1e-9;

/// A point where a discontinuous field has more than one value.
const ON_A_SIDE: ErrorCode = ErrorCode("fem.ref.probe.on_a_side");

/// The module.
#[derive(Debug, Default)]
pub struct Probe {
    points: Vec<Vec<f64>>,
    unit: Option<Unit>,
}

/// `0.5`, or `"0.5 m"`.
fn length(v: &Value) -> Option<(f64, Option<Unit>)> {
    let Some(s) = v.as_str() else {
        return Some((v.as_f64()?, None));
    };
    let (x, u) = s.trim().split_once(' ').unwrap_or((s.trim(), "1"));
    Some((x.parse().ok()?, Some(u.trim().parse().ok()?)))
}

/// One block of cells: the geometry and the cells' nodes.
struct Block<'a> {
    refcell: Arc<RefCell>,
    geometry: Lagrange,
    nodes: usize,
    conn: &'a [i32],
}

fn wrong(e: impl std::fmt::Display) -> ErrorObject {
    fail(codes::HOST_MODULE_ERROR, e.to_string())
}

fn blocks<'a>(mesh: &Obj<'a>) -> Res<Vec<Block<'a>>> {
    let reg = RefCellRegistry::builtin();
    let list = mesh.meta()["cell_blocks"].as_array();
    let mut out = Vec::new();
    for (b, m) in list.into_iter().flatten().enumerate() {
        let name = m["cell_type"].as_str().unwrap_or_default();
        let (id, _, _) = reg.resolve(name).map_err(wrong)?;
        let order = m["order"].as_u64().unwrap_or(1) as u8;
        let geometry = Lagrange::new(id, order).map_err(wrong)?;
        out.push(Block {
            refcell: reg.get(id).clone(),
            nodes: geometry.ndofs(),
            geometry,
            conn: mesh.i32(&format!("blocks/{b}/connectivity"))?,
        });
    }
    Ok(out)
}

/// Solves the 1x1 to 3x3 system `j d = r` (Cramer's rule).
fn small_solve(dim: usize, j: &[[f64; 3]; 3], r: &[f64; 3]) -> Option<[f64; 3]> {
    let mut m = *j;
    let mut r = *r;
    for k in dim..3 {
        m[k] = [0.0; 3];
        m[k][k] = 1.0;
        r[k] = 0.0;
        for row in m.iter_mut().take(dim) {
            row[k] = 0.0;
        }
    }
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(&m);
    if d == 0.0 || !d.is_finite() {
        return None;
    }
    let mut out = [0.0; 3];
    for c in 0..3 {
        let mut n = m;
        for (row, r) in n.iter_mut().zip(r) {
            row[c] = r;
        }
        out[c] = det(&n) / d;
    }
    Some(out)
}

/// How far a reference point lies outside its cell.
fn outside(cell: &str, x: &[f64; 3]) -> f64 {
    let low = -x[0].min(x[1]).min(x[2]);
    let high = match cell {
        "tri" => (x[0] + x[1] - 1.0).max(x[2]),
        "tet" => x[0] + x[1] + x[2] - 1.0,
        "wedge" => (x[0] + x[1] - 1.0).max(x[2] - 1.0),
        "pyramid" => (x[0] + x[2] - 1.0).max(x[1] + x[2] - 1.0),
        _ => x[0].max(x[1]).max(x[2]) - 1.0,
    };
    low.max(high)
}

impl Block<'_> {
    /// Reference coordinates of `p` in a cell with these corner points.
    fn locate(
        &self,
        dim: usize,
        x: &[[f64; 3]],
        p: &[f64; 3],
        t: &mut BasisTable,
    ) -> Option<[f64; 3]> {
        let n = self.refcell.vertices.len() as f64;
        let mut xi = [0.0; 3];
        for v in &self.refcell.vertices {
            for (a, b) in xi.iter_mut().zip(v) {
                *a += b / n;
            }
        }
        for _ in 0..30 {
            self.geometry.tabulate(&[xi], 1, t).ok()?;
            let mut r = *p;
            let mut j = [[0.0; 3]; 3];
            for (i, x) in x.iter().enumerate() {
                for a in 0..3 {
                    r[a] -= t.value(0, i) * x[a];
                    for (b, j) in j[a].iter_mut().enumerate().take(dim) {
                        *j += t.deriv(0, i, b) * x[a];
                    }
                }
            }
            let d = small_solve(dim, &j, &r)?;
            for (x, d) in xi.iter_mut().zip(d) {
                *x += d;
            }
            let step = d.iter().fold(0.0f64, |m, d| m.max(d.abs()));
            if step < 1e-13 {
                return Some(xi);
            }
            // Far away: not in this cell.
            if step > 1e3 {
                return None;
            }
        }
        (outside(&self.refcell.name, &xi) <= EDGE).then_some(xi)
    }

    /// The Lagrange basis with `n` functions at `xi`.
    fn basis(&self, n: usize, xi: [f64; 3]) -> Res<Vec<f64>> {
        if n == 1 {
            return Ok(vec![1.0]);
        }
        let order = self.refcell.order_with_nodes(n).ok_or_else(|| {
            wrong(format!(
                "a {} with {n} basis functions is no Lagrange element; probe only knows those",
                self.refcell.name
            ))
        })?;
        let mut t = BasisTable::default();
        Lagrange::on(self.refcell.clone(), order)
            .and_then(|e| e.tabulate(&[xi], 0, &mut t))
            .map_err(wrong)?;
        Ok(t.values)
    }
}

impl Module for Probe {
    fn configure(&mut self, p: &Value) -> Res<()> {
        for (k, x) in p["points"].as_array().into_iter().flatten().enumerate() {
            let mut point = Vec::new();
            for v in x.as_array().into_iter().flatten() {
                let bad = |why: &str| bad_param(&format!("points[{k}]"), format!("{v}: {why}"));
                let (x, u) = length(v).ok_or_else(|| bad("write a length such as \"0.5 m\""))?;
                if let Some(u) = u {
                    if self.unit.is_some_and(|w| w != u) {
                        return Err(bad("all coordinates need one unit"));
                    }
                    self.unit = Some(u);
                }
                point.push(x);
            }
            self.points.push(point);
        }
        if self.points.is_empty() {
            return Err(bad_param("points", "at least one point is required"));
        }
        Ok(())
    }

    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        if operation != "run" {
            return Err(fem_module_rt::no_operation(operation));
        }
        let mesh = cx.input("mesh")?;
        let space = cx.input("space")?;
        let solution = cx.input("solution")?;
        let u = solution.f64("values")?;
        let field = cx.param("field").as_str().unwrap_or("u");
        let number = |m: &Value| m.as_u64().unwrap_or(1) as usize;
        let (dim, gdim) = (number(&mesh.meta()["dim"]), number(&mesh.meta()["gdim"]));
        if dim != gdim {
            return Err(wrong(format!(
                "probe needs a mesh that fills its space; this one is {dim}D in {gdim}D"
            )));
        }
        let unit = mesh.unit("points").and_then(|u| u.parse::<Unit>().ok());
        if let (Some(a), Some(b)) = (self.unit, unit) {
            if a != b {
                return Err(fail(
                    codes::UNITS_MISMATCH,
                    format!("params.points are in {a}, the mesh is in {b}"),
                ));
            }
        }
        let nc = number(&space.meta()["block_size"]);
        let coords = mesh.f64("points")?;
        let blocks = blocks(mesh)?;
        let dofs = CellNodes::read(space)?;
        // No cell shares a node with another: a discontinuous field.
        let own = dofs.count() == number(&space.meta()["num_nodes"]);
        let mut said = Vec::new();
        let mut scalars = Map::new();
        let mut units = Map::new();
        let unit = solution.unit("values").filter(|u| *u != "1");
        for (k, p) in self.points.iter().enumerate() {
            if p.len() != gdim {
                return Err(bad_param(
                    &format!("points[{k}]"),
                    format!("{} coordinates on a {gdim}D mesh", p.len()),
                ));
            }
            let mut x = [0.0; 3];
            x[..gdim].copy_from_slice(p);
            let (b, c, xi, first) =
                find(&blocks, dim, coords, &x, (0, cx.stop()))?.ok_or_else(|| {
                    bad_param(
                        &format!("points[{k}]"),
                        format!("{p:?} lies outside the mesh"),
                    )
                })?;
            let d = dofs.cell(first + c);
            if own {
                let other = find(&blocks, dim, coords, &x, (first + c + 1, cx.stop()))?;
                if let Some((_, k2, _, f2)) = other {
                    let (a, b) = (first + c, f2 + k2);
                    said.push(format!(
                        "points[{k}] is on the side of the cells {a} and {b}, where {field} may have a value in each; the probe takes that of cell {a}"
                    ));
                }
            }
            let phi = blocks[b].basis(d.len(), xi)?;
            for s in 0..nc {
                let v: f64 = phi
                    .iter()
                    .enumerate()
                    .map(|(i, n)| n * u[d[i] as usize * nc + s])
                    .sum();
                let name = match nc {
                    1 => format!("{field}[{k}]"),
                    _ => format!("{field}[{k}][{s}]"),
                };
                if let Some(u) = unit {
                    units.insert(name.clone(), json!(u));
                }
                scalars.insert(name, json!(v));
            }
        }
        let reply = Reply::new()
            .value("scalars", Value::Object(scalars))
            .value("scalar_units", Value::Object(units));
        let all = said.into_iter();
        Ok(all.fold(reply, |r, w| r.warning(ON_A_SIDE, w)))
    }
}

/// A cell: block, cell in it, reference point, and the number of cells in
/// the blocks before.
type Found = (usize, usize, [f64; 3], usize);

/// The first cell from number `from` on that holds `p`.
fn find(
    blocks: &[Block<'_>],
    dim: usize,
    coords: &[f64],
    p: &[f64; 3],
    (from, stop): (usize, Stop<'_>),
) -> Res<Option<Found>> {
    let mut t = BasisTable::default();
    let mut first = 0;
    for (b, blk) in blocks.iter().enumerate() {
        for (c, nodes) in blk.conn.chunks_exact(blk.nodes).enumerate() {
            stop.at(c)?;
            if first + c < from {
                continue;
            }
            let at = |n: &i32| {
                let n = *n as usize * 3;
                [coords[n], coords[n + 1], coords[n + 2]]
            };
            // Bounding box, widened for curved sides.
            let near = (0..dim).all(|a| {
                let (lo, hi) = nodes.iter().fold((f64::MAX, f64::MIN), |(lo, hi), n| {
                    let x = at(n)[a];
                    (lo.min(x), hi.max(x))
                });
                let pad = 0.25 * (hi - lo) + f64::EPSILON;
                p[a] >= lo - pad && p[a] <= hi + pad
            });
            if !near {
                continue;
            }
            let x: Vec<[f64; 3]> = nodes.iter().map(at).collect();
            if let Some(xi) = blk.locate(dim, &x, p, &mut t) {
                if outside(&blk.refcell.name, &xi) <= EDGE {
                    return Ok(Some((b, c, xi, first)));
                }
            }
        }
        first += blk.conn.len() / blk.nodes;
    }
    Ok(None)
}

fem_module_rt::export_module!(Probe);

#[cfg(test)]
mod tests {
    use super::*;
    use fem_module_rt::Out;
    use fem_module_rt::testing::Loaded;

    /// One skewed quad and one triangle beside it.
    fn mesh() -> Out {
        let points = [[0.0, 0.0], [2.0, 0.0], [0.5, 1.0], [2.0, 2.0], [4.0, 0.0]];
        Out::new(
            "Mesh",
            json!({"dim": 2, "gdim": 2, "node_ordering": "pxf-1",
                   "cell_blocks": [{"cell_type": "quad"}, {"cell_type": "tri"}]}),
        )
        .f64(
            "points",
            &[5, 3],
            Some("m"),
            points.iter().flat_map(|p| [p[0], p[1], 0.0]).collect(),
        )
        .i32("blocks/0/connectivity", &[1, 4], vec![0, 1, 2, 3])
        .i32("blocks/1/connectivity", &[1, 3], vec![1, 4, 3])
    }

    fn space(nc: i32) -> Out {
        // Node numbers, whatever the block size.
        Out::new(
            "DofMap",
            json!({"num_nodes": 5, "num_dofs": 5 * nc, "block_size": nc}),
        )
        .i64("offsets", &[3], vec![0, 4, 7])
        .i32("nodes", &[7], vec![0, 1, 2, 3, 1, 4, 3])
    }

    fn run(p: Value, nc: i32, u: Vec<f64>) -> Res<Value> {
        let mut m = Loaded::<Probe>::new(json!({ "points": p }))?;
        let n = u.len();
        let u = Out::new("Solution", json!({})).f64("values", &[n], Some("1"), u);
        let inputs = vec![("solution", u), ("mesh", mesh()), ("space", space(nc))];
        Ok(m.run("run", json!({"field": "u"}), inputs)?.json["scalars"].clone())
    }

    #[test]
    fn a_linear_field_is_exact_in_every_cell() {
        // u = 1 + 2 x + 3 y at the nodes.
        let u = vec![1.0, 5.0, 5.0, 11.0, 9.0];
        let p = json!([["1.2 m", "0.7 m"], ["3 m", "0.5 m"], ["2 m", "2 m"]]);
        let s = run(p, 1, u).unwrap();
        for (k, want) in [5.5, 8.5, 11.0].iter().enumerate() {
            let v = s[format!("u[{k}]")].as_f64().unwrap();
            assert!((v - want).abs() < 1e-12, "{k}: {v} vs {want}");
        }
        assert_eq!(s.as_object().unwrap().len(), 3);
    }

    #[test]
    fn components_have_their_own_names() {
        // (x, y).
        let u = vec![0.0, 0.0, 2.0, 0.0, 0.5, 1.0, 2.0, 2.0, 4.0, 0.0];
        let s = run(json!([[1.0, 0.5]]), 2, u).unwrap();
        assert!((s["u[0][0]"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        assert!((s["u[0][1]"].as_f64().unwrap() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn bad_points_are_errors() {
        for (p, why) in [
            (json!([["5 m", "5 m"]]), "outside"),
            (json!([["1 cm", "1 cm"]]), "mesh is in"),
            (json!([["1 m"]]), "coordinates"),
            (json!([["1 m", "far"]]), "length"),
        ] {
            let e = run(p, 1, vec![0.0; 5]).unwrap_err();
            assert!(e.message.contains(why), "{}", e.message);
        }
    }

    #[test]
    fn a_cancelled_call_ends() {
        let mut m = Loaded::<Probe>::new(json!({"points": [["1 m", "0.5 m"]]})).unwrap();
        m.cancelled = true;
        let u = Out::new("Solution", json!({})).f64("values", &[5], Some("1"), vec![0.0; 5]);
        let inputs = vec![("solution", u), ("mesh", mesh()), ("space", space(1))];
        let e = m.run("run", json!({"field": "u"}), inputs);
        assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
    }
}
