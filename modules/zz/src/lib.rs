//! `fem.ref.zz`: where a solution is still wrong, after O. C. Zienkiewicz
//! and J. Z. Zhu, "A simple error estimator and adaptive procedure for
//! practical engineering analysis", Int. J. Numer. Meth. Engng. 24 (1987).
//!
//! The gradient of a continuous solution jumps between cells. Its averages
//! at the nodes, weighted with the size of the cells, make a smoother one,
//! which is closer to the true gradient. The difference of the two, in the
//! L2 norm of a cell, is the error of that cell. All are given relative to
//! the norm of the whole gradient, so they have no unit and a tolerance of
//! 0.05 is five percent.
//!
//! The averages stay within the cells of one tag: across the border of two
//! materials the gradient may well jump.

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

use std::collections::HashMap;

use fem_mesh::RefCellRegistry;
use fem_module_rt::{CellDofs, Cx, ErrorObject, Module, Out, Reply, Res, codes, fail};
use fem_space::{BasisTable, Element, Lagrange};
use serde_json::{Map, Value, json};

/// The module.
#[derive(Debug, Default)]
pub struct Zz;

fn wrong(e: impl std::fmt::Display) -> ErrorObject {
    fail(codes::HOST_MODULE_ERROR, e.to_string())
}

/// Basis functions and derivatives of a cell type, at its nodes and at the
/// points of a rule.
struct Tables {
    /// Geometry and solution at the nodes of the solution.
    nodes: (BasisTable, BasisTable),
    /// Both at the points of the rule.
    points: (BasisTable, BasisTable),
    weights: Vec<f64>,
}

/// Points and weights of a block's cells with everything needed there.
struct Block<'a> {
    tables: Tables,
    conn: &'a [i32],
    tags: Option<&'a [i32]>,
    width: usize,
}

impl Block<'_> {
    fn len(&self) -> usize {
        self.conn.len() / self.width
    }

    fn tag(&self, c: usize) -> i32 {
        self.tags.map_or(0, |t| t[c])
    }
}

/// Gradients of the components at point `q`, and the size of the cell map
/// there (length, area or volume per reference one).
fn gradient(
    (geometry, basis): (&BasisTable, &BasisTable),
    q: usize,
    x: &[[f64; 3]],
    u: &[&[f64]],
    (dim, gdim): (usize, usize),
    out: &mut [[f64; 3]],
) -> Option<f64> {
    // The columns of the map's derivative, and their inner products: this
    // also works for a surface in space.
    let mut j = [[0.0; 3]; 3];
    for (i, x) in x.iter().enumerate() {
        for (a, j) in j.iter_mut().enumerate().take(dim) {
            for d in 0..gdim {
                j[d] += geometry.deriv(q, i, a) * x[d];
            }
        }
    }
    let mut g = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            g[a][b] = match a < dim && b < dim {
                true => (0..gdim).map(|d| j[a][d] * j[b][d]).sum(),
                false => f64::from(u8::from(a == b)),
            };
        }
    }
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let co = [cross(g[1], g[2]), cross(g[2], g[0]), cross(g[0], g[1])];
    let det = dot(g[0], co[0]);
    if !(det > 0.0 && det.is_finite()) {
        return None;
    }
    for (s, out) in out.iter_mut().enumerate() {
        let mut r = [0.0; 3];
        for (i, u) in u.iter().enumerate() {
            for (a, r) in r.iter_mut().enumerate().take(dim) {
                *r += basis.deriv(q, i, a) * u[s];
            }
        }
        // g is symmetric: its inverse is the matrix of cofactors / det.
        let y = [dot(co[0], r), dot(co[1], r), dot(co[2], r)].map(|y| y / det);
        *out = [0, 1, 2].map(|d| (0..dim).map(|a| j[a][d] * y[a]).sum());
    }
    Some(det.sqrt())
}

impl Module for Zz {
    fn configure(&mut self, _: &Value) -> Res<()> {
        Ok(())
    }

    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        if operation != "run" {
            return Err(fem_module_rt::no_operation(operation));
        }
        let mesh = cx.input("mesh")?;
        let space = cx.input("space")?;
        let u = cx.input("solution")?.f64("values")?;
        let field = cx.param("field").as_str().unwrap_or("u");
        let number = |m: &Value| m.as_u64().unwrap_or(1) as usize;
        let dims = (number(&mesh.meta()["dim"]), number(&mesh.meta()["gdim"]));
        let nc = number(&space.meta()["block_size"]);
        let coords = mesh.f64("points")?;
        let dofs = CellDofs::read(space)?;
        let reg = RefCellRegistry::builtin();
        let mut blocks = Vec::new();
        let mut first = 0;
        let list = mesh.meta()["cell_blocks"].as_array();
        for (b, m) in list.into_iter().flatten().enumerate() {
            let name = m["cell_type"].as_str().unwrap_or_default();
            let (id, _, _) = reg.resolve(name).map_err(wrong)?;
            let refcell = reg.get(id).clone();
            let geometry = Lagrange::new(id, number(&m["order"]) as u8).map_err(wrong)?;
            let conn = mesh.i32(&format!("blocks/{b}/connectivity"))?;
            let width = geometry.ndofs();
            let cells = conn.len() / width;
            if cells == 0 {
                continue;
            }
            let n = dofs.cell(first).len();
            first += cells;
            let order = refcell.order_with_nodes(n).filter(|_| n > 1);
            let order = order.ok_or_else(|| {
                wrong(format!(
                    "a {} with {n} basis functions is no Lagrange element with a gradient; zz only knows those",
                    refcell.name
                ))
            })?;
            let basis = Lagrange::on(refcell.clone(), order).map_err(wrong)?;
            let rule = fem_quadrature::rule(&refcell.name, 2 * order)
                .ok_or_else(|| wrong(format!("no quadrature rule for {}", refcell.name)))?;
            let both = |x: &[[f64; 3]]| {
                let (mut g, mut b) = (BasisTable::default(), BasisTable::default());
                geometry.tabulate(x, 1, &mut g).map_err(wrong)?;
                basis.tabulate(x, 1, &mut b).map_err(wrong)?;
                Ok((g, b))
            };
            let tags = format!("blocks/{b}/cell_tags");
            blocks.push(Block {
                tables: Tables {
                    nodes: both(&basis.layout().points)?,
                    points: both(&rule.points)?,
                    weights: rule.weights,
                },
                conn,
                tags: mesh.has(&tags).then(|| mesh.i32(&tags)).transpose()?,
                width,
            });
        }
        // The averages: sums of gradients by dof and tag, and of sizes.
        let mut place: HashMap<(i32, i32), usize> = HashMap::new();
        let mut size: Vec<f64> = Vec::new();
        let mut smooth: Vec<[f64; 3]> = Vec::new();
        let mut shared = false;
        let mut grad = vec![[0.0; 3]; nc];
        let flat = |c: usize| {
            let m = format!("cell {c} is flat: it has no gradient");
            fail(codes::HOST_MODULE_ERROR, m)
        };
        let corners = |b: &Block<'_>, c: usize| -> Vec<[f64; 3]> {
            let nodes = &b.conn[c * b.width..(c + 1) * b.width];
            let at = |n: &i32| [0, 1, 2].map(|d| coords[3 * *n as usize + d]);
            nodes.iter().map(at).collect()
        };
        let values = |c: usize| -> Vec<&[f64]> {
            let of = |d: &i32| &u[*d as usize * nc..(*d as usize + 1) * nc];
            dofs.cell(c).iter().map(of).collect()
        };
        let mut cell = 0;
        for b in &blocks {
            let t = &b.tables;
            for c in 0..b.len() {
                cx.stop().at(cell)?;
                let (x, v) = (corners(b, c), values(cell));
                for (i, d) in dofs.cell(cell).iter().enumerate() {
                    let on = (&t.nodes.0, &t.nodes.1);
                    let s = gradient(on, i, &x, &v, dims, &mut grad).ok_or_else(|| flat(cell))?;
                    let new = place.len();
                    let k = *place.entry((*d, b.tag(c))).or_insert(new);
                    if k == new {
                        size.push(0.0);
                        smooth.resize(smooth.len() + nc, [0.0; 3]);
                    } else {
                        shared = true;
                    }
                    size[k] += s;
                    for (a, g) in smooth[k * nc..].iter_mut().zip(&grad) {
                        for e in 0..3 {
                            a[e] += s * g[e];
                        }
                    }
                }
                cell += 1;
            }
        }
        if !shared && cell > 1 {
            return Err(wrong(
                "no two cells share an unknown: zz averages the gradient of continuous solutions",
            ));
        }
        for (k, s) in size.iter().enumerate() {
            for a in &mut smooth[k * nc..(k + 1) * nc] {
                *a = a.map(|x| x / s);
            }
        }
        // The difference in every cell, and the whole gradient.
        let mut errors = Vec::with_capacity(cell);
        let mut whole = 0.0;
        cell = 0;
        for b in &blocks {
            let t = &b.tables;
            for c in 0..b.len() {
                cx.stop().at(cell)?;
                let (x, v) = (corners(b, c), values(cell));
                let at: Vec<usize> = dofs
                    .cell(cell)
                    .iter()
                    .map(|d| place[&(*d, b.tag(c))] * nc)
                    .collect();
                let mut sum = 0.0;
                for (q, w) in t.weights.iter().enumerate() {
                    let on = (&t.points.0, &t.points.1);
                    let s = gradient(on, q, &x, &v, dims, &mut grad).ok_or_else(|| flat(cell))?;
                    for (k, g) in grad.iter().enumerate() {
                        for d in 0..3 {
                            let of = |(i, a): (usize, &usize)| on.1.value(q, i) * smooth[a + k][d];
                            let mean: f64 = at.iter().enumerate().map(of).sum();
                            sum += w * s * (mean - g[d]).powi(2);
                            whole += w * s * g[d].powi(2);
                        }
                    }
                }
                errors.push(sum);
                cell += 1;
            }
        }
        let relative = |e: f64| if whole > 0.0 { (e / whole).sqrt() } else { 0.0 };
        let total = relative(errors.iter().sum());
        let errors: Vec<f64> = errors.into_iter().map(relative).collect();
        let meta = json!({"estimator": "Zienkiewicz-Zhu", "total": total});
        let out = Out::new("ErrorIndicator", meta).f64("values", &[cell], Some("1"), errors);
        let mut scalars = Map::new();
        scalars.insert(format!("error_{field}"), json!(total));
        Ok(Reply::new()
            .output("indicator", out)
            .value("scalars", Value::Object(scalars)))
    }
}

fem_module_rt::export_module!(Zz);
