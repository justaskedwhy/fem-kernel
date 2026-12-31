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
//! Averages at the nodes are better than the gradient itself for linear
//! elements only. For order 2 the gradient is wrong at a node by the same amount from all
//! sides (in 1D by the ends of a Legendre polynomial, which is even), so the
//! average is as wrong and the estimate tends to nothing. From order 2 on, the
//! smoother gradient is therefore a polynomial, one order above that of the
//! elements, fitted to the gradient at Gauss points of the cell and its
//! neighbours, after O. C. Zienkiewicz and J. Z. Zhu, "The superconvergent patch recovery
//! and a posteriori error estimates", Int. J. Numer. Meth. Engng. 33 (1992).
//!
//! The gradient of a displacement has the rotation in it, which carries no
//! stress and may be nearly all of it. `of = "sym_gradient"` takes the
//! strain in the place of the gradient everywhere.
//!
//! Both stay within the cells of one tag: across the border of two
//! materials the gradient may well jump.

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

use std::collections::HashMap;

use fem_mesh::RefCellRegistry;
use fem_module_rt::{
    CellNodes, Cx, ErrorCode, ErrorObject, Module, Out, Reply, Res, bad_param, codes, fail,
};
use fem_space::{BasisTable, Element, Lagrange};
use serde_json::{Map, Value, json};

/// The gradient of a displacement has the rotation in it.
const ROTATION: ErrorCode = ErrorCode("fem.ref.zz.rotation_counts");

/// The module.
#[derive(Debug, Default)]
pub struct Zz {
    /// Of the symmetric part of the gradient; `None`: nobody said.
    symmetric: Option<bool>,
}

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
    /// Both at the points where the gradient is best, for the patches.
    best: (BasisTable, BasisTable),
}

/// The gradient at the best points of a cell: where they are, and the
/// gradients of all components.
type Samples = Vec<([f64; 3], Vec<[f64; 3]>)>;

/// A polynomial in the coordinates of a cell, scaled to the patch around it.
struct Patch {
    center: [f64; 3],
    axes: Vec<[f64; 3]>,
    size: f64,
    /// Exponents of the terms.
    terms: Vec<[i32; 3]>,
    /// A number for every term, component and direction.
    c: Vec<f64>,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The products of coordinates up to `degree`: in each, or (not `tensor`) of
/// all together.
fn terms(dim: usize, degree: i32, tensor: bool) -> Vec<[i32; 3]> {
    let top = |d: usize| if d < dim { degree } else { 0 };
    let mut out = Vec::new();
    for i in 0..=top(0) {
        for j in 0..=top(1) {
            for k in 0..=top(2) {
                if tensor || i + j + k <= degree {
                    out.push([i, j, k]);
                }
            }
        }
    }
    out
}

/// Solves `a x = b` for a symmetric positive definite `a` with `n` rows and
/// for `m` right sides; false when it is singular.
fn cholesky(a: &mut [f64], b: &mut [f64], n: usize, m: usize) -> bool {
    for i in 0..n {
        let whole = a[i * n + i];
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| a[i * n + k] * a[j * n + k]).sum();
            let v = a[i * n + j] - sum;
            if i > j {
                a[i * n + j] = v / a[j * n + j];
            } else if v > 1e-10 * whole {
                a[i * n + i] = v.sqrt();
            } else {
                return false;
            }
        }
    }
    for c in 0..m {
        for i in 0..n {
            let sum: f64 = (0..i).map(|k| a[i * n + k] * b[k * m + c]).sum();
            b[i * m + c] = (b[i * m + c] - sum) / a[i * n + i];
        }
        for i in (0..n).rev() {
            let sum: f64 = (i + 1..n).map(|k| a[k * n + i] * b[k * m + c]).sum();
            b[i * m + c] = (b[i * m + c] - sum) / a[i * n + i];
        }
    }
    true
}

impl Patch {
    /// The least-squares fit of `degree`, or of a lower one when the patch
    /// has too few points.
    fn fit(
        corners: &[[f64; 3]],
        samples: &[&Samples],
        dim: usize,
        degree: u8,
        tensor: bool,
    ) -> Patch {
        let mut center = [0.0; 3];
        for x in corners {
            (0..3).for_each(|d| center[d] += x[d] / corners.len() as f64);
        }
        let from = |x: &[f64; 3]| [0, 1, 2].map(|d| x[d] - center[d]);
        // Directions in the cell, for one on a surface in space too.
        let mut axes: Vec<[f64; 3]> = Vec::new();
        for x in corners {
            let mut a = from(x);
            let long = dot(a, a).sqrt();
            for e in &axes {
                let c = dot(a, *e);
                (0..3).for_each(|d| a[d] -= c * e[d]);
            }
            let left = dot(a, a).sqrt();
            if axes.len() < dim && left > 1e-6 * long {
                axes.push(a.map(|v| v / left));
            }
        }
        let points = || samples.iter().flat_map(|s| s.iter());
        let far = points().map(|(x, _)| dot(from(x), from(x)));
        let size = far.fold(0.0, f64::max).sqrt();
        let nc = points().next().map_or(0, |(_, g)| g.len());
        let mut patch = Patch {
            center,
            axes,
            size,
            terms: Vec::new(),
            c: Vec::new(),
        };
        for degree in (0..=i32::from(degree)).rev() {
            patch.terms = terms(dim, degree, tensor);
            let (n, m) = (patch.terms.len(), 3 * nc);
            if points().count() < n {
                continue;
            }
            let (mut a, mut b) = (vec![0.0; n * n], vec![0.0; n * m]);
            for (x, g) in points() {
                let t = patch.at(x);
                for i in 0..n {
                    for j in 0..n {
                        a[i * n + j] += t[i] * t[j];
                    }
                    for (b, g) in b[i * m..].iter_mut().zip(g.as_flattened()) {
                        *b += t[i] * g;
                    }
                }
            }
            if cholesky(&mut a, &mut b, n, m) {
                patch.c = b;
                break;
            }
        }
        patch
    }

    /// The terms at a point.
    fn at(&self, x: &[f64; 3]) -> Vec<f64> {
        let d = [0, 1, 2].map(|d| (x[d] - self.center[d]) / self.size);
        let mut y = [0.0; 3];
        for (y, a) in y.iter_mut().zip(&self.axes) {
            *y = dot(d, *a);
        }
        let one = |e: &[i32; 3]| (0..3).map(|k| y[k].powi(e[k])).product();
        self.terms.iter().map(one).collect()
    }

    /// The gradients of all components at a point.
    fn gradient(&self, x: &[f64; 3], out: &mut [[f64; 3]]) {
        let t = self.at(x);
        let m = 3 * out.len();
        for (k, o) in out.as_flattened_mut().iter_mut().enumerate() {
            *o = t
                .iter()
                .enumerate()
                .map(|(i, t)| t * self.c[i * m + k])
                .sum();
        }
    }
}

/// The point `q` of a table on a cell with these nodes.
fn place_of(geometry: &BasisTable, q: usize, x: &[[f64; 3]]) -> [f64; 3] {
    let at = |d: usize| -> f64 { (0..x.len()).map(|i| geometry.value(q, i) * x[i][d]).sum() };
    [0, 1, 2].map(at)
}

/// Points and weights of a block's cells with everything needed there.
struct Block<'a> {
    tables: Tables,
    conn: &'a [i32],
    tags: Option<&'a [i32]>,
    width: usize,
    /// Squares and cubes: polynomials of one degree in each coordinate.
    tensor: bool,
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
    fn configure(&mut self, params: &Value) -> Res<()> {
        self.symmetric = match &params["of"] {
            Value::Null => None,
            v if v == "gradient" => Some(false),
            v if v == "sym_gradient" => Some(true),
            _ => return Err(bad_param("of", "gradient or sym_gradient")),
        };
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
        let symmetric = self.symmetric == Some(true);
        if symmetric && nc != dims.1 {
            let m = format!(
                "sym_gradient needs a field with as many components as the space has dimensions; {field} has {nc}, the space {}",
                dims.1
            );
            return Err(bad_param("of", m));
        }
        // The strain is all that is left of the gradient.
        let gradient = |on: (&BasisTable, &BasisTable),
                        q: usize,
                        x: &[[f64; 3]],
                        u: &[&[f64]],
                        out: &mut [[f64; 3]]| {
            let size = gradient(on, q, x, u, dims, out)?;
            if symmetric {
                for a in 0..nc {
                    for b in 0..a {
                        let mean = 0.5 * (out[a][b] + out[b][a]);
                        (out[a][b], out[b][a]) = (mean, mean);
                    }
                }
            }
            Some(size)
        };
        let coords = mesh.f64("points")?;
        let dofs = CellNodes::read(space)?;
        let reg = RefCellRegistry::builtin();
        let mut blocks = Vec::new();
        let mut first = 0;
        let mut top = 1;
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
            top = top.max(order);
            let basis = Lagrange::on(refcell.clone(), order).map_err(wrong)?;
            let rule = fem_quadrature::rule(&refcell.name, 2 * order)
                .ok_or_else(|| wrong(format!("no quadrature rule for {}", refcell.name)))?;
            // With as many points per direction as the order, the gradient of a
            // solution on quadrilaterals is one order better there.
            let best = fem_quadrature::rule(&refcell.name, 2 * order - 1)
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
                    best: both(&best.points)?,
                },
                conn,
                tags: mesh.has(&tags).then(|| mesh.i32(&tags)).transpose()?,
                width,
                tensor: matches!(refcell.shape(), "quad" | "hex"),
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
                    let s = gradient(on, i, &x, &v, &mut grad).ok_or_else(|| flat(cell))?;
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
        // From order 2 on: the cells around each cell, and the gradients there.
        let mut around: Vec<Vec<usize>> = Vec::new();
        let mut samples: Vec<Samples> = Vec::new();
        if top > 1 {
            around.resize(place.len(), Vec::new());
            cell = 0;
            for b in &blocks {
                let on = (&b.tables.best.0, &b.tables.best.1);
                for c in 0..b.len() {
                    cx.stop().at(cell)?;
                    let (x, v) = (corners(b, c), values(cell));
                    for d in dofs.cell(cell) {
                        around[place[&(*d, b.tag(c))]].push(cell);
                    }
                    let mut one = Vec::with_capacity(on.0.npts);
                    for q in 0..on.0.npts {
                        gradient(on, q, &x, &v, &mut grad).ok_or_else(|| flat(cell))?;
                        one.push((place_of(on.0, q, &x), grad.clone()));
                    }
                    samples.push(one);
                    cell += 1;
                }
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
                let patch = (top > 1).then(|| {
                    let near = at.iter().flat_map(|k| &around[k / nc]).copied();
                    let mut near: Vec<usize> = near.collect();
                    near.sort_unstable();
                    near.dedup();
                    let near: Vec<&Samples> = near.iter().map(|c| &samples[*c]).collect();
                    Patch::fit(&x, &near, dims.0, top + 1, b.tensor)
                });
                let mut mean = vec![[0.0; 3]; nc];
                let mut sum = 0.0;
                for (q, w) in t.weights.iter().enumerate() {
                    let on = (&t.points.0, &t.points.1);
                    let s = gradient(on, q, &x, &v, &mut grad).ok_or_else(|| flat(cell))?;
                    match &patch {
                        Some(p) => p.gradient(&place_of(on.0, q, &x), &mut mean),
                        None => {
                            for (k, mean) in mean.iter_mut().enumerate() {
                                *mean = [0, 1, 2].map(|d| {
                                    let of = |(i, a): (usize, &usize)| {
                                        on.1.value(q, i) * smooth[a + k][d]
                                    };
                                    at.iter().enumerate().map(of).sum()
                                });
                            }
                        }
                    }
                    for (g, mean) in grad.iter().zip(&mean) {
                        for d in 0..3 {
                            sum += w * s * (mean[d] - g[d]).powi(2);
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
        let mut reply = Reply::new()
            .output("indicator", out)
            .value("scalars", Value::Object(scalars));
        if self.symmetric.is_none() && nc > 1 && nc == dims.1 {
            let m = format!(
                "the error of {field} is given relative to its whole gradient, in which rotation counts too: for a displacement that bends or turns it is much smaller than that of the strain. For a displacement give the params of fem.ref.zz as {{ of = \"sym_gradient\" }}; for another vector {{ of = \"gradient\" }} says that the whole gradient is meant"
            );
            reply = reply.warning(ROTATION, m);
        }
        Ok(reply)
    }
}

fem_module_rt::export_module!(Zz);
