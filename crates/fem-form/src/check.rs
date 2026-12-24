//! Linearity rules and the crosscheck of compiled kernels against the
//! reference evaluator (D-030).

use std::collections::{BTreeMap, HashMap};

use crate::diff::derivative;
use crate::error::{FormError, Result};
use crate::graph::{ExprId, Graph, Node, NodeKind};
use crate::interp::{
    BasisView, CellBatch, CoefSource, CoefView, GeomView, KernelNeeds, LocalKernel, LocalOut,
    OutKind, RefKernel, SideView,
};
use crate::lower::{Measure, MeasureKind, WeakForm};
use crate::ops::Op;

/// How an expression depends on a chosen variable.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Deg {
    /// Does not depend on it.
    Zero,
    /// Linear and homogeneous: f(a v) = a f(v).
    Lin,
    /// Anything else (affine, quadratic, nonlinear).
    Other,
}

fn add(a: Deg, b: Deg) -> Deg {
    match (a, b) {
        (Deg::Zero, Deg::Zero) => Deg::Zero,
        (Deg::Lin, Deg::Lin) => Deg::Lin,
        _ => Deg::Other,
    }
}

/// The degree of `id` in the nodes for which `is_var` holds (those nodes
/// are not looked into).
pub(crate) fn degree(g: &Graph, id: ExprId, is_var: &dyn Fn(ExprId, &Node) -> bool) -> Deg {
    let mut memo = HashMap::new();
    deg(g, id, is_var, &mut memo)
}

fn deg(
    g: &Graph,
    id: ExprId,
    is_var: &dyn Fn(ExprId, &Node) -> bool,
    memo: &mut HashMap<ExprId, Deg>,
) -> Deg {
    if let Some(d) = memo.get(&id) {
        return *d;
    }
    let n = g.node(id);
    let d = if is_var(id, n) {
        Deg::Lin
    } else {
        match &n.kind {
            NodeKind::Const(_)
            | NodeKind::Coef(_)
            | NodeKind::Trial(_)
            | NodeKind::Test(_)
            | NodeKind::Known(_)
            | NodeKind::Geom(_) => Deg::Zero,
            NodeKind::Time(_, x) => deg(g, *x, is_var, memo),
            NodeKind::Op(op, args) => {
                let ds: Vec<Deg> = args.iter().map(|a| deg(g, *a, is_var, memo)).collect();
                let all_zero = ds.iter().all(|d| *d == Deg::Zero);
                if all_zero {
                    Deg::Zero
                } else if op.is_linear() {
                    ds.into_iter().reduce(add).unwrap_or(Deg::Zero)
                } else if op.is_bilinear() || *op == Op::Divide {
                    match (ds[0], ds[1]) {
                        (Deg::Zero, d) if *op != Op::Divide => d,
                        (d, Deg::Zero) => d,
                        _ => Deg::Other,
                    }
                } else {
                    match op {
                        Op::IfElse if ds[0] == Deg::Zero => add(ds[1], ds[2]),
                        // Linear in the direction, constant in the rest.
                        Op::Fd(..) if ds[..ds.len() - 1].iter().all(|d| *d == Deg::Zero) => {
                            ds[ds.len() - 1]
                        }
                        Op::Ext(name) if g.ctx().ops.get(name).is_some_and(|s| s.linear) => ds
                            .into_iter()
                            .reduce(|a, b| match (a, b) {
                                (Deg::Other, _) | (_, Deg::Other) => Deg::Other,
                                (Deg::Zero, Deg::Zero) => Deg::Zero,
                                _ => Deg::Lin,
                            })
                            .unwrap_or(Deg::Zero),
                        _ => Deg::Other,
                    }
                }
            }
        }
    };
    memo.insert(id, d);
    d
}

/// Runs `reference` and `other` on `batch` and compares the results:
/// `max |a - b| <= rtol * max |a|`, else `form.kernel_mismatch`. A
/// compiled kernel is used only after it passed this check (D-030).
pub fn crosscheck(
    reference: &dyn LocalKernel,
    other: &dyn LocalKernel,
    batch: &CellBatch,
    rtol: f64,
) -> Result<()> {
    let needs = reference.needs();
    let len = needs.out_len(batch)?;
    let mut a = vec![0.0; len];
    let mut b = vec![0.0; len];
    reference.eval(batch, wrap(needs.out, &mut a))?;
    other.eval(batch, wrap(needs.out, &mut b))?;
    let scale = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let (mut worst, mut at) = (0.0f64, 0usize);
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        let d = (x - y).abs();
        if d > worst || d.is_nan() {
            worst = if d.is_nan() { f64::INFINITY } else { d };
            at = i;
        }
    }
    if worst > rtol * scale {
        return Err(FormError::KernelMismatch(format!(
            "compiled kernel differs from the reference evaluator: max |difference| {worst:e} at entry {at} (reference {:e}, compiled {:e}), allowed {:e}",
            a[at],
            b[at],
            rtol * scale
        )));
    }
    Ok(())
}

/// Fills in a coefficient at a point, or says that it does not know it.
pub type Values<'a> = dyn Fn(&str, &[f64], &mut [f64]) -> bool + 'a;

/// Whether the matrices of `forms`, added up, are symmetric at every point:
/// row `(a, v)` and column `(b, u)` give the same as row `(b, u)` and column
/// `(a, v)`. `fields` are the unknowns with their numbers of components, and
/// `value` fills in a coefficient at a point `x`, or says that it does not
/// know it. The forms are evaluated on a made-up cell, so `false` is certain
/// only up to rounding. `None`: it cannot be said, for example because a
/// module's operator takes part.
pub fn symmetric(
    forms: &[&WeakForm],
    fields: &[(String, usize)],
    (dim, gdim): (usize, usize),
    value: &Values<'_>,
) -> Option<bool> {
    // Two basis functions at one point, the same for every field.
    const FUNCTIONS: usize = 2;
    let mut next = numbers();
    let values: Vec<f64> = (0..FUNCTIONS).map(|_| next()).collect();
    let derivs: Vec<f64> = (0..FUNCTIONS * dim).map(|_| next() - 0.5).collect();
    // The state and the other known numbers, the same in every kernel.
    let mut known: BTreeMap<(usize, String), (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    let mut start = vec![0];
    for (_, n) in fields {
        start.push(start[start.len() - 1] + n * FUNCTIONS);
    }
    let all = start[fields.len()];
    // One matrix per measure and set of tags, both sides of a facet apart.
    let mut sums: Vec<(Measure, Vec<f64>)> = Vec::new();
    for form in forms {
        for (j, (u, _)) in fields.iter().enumerate() {
            let df = derivative(form, u).ok()?;
            for (t, term) in df.terms.iter().enumerate() {
                let k = RefKernel::new(&df, &[t], OutKind::Matrix).ok()?;
                let needs = k.needs();
                if needs.trial.is_none() {
                    continue;
                }
                if !needs.ext_ops.is_empty() {
                    return None;
                }
                let test = &needs.fields[needs.test?];
                let i = fields.iter().position(|f| f.0 == *test)?;
                let basis: Vec<BasisView<'_>> = needs
                    .fields
                    .iter()
                    .map(|f| {
                        let block = fields.iter().find(|x| x.0 == *f).map_or(1, |x| x.1);
                        BasisView {
                            ndofs: FUNCTIONS,
                            block,
                            dim,
                            values: &values,
                            derivs: &derivs,
                        }
                    })
                    .collect();
                let mut s = Sample::new(needs, &basis, &[1.0], dim, gdim);
                for (side, own) in s.sides.iter_mut().enumerate() {
                    for (c, (v, g)) in needs.coefficients.iter().zip(&mut own.coeffs) {
                        let n = c.shape.size();
                        if c.source == CoefSource::Coef {
                            for (x, v) in s.x.chunks_exact(gdim).zip(v.chunks_exact_mut(n)) {
                                if !value(&c.name, x, v) {
                                    return None;
                                }
                            }
                            continue;
                        }
                        let kept = known.entry((side, c.name.clone())).or_insert_with(|| {
                            let v = (0..CELLS * n).map(|_| 0.5 + next()).collect();
                            let g = (0..CELLS * n * gdim).map(|_| 0.6 * next() - 0.3);
                            (v, g.collect())
                        });
                        v.copy_from_slice(&kept.0);
                        let len = g.len();
                        g.copy_from_slice(&kept.1[..len]);
                    }
                }
                let sides = s.sides.len();
                let len = s.with(|b| needs.out_len(b)).ok()?;
                let mut out = vec![0.0; len];
                s.with(|b| k.eval(b, LocalOut::Matrix(&mut out))).ok()?;
                let m = match sums.iter().position(|x| x.0 == term.measure) {
                    Some(m) => m,
                    None => {
                        let n = CELLS * (2 * all) * (2 * all);
                        sums.push((term.measure.clone(), vec![0.0; n]));
                        sums.len() - 1
                    }
                };
                let (rows, cols) = (fields[i].1 * FUNCTIONS, fields[j].1 * FUNCTIONS);
                let place =
                    |at: usize, side: usize, size: usize| side / size * all + at + side % size;
                for (at, v) in out.iter().enumerate() {
                    let (c, at) = (at / (len / CELLS), at % (len / CELLS));
                    let (r, q) = (at / (cols * sides), at % (cols * sides));
                    let (r, q) = (place(start[i], r, rows), place(start[j], q, cols));
                    sums[m].1[(c * 2 * all + r) * 2 * all + q] += v;
                }
            }
        }
    }
    let n = 2 * all;
    for (_, m) in &sums {
        if m.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let largest = m.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        for a in m.chunks_exact(n * n) {
            let off = |r: usize, q: usize| (a[r * n + q] - a[q * n + r]).abs() > 1e-10 * largest;
            if (0..n).any(|r| (0..r).any(|q| off(r, q))) {
                return Some(false);
            }
        }
    }
    Some(true)
}

/// A fixed sequence of numbers in [0, 1): a check passes or fails every time.
fn numbers() -> impl FnMut() -> f64 {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Made-up but harmless numbers for a kernel: random cells, points and
/// coefficient values around the given basis tables.
#[derive(Debug)]
pub struct Sample<'a> {
    basis: &'a [BasisView<'a>],
    qweights: &'a [f64],
    dim: usize,
    gdim: usize,
    x: Vec<f64>,
    detj: Vec<f64>,
    normal: Vec<f64>,
    /// Values and gradients of each coefficient, J^-1 and h, per side.
    sides: Vec<Side>,
}

#[derive(Debug)]
struct Side {
    coeffs: Vec<(Vec<f64>, Vec<f64>)>,
    jinv: Vec<f64>,
    h: Vec<f64>,
}

/// Cells in a sample.
const CELLS: usize = 3;

impl<'a> Sample<'a> {
    /// A sample for a kernel, with the basis of each of its fields at
    /// `qweights.len()` points of a cell of dimension `dim` in `gdim`.
    pub fn new(
        needs: &KernelNeeds,
        basis: &'a [BasisView<'a>],
        qweights: &'a [f64],
        dim: usize,
        gdim: usize,
    ) -> Sample<'a> {
        let mut next = numbers();
        let n = CELLS * qweights.len();
        let mut many = |k: usize, from: f64, to: f64| -> Vec<f64> {
            (0..k).map(|_| from + (to - from) * next()).collect()
        };
        let sides = if needs.measure == MeasureKind::DS {
            2
        } else {
            1
        };
        let sides = (0..sides)
            .map(|_| {
                let mut jinv = many(n * dim * gdim, -0.2, 0.2);
                for m in jinv.chunks_exact_mut(dim * gdim) {
                    (0..dim).for_each(|r| m[r * gdim + r] += 1.0);
                }
                let coeffs = needs.coefficients.iter().map(|c| {
                    let k = n * c.shape.size();
                    let grads = if c.grad { k * gdim } else { 0 };
                    (many(k, 0.5, 1.5), many(grads, -0.3, 0.3))
                });
                Side {
                    coeffs: coeffs.collect(),
                    jinv,
                    h: many(CELLS, 0.5, 1.5),
                }
            })
            .collect();
        let mut normal = many(n * gdim, 0.1, 1.0);
        for v in normal.chunks_exact_mut(gdim) {
            let len = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x /= len);
        }
        Sample {
            basis,
            qweights,
            dim,
            gdim,
            x: many(n * gdim, 0.0, 1.0),
            detj: many(n, 0.5, 1.5),
            normal,
            sides,
        }
    }

    /// Hands the batch to `f`.
    pub fn with<R>(&self, f: impl FnOnce(&CellBatch<'_>) -> R) -> R {
        let views: Vec<Vec<CoefView<'_>>> = self
            .sides
            .iter()
            .map(|s| {
                let mut out = Vec::new();
                for (values, grads) in &s.coeffs {
                    out.push(CoefView { values, grads });
                }
                out
            })
            .collect();
        let minus = self.sides.get(1).map(|s| SideView {
            basis: self.basis,
            jinv: &s.jinv,
            coeffs: &views[1],
            h: &s.h,
        });
        f(&CellBatch {
            items: Default::default(),
            n_cells: CELLS,
            n_qp: self.qweights.len(),
            qweights: self.qweights,
            basis: self.basis,
            geom: GeomView {
                dim: self.dim,
                gdim: self.gdim,
                x: &self.x,
                detj: &self.detj,
                jinv: &self.sides[0].jinv,
                normal: &self.normal,
                h: &self.sides[0].h,
            },
            coeffs: &views[0],
            time: 0.7,
            minus,
            qp_state: None,
        })
    }
}

fn wrap(k: OutKind, v: &mut [f64]) -> LocalOut<'_> {
    match k {
        OutKind::Matrix => LocalOut::Matrix(v),
        OutKind::Vector => LocalOut::Vector(v),
        OutKind::Scalar => LocalOut::Scalar(v),
    }
}
