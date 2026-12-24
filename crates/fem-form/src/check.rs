//! Linearity rules and the crosscheck of compiled kernels against the
//! reference evaluator (D-030).

use std::collections::HashMap;

use crate::error::{FormError, Result};
use crate::graph::{ExprId, Graph, Node, NodeKind};
use crate::interp::{
    BasisView, CellBatch, CoefView, GeomView, KernelNeeds, LocalKernel, LocalOut, OutKind, SideView,
};
use crate::lower::MeasureKind;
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
        // A fixed sequence: a kernel passes or fails every time.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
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
