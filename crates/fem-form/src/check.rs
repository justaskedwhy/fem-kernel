//! Linearity rules and the crosscheck of compiled kernels against the
//! reference evaluator (D-030).

use std::collections::HashMap;

use crate::error::{FormError, Result};
use crate::graph::{ExprId, Graph, Node, NodeKind};
use crate::interp::{CellBatch, LocalKernel, LocalOut, OutKind};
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

fn wrap(k: OutKind, v: &mut [f64]) -> LocalOut<'_> {
    match k {
        OutKind::Matrix => LocalOut::Matrix(v),
        OutKind::Vector => LocalOut::Vector(v),
        OutKind::Scalar => LocalOut::Scalar(v),
    }
}
