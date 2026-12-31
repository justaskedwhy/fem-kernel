//! Time structure of a form (D-033): point orders (atoms), distributed
//! orders (densities) and the rest (rhs), plus the classical M, C, K view.

use std::collections::HashMap;
use std::sync::Arc;

use crate::check::{Deg, degree};
use crate::error::{FormError, Result};
use crate::graph::{DepSet, ExprId, Graph, NodeKind, Rw, TimeOp, rewrite};
use crate::lower::{Term, WeakForm};

/// All terms with the time derivative of one point order, with the
/// derivative removed: the bilinear form of that order's matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeAtom {
    /// Order: 0 (stiffness), 1, 2, or fractional.
    pub order: f64,
    /// The bilinear form (time derivative replaced by its argument).
    pub form: WeakForm,
    /// Indices of the source terms.
    pub terms: Vec<usize>,
}

/// How a density's weight depends on space.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DensityForm {
    /// w(alpha) only: one assembled matrix serves every order.
    Separable,
    /// w(alpha, x): no single matrix; integrators assemble per term.
    Term,
}

/// A distributed-order term `∫ w(α) D^α u dα` over a range.
#[derive(Clone, Debug, PartialEq)]
pub struct Density {
    /// Order range.
    pub range: (f64, f64),
    /// Separable or term.
    pub kind: DensityForm,
    /// The bilinear form with `dt_dist` replaced by its argument.
    pub form: WeakForm,
    /// The weight, a graph of its own (evaluate with [`crate::eval_scalar`]
    /// when separable).
    pub weight: Arc<Graph>,
    /// The weight's root in `weight`.
    pub weight_expr: ExprId,
    /// Index of the source term.
    pub term: usize,
}

/// Indices into [`TimeSystem::atoms`] for the classical view.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ClassicalView {
    /// Mass: the highest order (1 or 2).
    pub m: Option<usize>,
    /// Damping: order 1 when the highest order is 2.
    pub c: Option<usize>,
    /// Stiffness: order 0.
    pub k: Option<usize>,
}

/// The time structure of a form.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeSystem {
    /// Point orders, highest first.
    pub atoms: Vec<TimeAtom>,
    /// Distributed orders.
    pub densities: Vec<Density>,
    /// Nonlinear, time-dependent and source terms, as written.
    pub rhs: Option<WeakForm>,
    /// Indices of the source terms in `rhs`.
    pub rhs_terms: Vec<usize>,
    /// M, C, K when all orders are 0, 1 or 2 and there are no densities.
    pub classical: Option<ClassicalView>,
}

/// Dependencies of `id` not counting what is inside time derivatives.
fn outside(g: &Graph, id: ExprId, memo: &mut HashMap<ExprId, DepSet>) -> DepSet {
    if let Some(d) = memo.get(&id) {
        return *d;
    }
    let d = match &g.node(id).kind {
        NodeKind::Time(..) => DepSet::TIME,
        NodeKind::Op(_, args) => args
            .iter()
            .fold(DepSet::default(), |d, a| d.or(outside(g, *a, memo))),
        _ => g.node(id).deps,
    };
    memo.insert(id, d);
    d
}

fn time_nodes(g: &Graph, id: ExprId, out: &mut Vec<ExprId>) {
    match &g.node(id).kind {
        NodeKind::Time(..) => {
            if !out.contains(&id) {
                out.push(id);
            }
        }
        NodeKind::Op(_, args) => {
            for a in args {
                time_nodes(g, *a, out);
            }
        }
        _ => {}
    }
}

fn limit(form: &WeakForm, i: usize, why: &str) -> FormError {
    FormError::TimeTerm(format!(
        "{why}: {} (limit of this version: time terms must be linear in the unknowns, with coefficients independent of t and u)",
        form.term_text(i)
    ))
}

/// Splits a form into its time structure (D-033).
pub fn split_time(form: &WeakForm) -> Result<TimeSystem> {
    let g = &form.graph;
    let mut atoms: Vec<(f64, Vec<usize>)> = Vec::new();
    let mut densities = Vec::new();
    let mut rhs_terms = Vec::new();
    for (i, t) in form.terms.iter().enumerate() {
        let n = g.node(t.expr);
        let is_trial = |_: ExprId, n: &crate::graph::Node| matches!(n.kind, NodeKind::Trial(_));
        if !n.deps.has(DepSet::TIME) {
            let lin = degree(g, t.expr, &is_trial) == Deg::Lin;
            if lin && !n.deps.has(DepSet::T) && !n.deps.has(DepSet::KNOWN) {
                push_atom(&mut atoms, 0.0, i);
            } else {
                rhs_terms.push(i);
            }
            continue;
        }
        let mut tn = Vec::new();
        time_nodes(g, t.expr, &mut tn);
        let kind0 = match &g.node(tn[0]).kind {
            NodeKind::Time(k, _) => *k,
            _ => unreachable!(),
        };
        for x in &tn {
            let NodeKind::Time(k, arg) = &g.node(*x).kind else {
                unreachable!()
            };
            if *k != kind0 {
                return Err(limit(
                    form,
                    i,
                    "this term mixes time derivatives of different orders; write them as separate terms",
                ));
            }
            let a = g.node(*arg);
            if a.deps.has(DepSet::TIME) {
                return Err(limit(form, i, "nested time derivatives"));
            }
            if degree(g, *arg, &is_trial) != Deg::Lin
                || a.deps.has(DepSet::T)
                || a.deps.has(DepSet::KNOWN)
            {
                return Err(limit(
                    form,
                    i,
                    "the time derivative must act on a linear expression of the unknowns",
                ));
            }
        }
        let out = outside(g, t.expr, &mut HashMap::new());
        if out.has(DepSet::TRIAL) || out.has(DepSet::T) || out.has(DepSet::KNOWN) {
            return Err(limit(
                form,
                i,
                "the coefficient of a time derivative depends on t or on the unknowns",
            ));
        }
        if degree(g, t.expr, &|_, n| matches!(n.kind, NodeKind::Time(..))) != Deg::Lin {
            return Err(limit(
                form,
                i,
                "this term is not linear in its time derivative",
            ));
        }
        match kind0 {
            TimeOp::Dt(k) => push_atom(&mut atoms, k as f64, i),
            TimeOp::Frac(a) => push_atom(&mut atoms, a, i),
            TimeOp::Dist { weight, a, b } => {
                let (wg, wroots) = g.compact(&[weight]);
                let kind = if g.node(weight).deps.has(DepSet::X) {
                    DensityForm::Term
                } else {
                    DensityForm::Separable
                };
                densities.push(Density {
                    range: (a, b),
                    kind,
                    form: strip(form, &[i])?,
                    weight: Arc::new(wg),
                    weight_expr: wroots[0],
                    term: i,
                });
            }
        }
    }
    atoms.sort_by(|a, b| b.0.total_cmp(&a.0));
    let atoms: Vec<TimeAtom> = atoms
        .into_iter()
        .map(|(order, terms)| {
            Ok(TimeAtom {
                order,
                form: strip(form, &terms)?,
                terms,
            })
        })
        .collect::<Result<_>>()?;
    let rhs = if rhs_terms.is_empty() {
        None
    } else {
        let terms: Vec<Term> = rhs_terms.iter().map(|i| form.terms[*i].clone()).collect();
        Some(WeakForm::rebuild(g, terms, form.trial.clone(), form)?)
    };
    let classical = if densities.is_empty()
        && atoms
            .iter()
            .all(|a| a.order == 0.0 || a.order == 1.0 || a.order == 2.0)
    {
        let find = |o: f64| atoms.iter().position(|a| a.order == o);
        let max = atoms.first().map(|a| a.order).unwrap_or(0.0);
        Some(ClassicalView {
            m: if max >= 1.0 { find(max) } else { None },
            c: if max == 2.0 { find(1.0) } else { None },
            k: find(0.0),
        })
    } else {
        None
    };
    Ok(TimeSystem {
        atoms,
        densities,
        rhs,
        rhs_terms,
        classical,
    })
}

fn push_atom(atoms: &mut Vec<(f64, Vec<usize>)>, order: f64, i: usize) {
    match atoms.iter_mut().find(|a| a.0 == order) {
        Some(a) => a.1.push(i),
        None => atoms.push((order, vec![i])),
    }
}

/// The given terms with every time derivative replaced by its argument.
fn strip(form: &WeakForm, terms: &[usize]) -> Result<WeakForm> {
    let g = &form.graph;
    let mut dst = Graph::new(g.ctx().clone());
    let mut memo = HashMap::new();
    let f = |_: ExprId, n: &crate::graph::Node| match &n.kind {
        NodeKind::Time(_, arg) => Rw::Redirect(*arg),
        _ => Rw::Keep,
    };
    let new_terms: Vec<Term> = terms
        .iter()
        .map(|i| {
            let t = &form.terms[*i];
            Ok(Term {
                measure: t.measure.clone(),
                expr: rewrite(g, &mut dst, t.expr, &mut memo, &f)?,
            })
        })
        .collect::<Result<_>>()?;
    WeakForm::rebuild(&dst, new_terms, form.trial.clone(), form)
}
