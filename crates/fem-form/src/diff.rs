//! Symbolic Gateaux derivative (D-030, D-085).
//!
//! For a residual form F(u; v) the derivative in the direction du is
//! J(u; du, v) = d/dε F(u + ε du; v) at ε = 0. In the result, the current
//! iterate of the field is a [`NodeKind::Known`] leaf with the field's
//! name, and the direction du is the [`NodeKind::Trial`] leaf. Shared
//! sub-expressions (such as inv(F) in hyperelasticity) are stored once.

use std::collections::HashMap;

use crate::error::{FormError, Result};
use crate::graph::{ExprId, Graph, Node, NodeKind, Rw, TimeOp, rewrite};
use crate::lower::{Term, WeakForm, text};
use crate::ops::Op;

struct D<'a> {
    src: &'a Graph,
    dst: Graph,
    wrt: &'a str,
    base_memo: HashMap<ExprId, ExprId>,
    memo: HashMap<ExprId, Option<ExprId>>,
}

impl D<'_> {
    /// The node itself in the new graph, every unknown read as its current
    /// value (the other fields of a coupled form too).
    fn base(&mut self, id: ExprId) -> Result<ExprId> {
        let f = |_: ExprId, n: &Node| match &n.kind {
            NodeKind::Trial(u) => Rw::Leaf(NodeKind::Known(u.clone()), n.shape, n.unit),
            _ => Rw::Keep,
        };
        rewrite(self.src, &mut self.dst, id, &mut self.base_memo, &f)
    }

    fn op(&mut self, op: Op, args: &[ExprId]) -> Result<ExprId> {
        self.dst.op(op, args)
    }

    fn sum(&mut self, a: Option<ExprId>, b: Option<ExprId>) -> Result<Option<ExprId>> {
        Ok(match (a, b) {
            (None, x) | (x, None) => x,
            (Some(a), Some(b)) => Some(self.op(Op::Add, &[a, b])?),
        })
    }

    /// op(da, b) + op(a, db) for products.
    fn product(&mut self, op: Op, a: ExprId, b: ExprId) -> Result<Option<ExprId>> {
        let (da, db) = (self.d(a)?, self.d(b)?);
        let (ba, bb) = (self.base(a)?, self.base(b)?);
        let l = match da {
            Some(da) => Some(self.op(op.clone(), &[da, bb])?),
            None => None,
        };
        let r = match db {
            Some(db) => Some(self.op(op, &[ba, db])?),
            None => None,
        };
        self.sum(l, r)
    }

    /// Both branch derivatives, a missing one as 0 * the other (same shape
    /// and unit, and still linear in the direction).
    fn zero_fill(
        &mut self,
        a: Option<ExprId>,
        b: Option<ExprId>,
    ) -> Result<Option<(ExprId, ExprId)>> {
        Ok(match (a, b) {
            (None, None) => None,
            (Some(a), Some(b)) => Some((a, b)),
            (Some(a), None) => {
                let z = self.dst.constant(0.0);
                Some((a, self.op(Op::Mul, &[z, a])?))
            }
            (None, Some(b)) => {
                let z = self.dst.constant(0.0);
                Some((self.op(Op::Mul, &[z, b])?, b))
            }
        })
    }

    fn ddet(&mut self, a: ExprId, da: ExprId) -> Result<ExprId> {
        // d det(A) = det(A) tr(A^-1 dA)
        let ba = self.base(a)?;
        let det = self.op(Op::Det, &[ba])?;
        let inv = self.op(Op::Inv, &[ba])?;
        let m = self.op(Op::Mul, &[inv, da])?;
        let tr = self.op(Op::Tr, &[m])?;
        self.op(Op::Mul, &[det, tr])
    }

    fn dinv(&mut self, a: ExprId, da: ExprId) -> Result<ExprId> {
        // d inv(A) = -A^-1 dA A^-1
        let ba = self.base(a)?;
        let inv = self.op(Op::Inv, &[ba])?;
        let m = self.op(Op::Mul, &[inv, da])?;
        let m = self.op(Op::Mul, &[m, inv])?;
        self.op(Op::Neg, &[m])
    }

    fn d(&mut self, id: ExprId) -> Result<Option<ExprId>> {
        if let Some(x) = self.memo.get(&id) {
            return Ok(*x);
        }
        let n = self.src.node(id).clone();
        let r = if !n.deps.has(crate::graph::DepSet::TRIAL) {
            None
        } else {
            match &n.kind {
                NodeKind::Trial(u) if u == self.wrt => {
                    Some(self.dst.leaf(NodeKind::Trial(u.clone()), n.shape, n.unit))
                }
                NodeKind::Const(_)
                | NodeKind::Coef(_)
                | NodeKind::Test(_)
                | NodeKind::Known(_)
                | NodeKind::Geom(_)
                | NodeKind::Trial(_) => None,
                NodeKind::Time(t, x) => match self.d(*x)? {
                    None => None,
                    Some(dx) => {
                        let t = match t {
                            TimeOp::Dist { weight, a, b } => TimeOp::Dist {
                                weight: self.base(*weight)?,
                                a: *a,
                                b: *b,
                            },
                            t => *t,
                        };
                        Some(self.dst.time(t, dx)?)
                    }
                },
                NodeKind::Op(op, args) => self.d_op(id, op, args)?,
            }
        };
        self.memo.insert(id, r);
        Ok(r)
    }

    fn d_op(&mut self, id: ExprId, op: &Op, args: &[ExprId]) -> Result<Option<ExprId>> {
        let a = args.first().copied();
        Ok(match op {
            Op::Add => {
                let (x, y) = (self.d(args[0])?, self.d(args[1])?);
                self.sum(x, y)?
            }
            Op::Mul | Op::Inner | Op::Dot | Op::Outer | Op::Cross => {
                self.product(op.clone(), args[0], args[1])?
            }
            Op::Neg
            | Op::Tr
            | Op::Transpose
            | Op::Sym
            | Op::Skew
            | Op::Dev
            | Op::Grad
            | Op::Div
            | Op::Curl
            | Op::Jump
            | Op::Avg
            | Op::Restrict(_) => match self.d(args[0])? {
                None => None,
                Some(dx) => Some(self.op(op.clone(), &[dx])?),
            },
            Op::Divide => {
                let (x, y) = (args[0], args[1]);
                let (dx, dy) = (self.d(x)?, self.d(y)?);
                let (bx, by) = (self.base(x)?, self.base(y)?);
                let l = match dx {
                    Some(dx) => Some(self.op(Op::Divide, &[dx, by])?),
                    None => None,
                };
                let r = match dy {
                    Some(dy) => {
                        let yy = self.op(Op::Mul, &[by, by])?;
                        let m = self.op(Op::Mul, &[bx, dy])?;
                        let q = self.op(Op::Divide, &[m, yy])?;
                        Some(self.op(Op::Neg, &[q])?)
                    }
                    None => None,
                };
                self.sum(l, r)?
            }
            Op::Pow => {
                let x = args[0];
                let Some(dx) = self.d(x)? else {
                    return Ok(None);
                };
                let c = self.src.const_value(args[1]).unwrap_or(1.0);
                let bx = self.base(x)?;
                let cm1 = self.dst.constant(c - 1.0);
                let p = self.op(Op::Pow, &[bx, cm1])?;
                let cc = self.dst.constant(c);
                let p = self.op(Op::Mul, &[cc, p])?;
                Some(self.op(Op::Mul, &[p, dx])?)
            }
            Op::Det => {
                let a = a.expect("arg");
                let Some(da) = self.d(a)? else {
                    return Ok(None);
                };
                Some(self.ddet(a, da)?)
            }
            Op::Inv => {
                let a = a.expect("arg");
                let Some(da) = self.d(a)? else {
                    return Ok(None);
                };
                Some(self.dinv(a, da)?)
            }
            Op::Cofac => {
                // cofac(A) = det(A) inv(A)^T
                let a = a.expect("arg");
                let Some(da) = self.d(a)? else {
                    return Ok(None);
                };
                let ba = self.base(a)?;
                let ddet = self.ddet(a, da)?;
                let inv = self.op(Op::Inv, &[ba])?;
                let l = self.op(Op::Mul, &[ddet, inv])?;
                let det = self.op(Op::Det, &[ba])?;
                let dinv = self.dinv(a, da)?;
                let r = self.op(Op::Mul, &[det, dinv])?;
                let s = self.op(Op::Add, &[l, r])?;
                Some(self.op(Op::Transpose, &[s])?)
            }
            Op::Exp | Op::Log | Op::Sqrt | Op::Sin | Op::Cos | Op::Abs => {
                let x = a.expect("arg");
                let Some(dx) = self.d(x)? else {
                    return Ok(None);
                };
                let bx = self.base(x)?;
                match op {
                    Op::Exp => {
                        let e = self.base(id)?;
                        Some(self.op(Op::Mul, &[e, dx])?)
                    }
                    Op::Log => Some(self.op(Op::Divide, &[dx, bx])?),
                    Op::Sqrt => {
                        let s = self.base(id)?;
                        let two = self.dst.constant(2.0);
                        let den = self.op(Op::Mul, &[two, s])?;
                        Some(self.op(Op::Divide, &[dx, den])?)
                    }
                    Op::Sin => {
                        let c = self.op(Op::Cos, &[bx])?;
                        Some(self.op(Op::Mul, &[c, dx])?)
                    }
                    Op::Cos => {
                        let s = self.op(Op::Sin, &[bx])?;
                        let m = self.op(Op::Mul, &[s, dx])?;
                        Some(self.op(Op::Neg, &[m])?)
                    }
                    _ => {
                        let ndx = self.op(Op::Neg, &[dx])?;
                        Some(self.op(Op::IfElse, &[bx, dx, ndx])?)
                    }
                }
            }
            Op::Min | Op::Max => {
                let (x, y) = (args[0], args[1]);
                let (dx, dy) = (self.d(x)?, self.d(y)?);
                let Some((dx, dy)) = self.zero_fill(dx, dy)? else {
                    return Ok(None);
                };
                let (bx, by) = (self.base(x)?, self.base(y)?);
                let c = if *op == Op::Max {
                    let nb = self.op(Op::Neg, &[by])?;
                    self.op(Op::Add, &[bx, nb])?
                } else {
                    let na = self.op(Op::Neg, &[bx])?;
                    self.op(Op::Add, &[by, na])?
                };
                Some(self.op(Op::IfElse, &[c, dx, dy])?)
            }
            Op::IfElse => {
                let (dx, dy) = (self.d(args[1])?, self.d(args[2])?);
                let Some((dx, dy)) = self.zero_fill(dx, dy)? else {
                    return Ok(None);
                };
                let c = self.base(args[0])?;
                Some(self.op(Op::IfElse, &[c, dx, dy])?)
            }
            Op::Indicator | Op::Identity(_) => None,
            Op::Fd(name, _) => {
                return Err(FormError::NoDerivative(format!(
                    "the finite-difference derivative of '{name}' has no derivative itself"
                )));
            }
            Op::Gamma => {
                return Err(FormError::NoDerivative(format!(
                    "gamma({}) depends on the unknown and has no derivative rule",
                    text(self.src, args[0])
                )));
            }
            Op::Ext(name) => {
                let mut dep = Vec::new();
                for (k, x) in args.iter().enumerate() {
                    if let Some(dx) = self.d(*x)? {
                        dep.push((k, dx));
                    }
                }
                let sig = self.src.ctx().ops.get(name).cloned();
                let deriv = sig.as_ref().and_then(|s| s.derivative.clone());
                match (dep.as_slice(), deriv) {
                    ([], _) => None,
                    ([(_, dx)], Some(dname)) => {
                        let mut a: Vec<ExprId> = Vec::with_capacity(args.len() + 1);
                        for x in args {
                            a.push(self.base(*x)?);
                        }
                        a.push(*dx);
                        Some(self.op(Op::Ext(dname), &a)?)
                    }
                    ([(k, dx)], None) if sig.as_ref().is_some_and(|s| s.allow_fd) => {
                        let mut a: Vec<ExprId> = Vec::with_capacity(args.len() + 1);
                        for x in args {
                            a.push(self.base(*x)?);
                        }
                        a.push(*dx);
                        Some(self.op(Op::Fd(name.clone(), *k as u8), &a)?)
                    }
                    (_, None) => {
                        return Err(FormError::NoDerivative(format!(
                            "module operator '{name}' declares no derivative and does not set allow_fd (D-086)"
                        )));
                    }
                    _ => {
                        return Err(FormError::NoDerivative(format!(
                            "module operator '{name}': more than one argument depends on the unknown; its derivative takes one"
                        )));
                    }
                }
            }
        })
    }
}

/// Whether the residual `form` is linear (affine) in `fields`: its derivative
/// in each of them does not depend on the current values of any (D-152).
/// One linear solve then gives the solution. A form without a derivative, or
/// with a finite-difference one, counts as nonlinear: nobody can tell.
pub fn is_linear(form: &WeakForm, fields: &[&str]) -> bool {
    let own = |f: &&&str| form.trial.iter().any(|t| t == **f);
    fields.iter().filter(own).all(|f| {
        let Ok(j) = derivative(form, f) else {
            return false;
        };
        let mut seen = vec![false; j.graph.nodes().len()];
        let mut todo: Vec<ExprId> = j.terms.iter().map(|t| t.expr).collect();
        while let Some(id) = todo.pop() {
            if std::mem::replace(&mut seen[id.0 as usize], true) {
                continue;
            }
            match &j.graph.node(id).kind {
                // The iterate. Other known values, such as what a time
                // operator adds up, do not change with it.
                NodeKind::Known(n) if fields.contains(&n.as_str()) => return false,
                NodeKind::Op(Op::Fd(..), _) => return false,
                NodeKind::Op(_, args) => todo.extend(args),
                NodeKind::Time(_, x) => todo.push(*x),
                _ => {}
            }
        }
        true
    })
}

/// The Gateaux derivative of `form` in the trial field `wrt`: a form
/// bilinear in (`wrt`, test), checked like any other form. Terms that do
/// not depend on `wrt` vanish.
pub fn derivative(form: &WeakForm, wrt: &str) -> Result<WeakForm> {
    if !form.trial.iter().any(|t| t == wrt) {
        return Err(FormError::UnknownSymbol(format!(
            "derivative: '{wrt}' is not a trial field of this form (fields: {})",
            form.trial.join(", ")
        )));
    }
    let src = &form.graph;
    let mut d = D {
        src,
        dst: Graph::new(src.ctx().clone()),
        wrt,
        base_memo: HashMap::new(),
        memo: HashMap::new(),
    };
    let mut terms = Vec::new();
    for t in &form.terms {
        if let Some(e) = d.d(t.expr)? {
            terms.push(Term {
                measure: t.measure.clone(),
                expr: e,
            });
        }
    }
    WeakForm::rebuild(&d.dst, terms, vec![wrt.to_string()], form)
}
