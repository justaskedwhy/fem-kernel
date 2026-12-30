//! What time integrators build a step from: sums of matrices, and the
//! equation of an implicit step.

use std::sync::Arc;

use fem_assembly::{CsrMatrix, fold_vector};
use fem_ids::codes;
use fem_runtime::TaskCtx;
use fem_schema::ErrorObject;

use crate::engine::Res;
use crate::system::{At, Op, System};

fn asm(e: fem_assembly::AssemblyError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

/// `sum c_k op_k`, of matrices of the TimeSystem by name and of matrices a
/// module assembled.
#[derive(Clone, Debug, Default)]
pub struct Sum {
    named: Vec<(f64, String)>,
    given: Vec<(f64, Arc<CsrMatrix>)>,
}

impl Sum {
    /// The names must be known.
    pub fn new(
        sys: &System,
        named: Vec<(f64, String)>,
        given: Vec<(f64, Arc<CsrMatrix>)>,
    ) -> Res<Sum> {
        for (_, n) in &named {
            sys.named(n)?;
        }
        Ok(Sum { named, given })
    }

    /// Its product with `x`, constraints at `t` folded in.
    pub fn action(&self, sys: &System, ctx: &TaskCtx, x: &[f64], t: f64) -> Res<Vec<f64>> {
        let ops: Vec<(f64, &str)> = self.named.iter().map(|(c, n)| (*c, n.as_str())).collect();
        let mut y = sys.named_action(ctx, &ops, x, t)?;
        for (c, m) in &self.given {
            let mx = fold_vector(&sys.constraints(t, 0)?, &m.matvec(x)).map_err(asm)?;
            for (a, b) in y.iter_mut().zip(mx) {
                *a += c * b;
            }
        }
        Ok(y)
    }

    /// The matrix.
    pub fn matrix(&self, sys: &System, ctx: &TaskCtx) -> Res<CsrMatrix> {
        let mut a = sys.named_matrix(ctx, self.named.clone())?;
        if !self.given.is_empty() && self.named.is_empty() {
            // Only objects: start from zero.
            a.data.iter_mut().for_each(|v| *v = 0.0);
        }
        for (c, m) in &self.given {
            if m.pattern.indptr != a.pattern.indptr || m.pattern.indices != a.pattern.indices {
                return Err(ErrorObject::new(
                    codes::ASSEMBLY_PATTERN_MISS,
                    "a matrix object in a combination must have the system's pattern",
                ));
            }
            add(&mut a, *c, m);
        }
        Ok(a)
    }
}

fn add(a: &mut CsrMatrix, c: f64, b: &CsrMatrix) {
    for (p, q) in a.data.iter_mut().zip(&b.data) {
        *p += c * q;
    }
}

/// An implicit step: `sum c_k op_k u + f(t, u) + b = 0` for the state `u`
/// at its end, where `f` is what the TimeSystem has besides matrices
/// (D-101). `b` holds what the integrator knows already, such as
/// `-M u_old / dt` for backward Euler.
#[derive(Debug)]
pub struct StepEquation {
    /// The matrices with their factors.
    pub sum: Sum,
    /// The known part.
    pub b: Vec<f64>,
}

impl StepEquation {
    /// The left side at `u`, and `f` as it is assembled: with what the held
    /// dofs carry.
    pub(crate) fn residual(
        &self,
        s: &System,
        ctx: &TaskCtx,
        t: f64,
        u: &[f64],
    ) -> Res<(Vec<f64>, Vec<f64>)> {
        let mut r = self.sum.action(s, ctx, u, t)?;
        let known = fold_vector(&s.constraints(t, 0)?, &self.b).map_err(asm)?;
        r.iter_mut().zip(known).for_each(|(r, b)| *r += b);
        if let Some(f) = &s.rhs {
            let raw = s.raw_vector(ctx, f, At::state(t, u))?;
            let f = fold_vector(&s.constraints(t, 0)?, &raw).map_err(asm)?;
            r.iter_mut().zip(f).for_each(|(r, f)| *r += f);
            return Ok((r, raw));
        }
        Ok((r, vec![]))
    }

    /// Its derivative with respect to `u`.
    pub(crate) fn jacobian(&self, s: &System, ctx: &TaskCtx, t: f64, u: &[f64]) -> Res<CsrMatrix> {
        let mut a = self.sum.matrix(s, ctx)?;
        if let Some(j) = &s.rhs_jacobian {
            let ops: [(f64, &Op); 1] = [(1.0, j)];
            add(&mut a, 1.0, &s.matrix(ctx, &ops, At::state(t, u))?);
        }
        Ok(a)
    }
}
