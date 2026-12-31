//! Error norms against an exact solution, for `[expect]`: the L2 norm of
//! the error and the L2 norm of its gradient (the H1 seminorm), integrated
//! with a Gauss rule well above the element's degree.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use fem_assembly::{AssemblyPlan, CoeffSource, Integral, PointFn, RuleSource, assemble_scalar};
use fem_form::{
    CellBatch, CoefNeed, CoefSource, FormError, KernelNeeds, LocalKernel, LocalOut, MeasureKind,
    OutKind, Shape,
};
use fem_runtime::TaskCtx;
use fem_schema::ErrorObject;
use fem_space::FunctionSpace;

use fem_ids::codes;
use fem_plan::expect::Part;
use fem_plan::units::Val;

/// Integrates |u_h - u|^2, or |grad u_h - grad u|^2, over each cell.
/// Coefficient 0 is the field, coefficient 1 the exact values. Only the points
/// count where coefficient 2 is positive.
struct ErrorKernel {
    needs: KernelNeeds,
    grad: bool,
    /// Some point counted.
    any: AtomicBool,
}

/// The part of the gradients `g` along a cell of lower dimension than the
/// space: `u_h` has no gradient across the cell, but an exact solution given
/// as a function of space has one. The rows of `jinv` (dim x gdim) span the
/// directions of the cell.
fn along(g: &mut [f64], jinv: &[f64], gdim: usize) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut own = [[0.0; 3]; 2];
    for a in 0..jinv.len() / gdim {
        let (done, rest) = own.split_at_mut(a);
        let q = &mut rest[0][..gdim];
        q.copy_from_slice(&jinv[a * gdim..(a + 1) * gdim]);
        for p in done {
            let s = dot(p, q);
            q.iter_mut().zip(&*p).for_each(|(q, p)| *q -= s * p);
        }
        let len = dot(q, q).sqrt();
        q.iter_mut().for_each(|q| *q /= len);
    }
    let own = &own[..jinv.len() / gdim];
    for g in g.chunks_exact_mut(gdim) {
        let parts = [0, 1].map(|a| own.get(a).map_or(0.0, |q| dot(g, q)));
        for (i, g) in g.iter_mut().enumerate() {
            *g = own.iter().zip(parts).map(|(q, s)| q[i] * s).sum();
        }
    }
}

impl ErrorKernel {
    fn new(ncomp: usize, gdim: usize, grad: bool) -> ErrorKernel {
        let exact = if grad { ncomp * gdim } else { ncomp };
        let shape = |n: usize| {
            if n == 1 {
                Shape::Scalar
            } else {
                Shape::Vector(n as u32)
            }
        };
        let need = |name: &str, source, n, grad| CoefNeed {
            name: name.into(),
            source,
            shape: shape(n),
            grad,
        };
        ErrorKernel {
            grad,
            any: AtomicBool::new(false),
            needs: KernelNeeds {
                measure: MeasureKind::Dx,
                out: OutKind::Scalar,
                fields: vec![],
                test: None,
                trial: None,
                basis_derivs: false,
                coefficients: vec![
                    need("u_h", CoefSource::State, ncomp, grad),
                    need("u", CoefSource::Coef, exact, false),
                    need("where", CoefSource::Coef, 1, false),
                ],
                geom: Default::default(),
                qp_state: None,
                ext_ops: vec![],
            },
        }
    }
}

impl LocalKernel for ErrorKernel {
    fn needs(&self) -> &KernelNeeds {
        &self.needs
    }

    fn eval(&self, b: &CellBatch, out: LocalOut) -> Result<(), FormError> {
        let LocalOut::Scalar(out) = out else {
            return Err(FormError::Unsupported("the error norm is a scalar".into()));
        };
        let (uh, u) = (&b.coeffs[0], &b.coeffs[1]);
        let have = if self.grad { uh.grads } else { uh.values };
        let n = self.needs.coefficients[1].shape.size();
        let (gdim, k) = (b.geom.gdim, b.geom.gdim * b.geom.dim);
        let mut want = vec![0.0; n];
        let mut any = false;
        for (c, o) in out.iter_mut().enumerate() {
            *o = (0..b.n_qp)
                .map(|q| {
                    let p = c * b.n_qp + q;
                    if b.coeffs[2].values[p] <= 0.0 {
                        return 0.0;
                    }
                    any = true;
                    want.copy_from_slice(&u.values[p * n..(p + 1) * n]);
                    if self.grad && b.geom.dim < gdim {
                        let own = p * k..(p + 1) * k;
                        along(&mut want, &b.geom.jinv[own], gdim);
                    }
                    let have = &have[p * n..(p + 1) * n];
                    let d2: f64 = have.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum();
                    b.qweights[q] * b.geom.detj[p] * d2
                })
                .sum();
        }
        if any {
            self.any.store(true, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// (L2 error, L2 error of the gradient) of `values` over `space` against
/// `exact` (one value per component) at time `t`, over the points where the
/// second of the pair is positive. `rules` are for cells
/// the kernel has no quadrature for.
pub fn errors(
    ctx: &TaskCtx,
    space: &FunctionSpace,
    values: &[f64],
    (exact, within): (&[Val], Option<&Val>),
    t: f64,
    rules: Option<&dyn RuleSource>,
) -> Result<(f64, f64), ErrorObject> {
    let bad = |e: fem_assembly::AssemblyError| {
        ErrorObject::new(e.code(), e.to_string()).with_stage("postprocess")
    };
    let gdim = space.mesh().gdim as usize;
    let plan = AssemblyPlan::new(ctx, space, MeasureKind::Dx, &[], None, 0).map_err(bad)?;
    let order = space
        .elements()
        .iter()
        .map(|e| e.spec().degree())
        .max()
        .unwrap_or(1);
    let grads: Vec<Val> = exact
        .iter()
        .flat_map(|v| (0..gdim).map(|i| v.dx(i)))
        .collect();
    let mut norms = [0.0; 2];
    for (k, (norm, vals)) in norms.iter_mut().zip([exact, &grads]).enumerate() {
        let grad = k == 1;
        let kernel = ErrorKernel::new(exact.len(), gdim, grad);
        let own = vals.to_vec();
        let f = move |x: &[f64], t: f64, out: &mut [f64]| {
            for (o, v) in out.iter_mut().zip(&own) {
                *o = v.at(x, t);
            }
        };
        let within = within.cloned();
        let counts = move |x: &[f64], t: f64, out: &mut [f64]| {
            out[0] = within.as_ref().map_or(1.0, |w| w.at(x, t));
        };
        let coeffs = [
            CoeffSource::Field { space, values },
            CoeffSource::Function {
                size: vals.len(),
                f: &f as &PointFn,
            },
            CoeffSource::Function {
                size: 1,
                f: &counts as &PointFn,
            },
        ];
        let integral = Integral {
            kernel: &kernel,
            compiled: &[],
            test: space,
            trial: None,
            coeffs: &coeffs,
            scale: 1.0,
            time: t,
            degree: Some(2 * order + 4),
            place: Default::default(),
            rules,
        };
        *norm = assemble_scalar(ctx, &[(&plan, integral)])
            .map_err(bad)?
            .sqrt();
        if !kernel.any.load(Ordering::Relaxed) {
            let m = "[expect] where is nowhere positive on the mesh, so no error can be measured";
            return Err(ErrorObject::new(codes::PLAN_BAD_VALUE, m).with_stage("postprocess"));
        }
    }
    Ok((norms[0], norms[1]))
}

/// Keeps the smallest and largest values that a field has at the
/// quadrature points.
struct RangeKernel {
    needs: KernelNeeds,
    part: Part,
    found: Mutex<(f64, f64)>,
}

/// The number that `part` picks from the components at a point.
fn pick(v: &[f64], part: Part) -> f64 {
    match part {
        Part::Value => v[0],
        Part::Component(k) => v[k],
        Part::Size => v.iter().map(|x| x * x).sum::<f64>().sqrt(),
    }
}

fn widen(r: (f64, f64), x: f64) -> (f64, f64) {
    (r.0.min(x), r.1.max(x))
}

const NONE: (f64, f64) = (f64::INFINITY, f64::NEG_INFINITY);

impl LocalKernel for RangeKernel {
    fn needs(&self) -> &KernelNeeds {
        &self.needs
    }

    fn eval(&self, b: &CellBatch, out: LocalOut) -> Result<(), FormError> {
        let n = self.needs.coefficients[0].shape.size();
        let values = b.coeffs[0].values.chunks_exact(n);
        let own = values.map(|v| pick(v, self.part)).fold(NONE, widen);
        if let LocalOut::Scalar(out) = out {
            out.fill(0.0);
        }
        let mut all = self.found.lock().unwrap_or_else(|e| e.into_inner());
        *all = widen(widen(*all, own.0), own.1);
        Ok(())
    }
}

/// The smallest and largest value of a field: at its nodes when its dofs are
/// values at points, else at the points of a quadrature rule above the
/// element's degree.
pub fn range(
    ctx: &TaskCtx,
    space: &FunctionSpace,
    values: &[f64],
    part: Part,
    rules: Option<&dyn RuleSource>,
) -> Result<(f64, f64), ErrorObject> {
    let n = space.dofmap().block_size();
    if space.has_point_values() {
        let all = values.chunks_exact(n).map(|v| pick(v, part));
        return Ok(all.fold(NONE, widen));
    }
    let bad = |e: fem_assembly::AssemblyError| {
        ErrorObject::new(e.code(), e.to_string()).with_stage("postprocess")
    };
    let mut needs = ErrorKernel::new(n, space.mesh().gdim as usize, false).needs;
    needs.coefficients.truncate(1);
    let kernel = RangeKernel {
        needs,
        part,
        found: Mutex::new(NONE),
    };
    let plan = AssemblyPlan::new(ctx, space, MeasureKind::Dx, &[], None, 0).map_err(bad)?;
    let order = space.elements().iter().map(|e| e.spec().degree()).max();
    let integral = Integral {
        kernel: &kernel,
        compiled: &[],
        test: space,
        trial: None,
        coeffs: &[CoeffSource::Field { space, values }],
        scale: 1.0,
        time: 0.0,
        degree: Some(2 * order.unwrap_or(1) + 4),
        place: Default::default(),
        rules,
    };
    assemble_scalar(ctx, &[(&plan, integral)]).map_err(bad)?;
    Ok(*kernel.found.lock().unwrap_or_else(|e| e.into_inner()))
}

#[cfg(test)]
mod tests {
    use super::along;

    #[test]
    fn only_the_part_along_the_cell_is_left() {
        // Two directions of the plane x + y + z = 0, not at right angles.
        let plane = [2.0, -2.0, 0.0, 1.0, 1.0, -2.0];
        let mut g = [4.0, 1.0, 1.0, 5.0, 5.0, 5.0];
        along(&mut g, &plane, 3);
        for (a, b) in g.iter().zip([2.0, -1.0, -1.0, 0.0, 0.0, 0.0]) {
            assert!((a - b).abs() < 1e-14, "{g:?}");
        }
        // A wire along (3, 4) in the plane.
        let mut g = [1.0, 0.0];
        along(&mut g, &[3.0, 4.0], 2);
        assert!((g[0] - 0.36).abs() < 1e-14 && (g[1] - 0.48).abs() < 1e-14);
    }
}
