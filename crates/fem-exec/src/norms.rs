//! Error norms against an exact solution, for `[expect]`: the L2 norm of
//! the error and the L2 norm of its gradient (the H1 seminorm), integrated
//! with a Gauss rule well above the element's degree.

use fem_assembly::{AssemblyPlan, CoeffSource, Integral, PointFn, RuleSource, assemble_scalar};
use fem_form::{
    CellBatch, CoefNeed, CoefSource, FormError, KernelNeeds, LocalKernel, LocalOut, MeasureKind,
    OutKind, Shape,
};
use fem_runtime::TaskCtx;
use fem_schema::ErrorObject;
use fem_space::FunctionSpace;

use fem_plan::units::Val;

/// Integrates |u_h - u|^2, or |grad u_h - grad u|^2, over each cell.
/// Coefficient 0 is the field, coefficient 1 the exact values.
struct ErrorKernel {
    needs: KernelNeeds,
    grad: bool,
}

impl ErrorKernel {
    fn new(ncomp: usize, gdim: usize, grad: bool) -> ErrorKernel {
        let exact = if grad { ncomp * gdim } else { ncomp };
        let shape = |n: usize| {
            if n == 1 {
                Shape::Scalar
            } else {
                Shape::Vector(n as u8)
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
        for (c, o) in out.iter_mut().enumerate() {
            *o = (0..b.n_qp)
                .map(|q| {
                    let p = c * b.n_qp + q;
                    let d2: f64 = (p * n..(p + 1) * n)
                        .map(|k| (have[k] - u.values[k]).powi(2))
                        .sum();
                    b.qweights[q] * b.geom.detj[p] * d2
                })
                .sum();
        }
        Ok(())
    }
}

/// (L2 error, L2 error of the gradient) of `values` over `space` against
/// `exact` (one value per component) at time `t`. `rules` are for cells
/// the kernel has no quadrature for.
pub fn errors(
    ctx: &TaskCtx,
    space: &FunctionSpace,
    values: &[f64],
    exact: &[Val],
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
        .map(|e| e.spec().order)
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
        let coeffs = [
            CoeffSource::Field { space, values },
            CoeffSource::Function {
                size: vals.len(),
                f: &f as &PointFn,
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
    }
    Ok((norms[0], norms[1]))
}
