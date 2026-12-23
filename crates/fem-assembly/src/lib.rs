//! `fem-assembly` (layer L3, LLD 12): local kernels into global objects.
//!
//! The only crate that sees both fem-space and fem-form (D-086, L-40). It
//! builds sparsity [`Pattern`]s, cuts cells and facets into blocks
//! ([`AssemblyPlan`]), fills [`fem_form::CellBatch`]es, calls the
//! [`fem_form::LocalKernel`] fem-plan chose, applies extraction (D-043,
//! D-083), folds constraints in (D-022, D-090) and scatters:
//!
//! - [`assemble_matrix`], [`assemble_combination`] (one pass, D-038),
//!   [`assemble_vector`], [`assemble_system`] (matrix and right-hand side
//!   with the lifting of inhomogeneous constraints), [`assemble_scalar`],
//!   [`apply_action`] (y = A x without storing A, D-089);
//! - [`reduced_system`]: the split form K_ff, K_fc (D-090, D-117);
//! - [`distribute`]: constrained values from their masters after a solve;
//! - [`fold_vector`]: `T^T v` of a vector assembled without constraints.
//!
//! Determinism (D-054): blocks are coloured so that no two blocks of one
//! colour touch the same row; colours run in order, the blocks of a colour
//! in parallel, and every entry gets its additions in block order. The
//! result is bit-identical for any thread count.
//!
//! Constraints (D-090): the system stays full size. A constrained dof's
//! row and column hold only a 1 on the diagonal; its contributions go to
//! its masters; its right-hand side entry is its value `g`.

pub mod csr;
pub mod quadrature;

mod batch;
mod fold;
mod plan;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use fem_ids::{ErrorCode, codes};
use fem_runtime::TaskCtx;
use fem_space::{Constraints, FunctionSpace};

pub use crate::batch::{CoeffSource, PointFn};
pub use crate::csr::{CsrMatrix, Pattern, vector_from_pxf, vector_to_pxf};
pub use crate::fold::{ConstraintMap, distribute, fold_vector};
pub use crate::plan::{AssemblyPlan, Work};

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum AssemblyError {
    /// A kernel wrote an entry outside the pattern.
    #[error("entry ({row}, {col}) is not in the sparsity pattern")]
    PatternMiss {
        /// Row.
        row: i32,
        /// Column.
        col: i32,
    },
    /// The kernel failed.
    #[error("local kernel failed on cells {cells:?}: {msg}")]
    Kernel {
        /// The cells of the batch (global ids, first few).
        cells: Vec<i32>,
        /// Why.
        msg: String,
    },
    /// NaN or infinity in a local result.
    #[error("non-finite value in the local result of cell {cell}")]
    NonFinite {
        /// Global cell id.
        cell: i32,
    },
    /// A block does not fit its scratch reservation.
    #[error("block needs {need} bytes of scratch, {have} reserved")]
    Scratch {
        /// Needed.
        need: usize,
        /// Reserved.
        have: usize,
    },
    /// Operator, spaces and plan disagree.
    #[error("{0}")]
    SpaceMismatch(String),
    /// From fem-space.
    #[error(transparent)]
    Space(#[from] fem_space::SpaceError),
    /// From fem-mesh.
    #[error(transparent)]
    Mesh(#[from] fem_mesh::MeshError),
    /// From fem-pxf.
    #[error(transparent)]
    Pxf(#[from] fem_pxf::PxfError),
}

impl AssemblyError {
    /// The catalog code.
    pub fn code(&self) -> ErrorCode {
        match self {
            AssemblyError::PatternMiss { .. } => codes::ASSEMBLY_PATTERN_MISS,
            AssemblyError::Kernel { .. } => codes::ASSEMBLY_KERNEL,
            AssemblyError::NonFinite { .. } => codes::ASSEMBLY_NONFINITE,
            AssemblyError::Scratch { .. } => codes::ASSEMBLY_SCRATCH,
            AssemblyError::SpaceMismatch(_) => codes::ASSEMBLY_SPACE_MISMATCH,
            AssemblyError::Space(e) => e.code(),
            AssemblyError::Mesh(e) => e.code(),
            AssemblyError::Pxf(e) => e.code(),
        }
    }
}

/// Result alias.
pub type Result<T> = std::result::Result<T, AssemblyError>;

/// What to integrate: one kernel over one plan (LLD 12 `Integral`).
pub struct Integral<'a> {
    /// The kernel (reference evaluator or compiled, chosen by fem-plan).
    pub kernel: &'a dyn fem_form::LocalKernel,
    /// Test space (rows).
    pub test: &'a FunctionSpace,
    /// Trial space (columns); `None` for vectors and scalars.
    pub trial: Option<&'a FunctionSpace>,
    /// Coefficient values, in the order of the kernel's
    /// `needs().coefficients`.
    pub coeffs: &'a [CoeffSource<'a>],
    /// c_k in a combination (1 otherwise).
    pub scale: f64,
    /// Time passed to the kernel.
    pub time: f64,
    /// Quadrature degree; `None` = test order + trial order + highest
    /// coefficient field order.
    pub degree: Option<u8>,
}

impl std::fmt::Debug for Integral<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Integral")
            .field("measure", &self.kernel.needs().measure)
            .field("out", &self.kernel.needs().out)
            .field("scale", &self.scale)
            .finish()
    }
}

/// The sparsity of `test x trial` with `constraints` folded in (D-090):
/// built in block order, so deterministic.
pub fn sparsity(
    test: &FunctionSpace,
    trial: &FunctionSpace,
    plans: &[&AssemblyPlan],
    constraints: Option<&Constraints>,
) -> Result<Pattern> {
    plan::sparsity(test, trial, plans, constraints)
}

fn f64_atomic(n: usize) -> Vec<AtomicU64> {
    (0..n).map(|_| AtomicU64::new(0)).collect()
}

fn add(a: &AtomicU64, v: f64) {
    // Within a colour no other thread touches this entry (D-054), so a
    // plain load and store is enough; it is atomic only to be safe Rust.
    let old = f64::from_bits(a.load(Ordering::Relaxed));
    a.store((old + v).to_bits(), Ordering::Relaxed);
}

fn unwrap_atomic(v: Vec<AtomicU64>) -> Vec<f64> {
    v.into_iter()
        .map(|a| f64::from_bits(a.into_inner()))
        .collect()
}

/// Runs `f` over every work item of `plan`, colour by colour; the first
/// error (lowest item index) wins.
fn run_plan(
    ctx: &TaskCtx,
    plan: &AssemblyPlan,
    f: &(dyn Fn(usize, &Work) -> Result<()> + Sync),
) -> Result<()> {
    let err: std::sync::Mutex<Option<(usize, AssemblyError)>> = std::sync::Mutex::new(None);
    for colour in &plan.colours {
        ctx.par_for(colour.len(), |r| {
            for k in r {
                let i = colour[k] as usize;
                if let Err(e) = f(i, &plan.work[i]) {
                    let mut g = err.lock().unwrap_or_else(|e| e.into_inner());
                    if g.as_ref().is_none_or(|(j, _)| i < *j) {
                        *g = Some((i, e));
                    }
                }
            }
        });
        if let Some((_, e)) = err.lock().unwrap_or_else(|e| e.into_inner()).take() {
            return Err(e);
        }
    }
    Ok(())
}

/// One matrix (LLD 12): the sum of the integrals (each with its scale)
/// over `pattern`, constraints folded in.
pub fn assemble_matrix(
    ctx: &TaskCtx,
    pattern: &Arc<Pattern>,
    integrals: &[(&AssemblyPlan, Integral<'_>)],
    constraints: Option<&Constraints>,
) -> Result<CsrMatrix> {
    Ok(
        assemble_inner(ctx, Some(pattern), integrals, &[], constraints, false)?
            .0
            .expect("matrix"),
    )
}

/// `sum c_k A_k` in one pass (D-038): the scales are the integrals'.
pub fn assemble_combination(
    ctx: &TaskCtx,
    pattern: &Arc<Pattern>,
    terms: &[(&AssemblyPlan, Integral<'_>)],
    constraints: Option<&Constraints>,
) -> Result<CsrMatrix> {
    assemble_matrix(ctx, pattern, terms, constraints)
}

/// One vector of `test.num_dofs()` entries. With constraints, a
/// constrained entry is its value `g` (0 when homogeneous).
pub fn assemble_vector(
    ctx: &TaskCtx,
    integrals: &[(&AssemblyPlan, Integral<'_>)],
    constraints: Option<&Constraints>,
) -> Result<Vec<f64>> {
    Ok(assemble_inner(ctx, None, &[], integrals, constraints, false)?.1)
}

/// Matrix and right-hand side together, so that inhomogeneous
/// constraints are lifted: `b_i -= A_ic g_c` (D-090).
pub fn assemble_system(
    ctx: &TaskCtx,
    pattern: &Arc<Pattern>,
    matrix: &[(&AssemblyPlan, Integral<'_>)],
    rhs: &[(&AssemblyPlan, Integral<'_>)],
    constraints: Option<&Constraints>,
) -> Result<(CsrMatrix, Vec<f64>)> {
    let (a, b) = assemble_inner(ctx, Some(pattern), matrix, rhs, constraints, true)?;
    Ok((a.expect("matrix"), b))
}

fn assemble_inner(
    ctx: &TaskCtx,
    pattern: Option<&Arc<Pattern>>,
    matrix: &[(&AssemblyPlan, Integral<'_>)],
    rhs: &[(&AssemblyPlan, Integral<'_>)],
    constraints: Option<&Constraints>,
    lift: bool,
) -> Result<(Option<CsrMatrix>, Vec<f64>)> {
    let n_rows = matrix
        .first()
        .or(rhs.first())
        .map(|(_, i)| i.test.num_dofs())
        .unwrap_or(0);
    let cmap = ConstraintMap::new(constraints, n_rows)?;
    let data = pattern.map(|p| f64_atomic(p.nnz()));
    let vec = f64_atomic(n_rows);
    for (plan, integral) in matrix {
        let pat = pattern.expect("matrix needs a pattern");
        let data = data.as_ref().expect("matrix data");
        check_kind(integral, fem_form::OutKind::Matrix)?;
        run_plan(ctx, plan, &|_, w| {
            batch::eval(w, integral, |rows, cols, local, scale| {
                fold::scatter_matrix(&cmap, pat, data, &vec, rows, cols, local, scale, lift)
            })
        })?;
    }
    for (plan, integral) in rhs {
        check_kind(integral, fem_form::OutKind::Vector)?;
        run_plan(ctx, plan, &|_, w| {
            batch::eval(w, integral, |rows, _cols, local, scale| {
                fold::scatter_vector(&cmap, &vec, rows, local, scale);
                Ok(())
            })
        })?;
    }
    let mut b = unwrap_atomic(vec);
    let a = match (pattern, data) {
        (Some(p), Some(d)) => {
            let mut m = CsrMatrix {
                pattern: p.clone(),
                data: unwrap_atomic(d),
            };
            cmap.identity_rows(&mut m)?;
            Some(m)
        }
        _ => None,
    };
    cmap.set_values(&mut b);
    Ok((a, b))
}

fn check_kind(i: &Integral<'_>, want: fem_form::OutKind) -> Result<()> {
    let have = i.kernel.needs().out;
    if have != want {
        return Err(AssemblyError::SpaceMismatch(format!(
            "kernel writes {have:?}, {want:?} expected here"
        )));
    }
    Ok(())
}

/// `y = A x` without storing A (D-038 `core.assemble.action`, D-089):
/// local matrices times the local part of `x`, constraints folded as in
/// [`assemble_matrix`] (constrained entries of `y` are those of `x`).
pub fn apply_action(
    ctx: &TaskCtx,
    integrals: &[(&AssemblyPlan, Integral<'_>)],
    x: &[f64],
    constraints: Option<&Constraints>,
) -> Result<Vec<f64>> {
    let n = integrals
        .first()
        .map(|(_, i)| i.test.num_dofs())
        .unwrap_or(0);
    let cmap = ConstraintMap::new(constraints, n)?;
    let y = f64_atomic(n);
    for (plan, integral) in integrals {
        check_kind(integral, fem_form::OutKind::Matrix)?;
        run_plan(ctx, plan, &|_, w| {
            batch::eval(w, integral, |rows, cols, local, scale| {
                fold::scatter_action(&cmap, &y, x, rows, cols, local, scale);
                Ok(())
            })
        })?;
    }
    let mut y = unwrap_atomic(y);
    cmap.copy_constrained(x, &mut y);
    Ok(y)
}

/// A number: the sum over cells of a scalar kernel (energies, error
/// norms), summed in block order.
pub fn assemble_scalar(ctx: &TaskCtx, integrals: &[(&AssemblyPlan, Integral<'_>)]) -> Result<f64> {
    let mut total = 0.0;
    for (plan, integral) in integrals {
        check_kind(integral, fem_form::OutKind::Scalar)?;
        let slots: Vec<std::sync::Mutex<f64>> = plan
            .work
            .iter()
            .map(|_| std::sync::Mutex::new(0.0))
            .collect();
        run_plan(ctx, plan, &|i, w| {
            batch::eval(w, integral, |_, _, local, scale| {
                let s: f64 = local.iter().sum::<f64>() * scale;
                *slots[i].lock().unwrap_or_else(|e| e.into_inner()) += s;
                Ok(())
            })
        })?;
        for s in slots {
            total += s.into_inner().unwrap_or_else(|e| e.into_inner());
        }
    }
    Ok(total)
}

/// The split form of a folded system (D-090, D-117): free dofs, `K_ff`,
/// `K_fc` and the right-hand side of the free dofs, `b_f - K_fc g_c`
/// (where `K` is the matrix before folding... here: the free block of the
/// folded matrix, whose columns already exclude constrained dofs).
#[derive(Clone, Debug)]
pub struct Reduced {
    /// Free dofs, ascending; row/column `i` of `kff` is dof `free[i]`.
    pub free: Vec<i32>,
    /// Constrained dofs, ascending.
    pub constrained: Vec<i32>,
    /// Free-free block.
    pub kff: CsrMatrix,
    /// Right-hand side of the free dofs.
    pub rhs: Vec<f64>,
}

/// Drops the constrained rows and columns of a folded system. With the
/// folding of [`assemble_system`] the lifting is already in `b`, so
/// `rhs = b_f`; eigen solvers use `kff` directly (D-117).
pub fn reduced_system(
    a: &CsrMatrix,
    b: Option<&[f64]>,
    constraints: &Constraints,
) -> Result<Reduced> {
    fold::reduced(a, b, constraints)
}
