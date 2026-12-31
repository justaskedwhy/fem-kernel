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
//! - [`reduced_system`]: the free dofs, `K_ff` and `b_f` (D-117, D-123);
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

pub use fem_quadrature as quadrature;

mod batch;
mod fold;
mod plan;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use fem_ids::{ErrorCode, codes};
use fem_runtime::TaskCtx;
use fem_space::{Constraints, FunctionSpace};

pub use crate::batch::{CoeffSource, PointFn, Points};
pub use crate::csr::{CsrMatrix, Pattern, vector_from_pxf, vector_to_pxf};
pub use crate::fold::{ConstraintMap, distribute, fold_matrix, fold_vector};
pub use crate::plan::{AssemblyPlan, Work, batch_for, facet_needs};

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
    /// The geometry map turns a cell inside out at a quadrature point: a
    /// curved cell can do that with all its corners in order.
    #[error(
        "block {block}, cell {cell} is inverted at a quadrature point (Jacobian determinant {det:.3e} near {at:?}); move its nodes, or refine the mesh there"
    )]
    Inverted {
        /// Cell block.
        block: u16,
        /// Cell number in the block.
        cell: i32,
        /// The determinant.
        det: f64,
        /// The point.
        at: [f64; 3],
    },
    /// Operator, spaces and plan disagree.
    #[error("{0}")]
    SpaceMismatch(String),
    /// No quadrature rule for a cell.
    #[error("{0}")]
    Rule(String),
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
            AssemblyError::Inverted { .. } => codes::MESH_INVERTED_CELL,
            AssemblyError::SpaceMismatch(_) => codes::ASSEMBLY_SPACE_MISMATCH,
            AssemblyError::Rule(_) => codes::PLAN_PORT_MISMATCH,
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
    /// Compiled kernels to use in its place, by cell block (D-030).
    pub compiled: &'a [Option<std::sync::Arc<dyn fem_form::LocalKernel>>],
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
    /// order of a coefficient; `x` counts as one, one above the test order.
    pub degree: Option<u8>,
    /// Where the block sits in a system of several fields.
    pub place: Place,
    /// Quadrature rules; `None` = the kernel's Gauss rules.
    pub rules: Option<&'a dyn RuleSource>,
}

/// The position of an integral's block in a system of several fields, each
/// with its own space: field dofs are numbered one field after the other.
/// The default is a system of one field.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Place {
    /// First row of the test field.
    pub row: i32,
    /// First column of the trial field.
    pub col: i32,
    /// Dofs of the whole system; 0 = those of the test space.
    pub total: usize,
}

/// Where quadrature rules come from: the kernel's own Gauss rules, or a
/// quadrature module.
pub trait RuleSource: Send + Sync {
    /// The rule on reference cell `cell` exact to `degree`, or why there
    /// is none.
    fn rule(&self, cell: &str, degree: u8) -> std::result::Result<quadrature::Rule, String>;
}

impl Integral<'_> {
    /// Rows of the system the integral writes into.
    fn rows(&self) -> usize {
        match self.place.total {
            0 => self.test.num_dofs(),
            n => n,
        }
    }

    /// The quadrature degree on one cell block.
    pub fn degree_on(&self, block: usize) -> u8 {
        let order = |s: &FunctionSpace| s.elements()[block].spec().degree();
        let test = order(self.test);
        let trial = match self.kernel.needs().out {
            fem_form::OutKind::Matrix => order(self.trial.unwrap_or(self.test)),
            _ => 0,
        };
        let coef = self.coeffs.iter().map(|c| c.order(block, test)).max();
        let x = match self.kernel.needs().geom.x {
            true => test + 1,
            false => 0,
        };
        self.degree
            .unwrap_or(test + trial + coef.unwrap_or(0).max(x))
    }

    /// The rule on a cell: under its own name, else that of its shape.
    pub fn rule_on(&self, cell: &fem_mesh::RefCell, degree: u8) -> Result<quadrature::Rule> {
        rule_on(self.rules, cell, degree)
    }

    /// The rule on a built-in reference cell.
    pub fn rule(&self, cell: &str, degree: u8) -> Result<quadrature::Rule> {
        named_rule(self.rules, cell, degree)
    }
}

fn named_rule(rules: Option<&dyn RuleSource>, cell: &str, degree: u8) -> Result<quadrature::Rule> {
    match rules {
        Some(r) => r.rule(cell, degree).map_err(AssemblyError::Rule),
        None => quadrature::rule(cell, degree).ok_or_else(|| {
            AssemblyError::Rule(format!("no quadrature of degree {degree} on {cell}"))
        }),
    }
}

/// The rule of `rules` (`None` = the kernel's) on a cell: under its own
/// name, else that of its shape.
pub fn rule_on(
    rules: Option<&dyn RuleSource>,
    cell: &fem_mesh::RefCell,
    degree: u8,
) -> Result<quadrature::Rule> {
    match named_rule(rules, &cell.name, degree) {
        Err(_) if cell.like.is_some() => named_rule(rules, cell.shape(), degree),
        r => r,
    }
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

/// One block of a system's sparsity: a plan's cells couple the rows of
/// `test` with the columns of `trial`.
#[derive(Copy, Clone, Debug)]
pub struct Block<'a> {
    /// The cells or facets.
    pub plan: &'a AssemblyPlan,
    /// Test space.
    pub test: &'a FunctionSpace,
    /// Trial space.
    pub trial: &'a FunctionSpace,
    /// Where the block sits.
    pub place: Place,
}

/// The sparsity of a square system of `n` dofs made of `blocks`, with
/// `constraints` (in system dofs) folded in.
pub fn system_sparsity(
    n: usize,
    blocks: &[Block<'_>],
    constraints: Option<&Constraints>,
) -> Result<Pattern> {
    plan::sparsity(n, n, blocks, constraints)
}

/// The sparsity of `test x trial` with `constraints` folded in (D-090):
/// built in block order, so deterministic.
pub fn sparsity(
    test: &FunctionSpace,
    trial: &FunctionSpace,
    plans: &[&AssemblyPlan],
    constraints: Option<&Constraints>,
) -> Result<Pattern> {
    let blocks: Vec<Block<'_>> = plans
        .iter()
        .map(|plan| Block {
            plan,
            test,
            trial,
            place: Place::default(),
        })
        .collect();
    plan::sparsity(test.num_dofs(), trial.num_dofs(), &blocks, constraints)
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
                let w = &plan.work[i];
                let done = match w.cells.len() <= plan.at_once {
                    true => f(i, w),
                    // One after the other: the sums stay in their order.
                    false => w.pieces(plan.at_once).try_for_each(|w| f(i, &w)),
                };
                if let Err(e) = done {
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
        .map(|(_, i)| i.rows())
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
    let n = integrals.first().map(|(_, i)| i.rows()).unwrap_or(0);
    let cmap = ConstraintMap::new(constraints, n)?;
    let y = f64_atomic(n);
    for (plan, integral) in integrals {
        check_kind(integral, fem_form::OutKind::Matrix)?;
        run_plan(ctx, plan, &|_, w| {
            let at = |c: i32| cmap.expand(c).map(|(cc, w)| w * x[cc as usize]).sum();
            let own = batch::eval_action(w, integral, &at, |rows, _, local, scale| {
                fold::scatter_vector(&cmap, &y, rows, local, scale);
                Ok(())
            })?;
            if own {
                return Ok(());
            }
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

/// The lumped diagonal of a matrix by the HRZ scheme (Hinton, Rock and
/// Zienkiewicz): each cell's diagonal, scaled per component so that it
/// carries the cell's whole mass. Constrained entries are 1.
pub fn assemble_hrz(
    ctx: &TaskCtx,
    integrals: &[(&AssemblyPlan, Integral<'_>)],
    constraints: Option<&Constraints>,
) -> Result<Vec<f64>> {
    let n = integrals.first().map(|(_, i)| i.rows()).unwrap_or(0);
    let cmap = ConstraintMap::new(constraints, n)?;
    let d = f64_atomic(n);
    for (plan, integral) in integrals {
        check_kind(integral, fem_form::OutKind::Matrix)?;
        let bs = integral.test.dofmap().block_size();
        run_plan(ctx, plan, &|_, w| {
            batch::eval(w, integral, |rows, cols, local, scale| {
                if rows != cols {
                    return Err(AssemblyError::SpaceMismatch(
                        "lumping needs a matrix that couples each field with itself only".into(),
                    ));
                }
                let m = rows.len();
                let mut lumped = vec![0.0; m];
                for s in 0..bs {
                    let of = || (s..m).step_by(bs);
                    let total: f64 = of().flat_map(|i| of().map(move |j| local[i * m + j])).sum();
                    let diagonal: f64 = of().map(|i| local[i * m + i]).sum();
                    if diagonal != 0.0 {
                        of().for_each(|i| lumped[i] = local[i * m + i] * total / diagonal);
                    }
                }
                fold::scatter_vector(&cmap, &d, rows, &lumped, scale);
                Ok(())
            })
        })?;
    }
    let mut d = unwrap_atomic(d);
    for c in cmap.constrained() {
        d[c as usize] = 1.0;
    }
    Ok(d)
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

/// Evaluates a kernel that writes a qp_state field (D-041) once on every
/// cell of `plan` and puts what it wrote into `new`; `old` are the values
/// before.
pub fn update_points(
    ctx: &TaskCtx,
    plan: &AssemblyPlan,
    integral: &Integral<'_>,
    old: Points<'_>,
    new: &mut [f64],
) -> Result<()> {
    let done = std::sync::Mutex::new(Vec::new());
    run_plan(ctx, plan, &|_, w| {
        let v = batch::new_points(w, integral, old)?;
        done.lock().unwrap_or_else(|e| e.into_inner()).extend(v);
        Ok(())
    })?;
    // Every cell is in the plan once, so the order does not matter.
    for (at, v) in done.into_inner().unwrap_or_else(|e| e.into_inner()) {
        new[at..at + v.len()].copy_from_slice(&v);
    }
    Ok(())
}

/// The free part of a folded system (D-117): the free dofs, `K_ff` and
/// `b_f`. There is no `K_fc` (D-123): folding moved the constrained values
/// to the right-hand side and left those columns empty.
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
