//! Sparse factorizations of CSR matrices with faer. Shared with the eigen
//! module by path, like `csr.rs`.

use faer::linalg::solvers::Solve;
use faer::prelude::ReborrowMut;
use faer::sparse::linalg::solvers::{Llt, Lu, SymbolicLlt, SymbolicLu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{ColMut, Side};
use fem_module_rt::{ErrorObject, Res, Stop, codes, fail};

use crate::csr::Csr;

/// The transpose, as faer's column storage sees the rows.
fn transposed(a: &Csr) -> Res<SparseColMatRef<'_, usize, f64>> {
    let s = SymbolicSparseColMatRef::new_checked(a.n, a.n, &a.indptr, None, &a.indices);
    Ok(SparseColMatRef::new(s, &a.data))
}

/// True if both have the same nonzeros.
fn same_pattern(a: &Csr, b: &Csr) -> bool {
    a.n == b.n && a.indptr == b.indptr && a.indices == b.indices
}

/// Whether nothing speaks against positive definite at first sight:
/// symmetric, and every diagonal entry above 0.
pub fn may_be_spd(a: &Csr) -> bool {
    let positive = |r: usize| {
        let mut row = a.indptr[r]..a.indptr[r + 1];
        row.any(|k| a.indices[k] == r && a.data[k] > 0.0)
    };
    a.symmetric && (0..a.n).all(positive)
}

/// A symmetric matrix with a diagonal entry below 0 is not positive definite.
/// One of 0 says less: a constraint of its own, such as that of a pressure,
/// has it.
fn negative_diagonal(a: &Csr) -> bool {
    let negative = |r: usize| {
        let mut row = a.indptr[r]..a.indptr[r + 1];
        row.any(|k| a.indices[k] == r && a.data[k] < 0.0)
    };
    a.symmetric && (0..a.n).any(negative)
}

/// Which factorization to use.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum Method {
    /// Cholesky for a symmetric matrix with a positive diagonal, LU when
    /// that fails and for all others.
    #[default]
    Auto,
    /// LU with partial pivoting.
    Lu,
    /// Cholesky.
    Cholesky,
}

enum Symbolic {
    Lu(SymbolicLu<usize>),
    Llt(SymbolicLlt<usize>),
}

enum Numeric {
    Lu(Box<Lu<usize, f64>>),
    Llt(Llt<usize, f64>),
}

/// A factorized matrix.
pub struct Factor {
    /// The matrix, for residuals.
    pub a: Csr,
    /// Cholesky was tried first and failed.
    pub fell_back: bool,
    /// Cholesky met a pivot that is not positive, or the diagonal has one.
    pub indefinite: bool,
    symbolic: Symbolic,
    numeric: Numeric,
}

/// What makes a matrix singular, the most likely first.
pub const SINGULAR: &str = "usually something is free to move: hold every component of the field with a [[bc]], and an elastic body also against turning; a part of the mesh that shares no nodes with the rest needs its own; a region that no term of the weak form covers has empty rows; a pressure may be known only up to a constant";

fn singular(what: &str, e: impl std::fmt::Debug) -> ErrorObject {
    fail(codes::LINALG_SINGULAR, format!("{what} failed: {e:?}")).with_hint(SINGULAR)
}

impl std::fmt::Debug for Factor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Factor")
            .field("n", &self.a.n)
            .field("method", &self.method())
            .finish()
    }
}

impl Factor {
    /// Factorizes; reuses the symbolic part of `old` when the nonzeros are
    /// the same. `stop` is asked between the symbolic and numeric parts;
    /// faer cannot be interrupted within one.
    pub fn new(a: Csr, method: Method, old: Option<Factor>, stop: Stop<'_>) -> Res<Factor> {
        stop.check()?;
        if method == Method::Cholesky || (method == Method::Auto && may_be_spd(&a)) {
            let sym = match &old {
                Some(Factor {
                    a: b,
                    symbolic: Symbolic::Llt(s),
                    ..
                }) if same_pattern(&a, b) => s.clone(),
                _ => SymbolicLlt::try_new(transposed(&a)?.symbolic(), Side::Lower)
                    .map_err(|e| singular("symbolic Cholesky", e))?,
            };
            stop.check()?;
            match Llt::try_new_with_symbolic(sym.clone(), transposed(&a)?, Side::Lower) {
                Ok(f) => {
                    return Ok(Factor {
                        a,
                        fell_back: false,
                        indefinite: false,
                        symbolic: Symbolic::Llt(sym),
                        numeric: Numeric::Llt(f),
                    });
                }
                Err(e) if method == Method::Cholesky => {
                    return Err(singular(
                        "Cholesky (the matrix is not positive definite)",
                        e,
                    ));
                }
                // Symmetric but not positive definite.
                Err(_) => {
                    let mut f = Factor::after_cholesky(a, old, stop)?;
                    f.indefinite = true;
                    return Ok(f);
                }
            }
        }
        let sym = match old {
            Some(Factor {
                a: b,
                symbolic: Symbolic::Lu(s),
                ..
            }) if same_pattern(&a, &b) => s,
            _ => SymbolicLu::try_new(transposed(&a)?.symbolic())
                .map_err(|e| singular("symbolic LU", e))?,
        };
        stop.check()?;
        let f = Lu::try_new_with_symbolic(sym.clone(), transposed(&a)?)
            .map_err(|e| singular("LU", e))?;
        Ok(Factor {
            fell_back: false,
            indefinite: method == Method::Auto && negative_diagonal(&a),
            a,
            symbolic: Symbolic::Lu(sym),
            numeric: Numeric::Lu(Box::new(f)),
        })
    }

    /// LU for a matrix with which Cholesky failed.
    pub fn after_cholesky(a: Csr, old: Option<Factor>, stop: Stop<'_>) -> Res<Factor> {
        let mut f = Factor::new(a, Method::Lu, old, stop)?;
        f.fell_back = true;
        Ok(f)
    }

    /// Name for the report.
    pub fn method(&self) -> &'static str {
        match self.numeric {
            Numeric::Lu(_) => "sparse LU (faer)",
            Numeric::Llt(_) => "sparse Cholesky (faer)",
        }
    }

    /// Solves in place, without refinement.
    pub fn apply(&self, x: &mut [f64]) {
        if x.is_empty() {
            return;
        }
        let mut c = ColMut::from_slice_mut(x);
        match &self.numeric {
            // The factors are of the transpose.
            Numeric::Lu(f) => f.solve_transpose_in_place(c.rb_mut()),
            Numeric::Llt(f) => f.solve_in_place(c.rb_mut()),
        }
    }
}
