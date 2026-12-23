//! Sparse factorizations of CSR matrices with faer. Shared with the eigen
//! module by path.

use faer::linalg::solvers::Solve;
use faer::prelude::ReborrowMut;
use faer::sparse::linalg::solvers::{Llt, Lu, SymbolicLlt, SymbolicLu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{ColMut, Side};
use fem_module_rt::{ErrorObject, Obj, Res, codes, fail};

/// A square CSR matrix that owns its arrays.
#[derive(Clone, Debug, Default)]
pub struct Csr {
    /// Rows.
    pub n: usize,
    /// Row starts.
    pub indptr: Vec<usize>,
    /// Columns.
    pub indices: Vec<usize>,
    /// Values.
    pub data: Vec<f64>,
    /// The kernel says it is symmetric positive definite.
    pub spd: bool,
}

impl Csr {
    /// Reads a `CsrMatrix`; rows need not be sorted.
    pub fn read(o: &Obj<'_>) -> Res<Csr> {
        let shape = &o.meta()["shape"];
        let (n, m) = (
            shape[0].as_u64().unwrap_or(0),
            shape[1].as_u64().unwrap_or(0),
        );
        if n != m {
            return Err(fail(
                codes::HOST_PORT_TYPE,
                format!("the matrix is {n} x {m}, a square one is needed"),
            ));
        }
        let mut a = Csr {
            n: n as usize,
            indptr: o.i64("indptr")?.iter().map(|&i| i as usize).collect(),
            indices: o.i32("indices")?.iter().map(|&i| i as usize).collect(),
            data: o.f64("data")?.to_vec(),
            spd: o.meta()["spd_hint"] == true,
        };
        if a.data.iter().any(|v| !v.is_finite()) {
            return Err(fail(
                codes::LINALG_SINGULAR,
                "the matrix has entries that are not finite",
            ));
        }
        a.sort();
        Ok(a)
    }

    fn sort(&mut self) {
        for r in 0..self.n {
            let (lo, hi) = (self.indptr[r], self.indptr[r + 1]);
            if self.indices[lo..hi].windows(2).all(|w| w[0] < w[1]) {
                continue;
            }
            let mut row: Vec<(usize, f64)> =
                (lo..hi).map(|k| (self.indices[k], self.data[k])).collect();
            row.sort_by_key(|e| e.0);
            for (k, (j, v)) in row.into_iter().enumerate() {
                self.indices[lo + k] = j;
                self.data[lo + k] = v;
            }
        }
    }

    /// `y = A x`.
    pub fn mul(&self, x: &[f64], y: &mut [f64]) {
        for (r, y) in y.iter_mut().enumerate() {
            *y = (self.indptr[r]..self.indptr[r + 1])
                .map(|k| self.data[k] * x[self.indices[k]])
                .sum();
        }
    }

    /// True if both have the same nonzeros.
    pub fn same_pattern(&self, o: &Csr) -> bool {
        self.n == o.n && self.indptr == o.indptr && self.indices == o.indices
    }

    /// The transpose, as faer's column storage sees the rows.
    fn transposed(&self) -> Res<SparseColMatRef<'_, usize, f64>> {
        let s =
            SymbolicSparseColMatRef::new_checked(self.n, self.n, &self.indptr, None, &self.indices);
        Ok(SparseColMatRef::new(s, &self.data))
    }
}

/// Which factorization to use.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum Method {
    /// By the matrix.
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
    symbolic: Symbolic,
    numeric: Numeric,
}

fn singular(what: &str, e: impl std::fmt::Debug) -> ErrorObject {
    fail(codes::LINALG_SINGULAR, format!("{what} failed: {e:?}"))
        .with_hint("a singular matrix often means missing boundary conditions, or a field fixed only up to a constant")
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
    /// the same.
    pub fn new(a: Csr, method: Method, old: Option<Factor>) -> Res<Factor> {
        if method == Method::Cholesky || (method == Method::Auto && a.spd) {
            let sym = match old {
                Some(Factor {
                    a: b,
                    symbolic: Symbolic::Llt(s),
                    ..
                }) if a.same_pattern(&b) => s,
                _ => SymbolicLlt::try_new(a.transposed()?.symbolic(), Side::Lower)
                    .map_err(|e| singular("symbolic Cholesky", e))?,
            };
            match Llt::try_new_with_symbolic(sym.clone(), a.transposed()?, Side::Lower) {
                Ok(f) => {
                    return Ok(Factor {
                        a,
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
                // The hint was wrong: LU still works.
                Err(_) => return Factor::new(a, Method::Lu, None),
            }
        }
        let sym = match old {
            Some(Factor {
                a: b,
                symbolic: Symbolic::Lu(s),
                ..
            }) if a.same_pattern(&b) => s,
            _ => SymbolicLu::try_new(a.transposed()?.symbolic())
                .map_err(|e| singular("symbolic LU", e))?,
        };
        let f = Lu::try_new_with_symbolic(sym.clone(), a.transposed()?)
            .map_err(|e| singular("LU", e))?;
        Ok(Factor {
            a,
            symbolic: Symbolic::Lu(sym),
            numeric: Numeric::Lu(Box::new(f)),
        })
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

    /// Solves `A x = b`; gives x and the relative residual after each
    /// refinement step.
    pub fn solve(&self, b: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nb = norm(b);
        let mut x = b.to_vec();
        if nb == 0.0 {
            return (x, vec![0.0]);
        }
        self.apply(&mut x);
        let mut history: Vec<f64> = Vec::new();
        let mut r = vec![0.0; b.len()];
        loop {
            self.a.mul(&x, &mut r);
            for (r, b) in r.iter_mut().zip(b) {
                *r = b - *r;
            }
            let rel = norm(&r) / nb;
            history.push(rel);
            let better = history.len() < 2 || rel < 0.5 * history[history.len() - 2];
            if rel.is_nan() || rel <= 1e-14 || !better || history.len() > 3 {
                return (x, history);
            }
            self.apply(&mut r);
            for (x, d) in x.iter_mut().zip(&r) {
                *x += d;
            }
        }
    }
}
