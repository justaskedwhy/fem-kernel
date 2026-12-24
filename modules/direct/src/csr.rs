//! The CSR matrix the solver modules work on.

use fem_module_rt::{Obj, Res, codes, fail};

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
    /// The kernel says it is symmetric.
    pub symmetric: bool,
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
            symmetric: o.meta()["symmetric"] == true || o.meta()["spd_hint"] == true,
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
}
