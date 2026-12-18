//! Bezier extraction (D-043, D-083): the matrix C_cell that turns a cell's
//! element basis (e.g. Bernstein) into the space's basis (splines),
//! `N_cell = C_cell * B`. Stored as small pieces and built on the fly.

use crate::{Result, SpaceError};

/// How a space stores its extraction matrices.
#[derive(Clone, Debug, PartialEq)]
pub enum Extraction {
    /// Tensor-product splines: per direction, one `(p+1) x (p+1)` matrix
    /// per knot span; a cell's matrix is the Kronecker product of its
    /// spans' matrices (never stored whole).
    Tensor {
        /// `p + 1` per direction.
        sizes: Vec<usize>,
        /// Per direction: spans x (p+1) x (p+1), row-major.
        per_dir: Vec<Vec<f64>>,
        /// Per cell: its span in each direction.
        span_of_cell: Vec<[i32; 3]>,
    },
    /// Distinct matrices and an index per cell (non-tensor splines).
    Table {
        /// Rows of each matrix (cell dofs).
        n: usize,
        /// Columns (element basis functions).
        m: usize,
        /// Distinct matrices, `U x n x m`.
        unique: Vec<f64>,
        /// Per cell: which matrix.
        of_cell: Vec<i32>,
    },
    /// The function_space module applies it itself.
    Module,
}

impl Extraction {
    /// `(rows, cols)` of every cell's matrix, if stored here.
    pub fn shape(&self) -> Option<(usize, usize)> {
        match self {
            Extraction::Tensor { sizes, .. } => {
                let n = sizes.iter().product();
                Some((n, n))
            }
            Extraction::Table { n, m, .. } => Some((*n, *m)),
            Extraction::Module => None,
        }
    }

    /// The matrix of one cell, row-major (`None` for [`Extraction::Module`]).
    pub fn cell_matrix(&self, cell: usize) -> Option<Vec<f64>> {
        match self {
            Extraction::Tensor {
                sizes,
                per_dir,
                span_of_cell,
            } => {
                let mut out = vec![1.0];
                let mut n = 1;
                // Kronecker product, last direction slowest, so the first direction
                // runs fastest (pxf-1 tensor order).
                for (d, &s) in sizes.iter().enumerate().rev() {
                    let span = span_of_cell[cell][d] as usize;
                    let m = &per_dir[d][span * s * s..(span + 1) * s * s];
                    let nn = n * s;
                    let mut next = vec![0.0; nn * nn];
                    for a in 0..s {
                        for b in 0..s {
                            let f = m[a * s + b];
                            if f == 0.0 {
                                continue;
                            }
                            for i in 0..n {
                                for j in 0..n {
                                    next[(i * s + a) * nn + (j * s + b)] = out[i * n + j] * f;
                                }
                            }
                        }
                    }
                    out = next;
                    n = nn;
                }
                Some(out)
            }
            Extraction::Table {
                n,
                m,
                unique,
                of_cell,
            } => {
                let k = of_cell[cell] as usize;
                Some(unique[k * n * m..(k + 1) * n * m].to_vec())
            }
            Extraction::Module => None,
        }
    }

    /// Checks sizes against the cell dofs and element basis size.
    pub fn check(&self, ncells: usize, cell_dofs: usize, basis: usize, source: &str) -> Result<()> {
        let fail = |msg: String| {
            Err(SpaceError::ExtractionShape {
                source_name: source.into(),
                msg,
            })
        };
        match self {
            Extraction::Tensor {
                sizes,
                per_dir,
                span_of_cell,
            } => {
                if sizes.len() != per_dir.len() || span_of_cell.len() != ncells {
                    return fail(format!(
                        "tensor extraction: {} sizes, {} directions, {} cells listed for {ncells} cells",
                        sizes.len(),
                        per_dir.len(),
                        span_of_cell.len()
                    ));
                }
                for (d, (&s, m)) in sizes.iter().zip(per_dir).enumerate() {
                    if s == 0 || m.len() % (s * s) != 0 {
                        return fail(format!(
                            "direction {d}: {} values is not a whole number of {s}x{s} matrices",
                            m.len()
                        ));
                    }
                    let spans = m.len() / (s * s);
                    if let Some(c) = span_of_cell
                        .iter()
                        .position(|sp| sp[d] < 0 || sp[d] as usize >= spans)
                    {
                        return fail(format!("cell {c}: span out of range in direction {d}"));
                    }
                }
            }
            Extraction::Table {
                n,
                m,
                unique,
                of_cell,
            } => {
                if n * m == 0 || unique.len() % (n * m) != 0 || of_cell.len() != ncells {
                    return fail(format!(
                        "table extraction: {} values for {n}x{m} matrices, {} cells listed for {ncells}",
                        unique.len(),
                        of_cell.len()
                    ));
                }
                let u = unique.len() / (n * m);
                if let Some(c) = of_cell.iter().position(|&k| k < 0 || k as usize >= u) {
                    return fail(format!("cell {c}: matrix index out of range"));
                }
            }
            Extraction::Module => return Ok(()),
        }
        let (r, c) = self.shape().expect("stored");
        if r != cell_dofs || c != basis {
            return fail(format!(
                "matrices are {r}x{c}, cells have {cell_dofs} dofs and the element {basis} basis functions"
            ));
        }
        Ok(())
    }
}
