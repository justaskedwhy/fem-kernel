//! Patterns and CSR matrices (D-046, D-076: i64 offsets, i32 columns).

use std::sync::Arc;

use fem_ids::Hash256;
use fem_pxf::{DType, PxfBuilder, PxfObject};
use fem_shm::Allocator;
use fem_units::Unit;
use serde_json::json;

use crate::{AssemblyError, Result};

/// Which entries can be non-zero. Built once, reused every Newton and
/// time step; never changed in place.
#[derive(Clone, Debug, PartialEq)]
pub struct Pattern {
    /// Rows.
    pub rows: usize,
    /// Columns.
    pub cols: usize,
    /// `(rows + 1,)` offsets.
    pub indptr: Vec<i64>,
    /// `(nnz,)` columns, sorted per row.
    pub indices: Vec<i32>,
    /// Cache key: (row space, column space, constraints).
    pub key: Hash256,
}

impl Pattern {
    /// Stored entries.
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Position of `(r, c)` in `indices`, if stored.
    pub fn find(&self, r: usize, c: i32) -> Option<usize> {
        let (a, b) = (self.indptr[r] as usize, self.indptr[r + 1] as usize);
        self.indices[a..b].binary_search(&c).ok().map(|k| a + k)
    }

    pub(crate) fn pos(&self, r: i32, c: i32) -> Result<usize> {
        self.find(r as usize, c)
            .ok_or(AssemblyError::PatternMiss { row: r, col: c })
    }
}

/// A matrix over a shared pattern.
#[derive(Clone, Debug, PartialEq)]
pub struct CsrMatrix {
    /// The pattern.
    pub pattern: Arc<Pattern>,
    /// `(nnz,)` values.
    pub data: Vec<f64>,
}

impl CsrMatrix {
    /// Zeros over `pattern`.
    pub fn zeros(pattern: Arc<Pattern>) -> CsrMatrix {
        let n = pattern.nnz();
        CsrMatrix {
            pattern,
            data: vec![0.0; n],
        }
    }

    /// `y = A x`.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        let p = &self.pattern;
        (0..p.rows)
            .map(|r| {
                (p.indptr[r] as usize..p.indptr[r + 1] as usize)
                    .map(|k| self.data[k] * x[p.indices[k] as usize])
                    .sum()
            })
            .collect()
    }

    /// Entry `(r, c)`, zero when not stored.
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.pattern.find(r, c as i32).map_or(0.0, |k| self.data[k])
    }

    /// The diagonal entries; 0 for one that is not stored.
    pub fn diagonal(&self) -> Vec<f64> {
        let p = &self.pattern;
        let one = |r: usize| {
            let mut row = p.indptr[r] as usize..p.indptr[r + 1] as usize;
            let k = row.find(|&k| p.indices[k] as usize == r);
            k.map_or(0.0, |k| self.data[k])
        };
        (0..p.rows.min(p.cols)).map(one).collect()
    }

    /// Whether every entry equals its mirror image, up to the rounding of
    /// assembly: 1e-13 of the largest entry of both rows. One pass over the
    /// entries that ends at the first difference.
    pub fn is_symmetric(&self) -> bool {
        self.is_symmetric_to(1e-13)
    }

    /// The same with another share of the largest entry than 1e-13.
    pub fn is_symmetric_to(&self, tol: f64) -> bool {
        let p = &self.pattern;
        if p.rows != p.cols {
            return false;
        }
        let row = |r: usize| p.indptr[r] as usize..p.indptr[r + 1] as usize;
        let largest: Vec<f64> = (0..p.rows)
            .map(|r| self.data[row(r)].iter().fold(0.0, |m, v| v.abs().max(m)))
            .collect();
        // Rows come in order, so the columns asked of a row only grow.
        // Without a stored mirror image the entry must be next to 0.
        let mut next: Vec<usize> = (0..p.rows).map(|r| row(r).start).collect();
        for i in 0..p.rows {
            for k in row(i) {
                let j = p.indices[k] as usize;
                let small = tol * largest[i].min(largest[j]);
                while next[j] < row(j).end && (p.indices[next[j]] as usize) < i {
                    next[j] += 1;
                }
                let stored = next[j] < row(j).end && p.indices[next[j]] as usize == i;
                let mirror = if stored { self.data[next[j]] } else { 0.0 };
                let d = (self.data[k] - mirror).abs();
                if d.is_nan() || d > small {
                    return false;
                }
            }
        }
        true
    }

    /// As a `CsrMatrix/1.0` object, values in `unit`. Its `symmetric` is
    /// what the values say.
    pub fn to_pxf(&self, alloc: &Allocator, unit: Unit) -> Result<PxfObject> {
        let p = &self.pattern;
        let mut b = PxfBuilder::of::<fem_pxf::types::CsrMatrix>(
            alloc,
            json!({"shape": [p.rows, p.cols], "symmetric": self.is_symmetric()}),
        )
        .shared();
        let ip = b.array("indptr", DType::I64, &[p.rows + 1], None)?;
        let ix = b.array("indices", DType::I32, &[p.nnz()], None)?;
        let d = b.array("data", DType::F64, &[p.nnz()], Some(unit))?;
        b.fill_from(ip, &p.indptr)?;
        b.fill_from(ix, &p.indices)?;
        b.fill_from(d, &self.data)?;
        Ok(b.finish()?)
    }

    /// Reads a `CsrMatrix/1.0` object.
    pub fn from_pxf(obj: &PxfObject) -> Result<CsrMatrix> {
        let shape = &obj.meta()["shape"];
        let rows = shape[0].as_u64().unwrap_or(0) as usize;
        let cols = shape[1].as_u64().unwrap_or(0) as usize;
        let indptr: Vec<i64> = obj.array("indptr")?.to_vec()?;
        let indices: Vec<i32> = obj.array("indices")?.to_vec()?;
        let data: Vec<f64> = obj.array("data")?.to_vec()?;
        if indptr.len() != rows + 1 || indices.len() != data.len() {
            return Err(AssemblyError::SpaceMismatch(
                "CsrMatrix arrays disagree with its shape".into(),
            ));
        }
        let key = Hash256(*blake3::hash(&obj.content_hash().0).as_bytes());
        Ok(CsrMatrix {
            pattern: Arc::new(Pattern {
                rows,
                cols,
                indptr,
                indices,
                key,
            }),
            data,
        })
    }
}

/// A plain vector as a `Vector/1.0` object.
pub fn vector_to_pxf(
    alloc: &Allocator,
    values: &[f64],
    unit: Unit,
    meta: serde_json::Value,
) -> Result<PxfObject> {
    let mut b = PxfBuilder::of::<fem_pxf::types::Vector>(alloc, meta).shared();
    let s = b.array("values", DType::F64, &[values.len()], Some(unit))?;
    b.fill_from(s, values)?;
    Ok(b.finish()?)
}

/// The numbers of a `Vector/1.0` object.
pub fn vector_from_pxf(obj: &PxfObject) -> Result<Vec<f64>> {
    Ok(obj.array("values")?.to_vec()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn csr(rows: &[&[(i32, f64)]]) -> CsrMatrix {
        let mut indptr = vec![0];
        for r in rows {
            indptr.push(indptr[indptr.len() - 1] + r.len() as i64);
        }
        let all = rows.iter().flat_map(|r| r.iter());
        CsrMatrix {
            data: all.clone().map(|e| e.1).collect(),
            pattern: Arc::new(Pattern {
                rows: rows.len(),
                cols: rows.len(),
                indptr,
                indices: all.map(|e| e.0).collect(),
                key: Hash256([0; 32]),
            }),
        }
    }

    #[test]
    fn symmetry_is_measured() {
        let yes = |rows: &[&[(i32, f64)]]| csr(rows).is_symmetric();
        assert!(yes(&[]));
        let up = 1.0 + 4.0 * f64::EPSILON;
        assert!(yes(&[
            &[(0, 4.0), (1, 1.0), (2, 2.0)],
            &[(0, up), (1, 4.0)],
            &[(0, 2.0), (2, 0.0)],
        ]));
        // A value, an entry on one side only (above and below), not a number.
        assert!(!yes(&[&[(0, 4.0), (1, 1.0)], &[(0, 1.1), (1, 4.0)]]));
        assert!(!yes(&[&[(0, 4.0), (1, 1.0)], &[(1, 4.0)]]));
        assert!(!yes(&[&[(0, 4.0)], &[(0, 1.0), (1, 4.0)]]));
        assert!(!yes(&[&[(0, f64::NAN)]]));
        // One-sided zeros are fine, and so is a weak coupling told apart.
        assert!(yes(&[&[(0, 4.0), (1, 0.0)], &[(1, 4.0)]]));
        assert!(!yes(&[&[(0, 4.0), (1, 1e-9)], &[(0, -1e-9), (1, 4.0)]]));
    }
}
