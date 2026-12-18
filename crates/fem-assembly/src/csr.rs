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

    /// As a `CsrMatrix/1.0` object, values in `unit`.
    pub fn to_pxf(&self, alloc: &Allocator, unit: Unit, symmetric: bool) -> Result<PxfObject> {
        let p = &self.pattern;
        let mut b = PxfBuilder::of::<fem_pxf::types::CsrMatrix>(
            alloc,
            json!({"shape": [p.rows, p.cols], "symmetric": symmetric}),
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
