//! The crate's error type.

use fem_ids::{Category, ErrorCode, codes};
use fem_shm::ShmError;

use crate::DType;

/// Errors from fem-pxf. Every variant names the array (and the other array,
/// for shape disagreements) so a module author sees what is wrong.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PxfError {
    /// The header's PXF version is not one this kernel reads.
    #[error("PXF version {found} is not supported (this kernel reads {supported})")]
    Version {
        /// Version in the header.
        found: String,
        /// Versions this kernel reads.
        supported: &'static str,
    },
    /// The header does not match its schema (unknown type, bad meta, bad
    /// array path, unit that does not parse).
    #[error("{schema}: {message}")]
    Schema {
        /// The schema checked against, e.g. `Mesh/1.0`.
        schema: String,
        /// What is wrong, with the path inside the header.
        message: String,
    },
    /// A required array is missing.
    #[error("{schema}: required array `{path}` is missing")]
    MissingArray {
        /// The schema.
        schema: String,
        /// The array path.
        path: String,
    },
    /// An array has the wrong element type.
    #[error("array `{path}` is {found}, expected {expected}")]
    Dtype {
        /// The array path.
        path: String,
        /// What the schema or the caller wants.
        expected: DType,
        /// What the array holds.
        found: DType,
    },
    /// Shapes disagree: a shape symbol has two values, or an array has the
    /// wrong rank or a wrong fixed size.
    #[error("array `{path}`: {message}")]
    Shape {
        /// The array path.
        path: String,
        /// What disagrees, naming the other array when there is one.
        message: String,
    },
    /// An index value is outside its range.
    #[error("array `{path}`: entry {position} is {value}, outside 0..{bound}")]
    IndexRange {
        /// The array path.
        path: String,
        /// Flat position of the bad entry.
        position: usize,
        /// The bad value.
        value: i64,
        /// The exclusive upper bound.
        bound: i64,
    },
    /// More than 2^31 - 1 items for an i32 index (D-076).
    #[error("array `{path}`: {count} items do not fit an i32 index (limit 2^31 - 1)")]
    IndexOverflow {
        /// The array path.
        path: String,
        /// The count.
        count: u64,
    },
    /// A physical array has no unit (D-015).
    #[error("array `{path}` has no unit; write \"1\" if it is dimensionless")]
    UnitMissing {
        /// The array path.
        path: String,
    },
    /// A reference names an unknown segment, or an offset outside it.
    #[error("bad reference `{reference}`: {message}")]
    BadRef {
        /// The reference as written.
        reference: String,
        /// Why it is bad.
        message: String,
    },
    /// HDF5 file unreadable or not a PXF layout.
    #[error("HDF5: {0}")]
    Hdf5(String),
    /// A bin file is truncated or its hash does not match.
    #[error("corrupt bin file {path}: {message}")]
    BinCorrupt {
        /// The file.
        path: String,
        /// What is wrong.
        message: String,
    },
    /// An OS-level read or write failed.
    #[error("{path}: {message}")]
    Io {
        /// The file.
        path: String,
        /// The OS message.
        message: String,
    },
    /// fem-shm refused (out of memory, mapping failed).
    #[error(transparent)]
    Shm(#[from] ShmError),
}

impl PxfError {
    /// The catalog code.
    pub fn code(&self) -> ErrorCode {
        match self {
            PxfError::Version { .. } => codes::PXF_VERSION,
            PxfError::Schema { .. } => codes::PXF_SCHEMA,
            PxfError::MissingArray { .. } => codes::PXF_MISSING_ARRAY,
            PxfError::Dtype { .. } => codes::PXF_DTYPE,
            PxfError::Shape { .. } => codes::PXF_SHAPE,
            PxfError::IndexRange { .. } => codes::PXF_INDEX_RANGE,
            PxfError::IndexOverflow { .. } => codes::PXF_INDEX_OVERFLOW,
            PxfError::UnitMissing { .. } => codes::PXF_UNIT_MISSING,
            PxfError::BadRef { .. } => codes::PXF_BAD_REF,
            PxfError::Hdf5(_) => codes::PXF_HDF5,
            PxfError::BinCorrupt { .. } => codes::PXF_BIN_CORRUPT,
            PxfError::Io { .. } => codes::PXF_IO,
            PxfError::Shm(e) => e.code(),
        }
    }

    /// The category, from the catalog.
    pub fn category(&self) -> Category {
        self.code().category().expect("pxf codes have categories")
    }

    /// The boundary form (D-049): an [`fem_schema::ErrorObject`].
    pub fn to_error_object(&self) -> fem_schema::ErrorObject {
        fem_schema::ErrorObject::new(self.code(), self.to_string())
    }

    pub(crate) fn io(path: &std::path::Path, e: std::io::Error) -> PxfError {
        PxfError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        }
    }

    pub(crate) fn schema(schema: impl Into<String>, message: impl Into<String>) -> PxfError {
        PxfError::Schema {
            schema: schema.into(),
            message: message.into(),
        }
    }
}

/// Result with [`PxfError`].
pub type Result<T, E = PxfError> = std::result::Result<T, E>;
