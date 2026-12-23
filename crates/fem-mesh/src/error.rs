//! The crate's error type.

use fem_ids::{Category, ErrorCode, codes};
use fem_pxf::PxfError;

/// Errors from fem-mesh. Each names the block, cell or facet involved.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MeshError {
    /// A connectivity entry is not a valid point index.
    #[error("block {block}, cell {cell}: node {value} is not a point index (0..{points})")]
    BadIndex {
        /// Block number.
        block: usize,
        /// Cell number in the block.
        cell: usize,
        /// The bad value.
        value: i64,
        /// Number of points.
        points: usize,
    },
    /// A cell lists the same point twice.
    #[error("block {block}, cell {cell}: point {point} appears twice")]
    DuplicateVertex {
        /// Block number.
        block: usize,
        /// Cell number in the block.
        cell: usize,
        /// The repeated point.
        point: i32,
    },
    /// The cell type is not in the registry.
    #[error("cell type `{name}` is not registered{}", hint.as_deref().map(|h| format!(" ({h})")).unwrap_or_default())]
    UnknownCellType {
        /// The name in the mesh.
        name: String,
        /// Did-you-mean or why.
        hint: Option<String>,
    },
    /// A RefCell descriptor fails a check.
    #[error("reference cell `{name}` is invalid: {check}")]
    RefCellInvalid {
        /// Cell name.
        name: String,
        /// Which check failed.
        check: String,
    },
    /// A tagged facet is not a face of any cell.
    #[error("facet block {block}, facet {facet}: not a {} of any cell", if *dim == 1 { "edge" } else { "face" })]
    FacetNotFound {
        /// Facet block.
        block: usize,
        /// Facet number in the block.
        facet: usize,
        /// Facet dimension.
        dim: u8,
    },
    /// A cell has non-positive measure (D-077).
    #[error(
        "block {block}, cell {cell} is inverted (Jacobian determinant {det:.3e} at vertex {vertex}, near {at:?})"
    )]
    InvertedCell {
        /// Block number.
        block: usize,
        /// Cell number in the block.
        cell: usize,
        /// Local vertex where the determinant is not positive.
        vertex: usize,
        /// The determinant.
        det: f64,
        /// The cell's centroid.
        at: [f64; 3],
    },
    /// No converter between these node orderings.
    #[error("no node-ordering converter for `{cell}` from `{from}` to `{to}`")]
    OrderingUnknown {
        /// Cell type.
        cell: String,
        /// Source ordering.
        from: String,
        /// Target ordering.
        to: String,
    },
    /// Points without a length unit.
    #[error("points must carry a length unit (or 1 in a nondimensional problem), found {found}")]
    Units {
        /// What was found.
        found: String,
    },
    /// A mesh array is wrong for its cell type (wrong node count, missing
    /// block arrays).
    #[error("{0}")]
    Array(String),
    /// Another mesh check failed (non-finite coordinates, dimensions, ...).
    #[error("{0}")]
    Check(String),
    /// The PXF object itself is invalid.
    #[error(transparent)]
    Pxf(#[from] PxfError),
}

impl MeshError {
    /// The catalog code.
    pub fn code(&self) -> ErrorCode {
        match self {
            MeshError::BadIndex { .. } => codes::MESH_BAD_INDEX,
            MeshError::DuplicateVertex { .. } => codes::MESH_DUPLICATE_VERTEX,
            MeshError::UnknownCellType { .. } => codes::MESH_UNKNOWN_CELL_TYPE,
            MeshError::RefCellInvalid { .. } => codes::MESH_REFCELL_INVALID,
            MeshError::FacetNotFound { .. } => codes::MESH_FACET_NOT_FOUND,
            MeshError::InvertedCell { .. } => codes::MESH_INVERTED_CELL,
            MeshError::OrderingUnknown { .. } => codes::MESH_ORDERING_UNKNOWN,
            MeshError::Units { .. } => codes::MESH_UNITS,
            MeshError::Array(_) => codes::MESH_ARRAY,
            MeshError::Check(_) => codes::MESH_CHECK,
            MeshError::Pxf(e) => e.code(),
        }
    }

    /// The category, from the catalog.
    pub fn category(&self) -> Category {
        self.code().category().expect("mesh codes have categories")
    }

    /// The boundary form (D-049).
    pub fn to_error_object(&self) -> fem_schema::ErrorObject {
        fem_schema::ErrorObject::new(self.code(), self.to_string())
    }
}

/// Result with [`MeshError`].
pub type Result<T, E = MeshError> = std::result::Result<T, E>;
