//! The crate's error type.

use fem_ids::{Category, ErrorCode, codes};
use fem_pxf::PxfError;

/// Errors from fem-mesh. Each names the block, cell or facet involved.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MeshError {
    /// A cell lists the same point twice.
    #[error("block {block}, cell {cell}: point {point} appears twice")]
    RepeatedVertex {
        /// Block number.
        block: usize,
        /// Cell number in the block.
        cell: usize,
        /// The repeated point.
        point: i32,
    },
    /// Two cells have the same vertices.
    #[error("cell {second} is cell {first} once more: both have the vertices at points {points:?}{}", more(*.others))]
    RepeatedCell {
        /// Number of the one that comes first, counted through all blocks.
        first: usize,
        /// Number of the other one.
        second: usize,
        /// The points of its vertices.
        points: Vec<i32>,
        /// How many more cells repeat one.
        others: usize,
    },
    /// More than two cells meet at one facet of a mesh that fills its space.
    #[error("the cells {cells:?} share the {} with the vertices at points {points:?}; at most two cells can", if points.len() == 2 { "edge" } else { "face" })]
    SharedFacet {
        /// The cells, counted through all blocks.
        cells: Vec<i32>,
        /// The points of its vertices.
        points: Vec<i32>,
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
    /// Cells with a non-positive Jacobian at a vertex (D-077).
    #[error("{}", inverted(.cells, *.count))]
    InvertedCells {
        /// The first [`InvertedCell::MAX_LISTED`] of them.
        cells: Vec<InvertedCell>,
        /// How many there are.
        count: usize,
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
    /// Part of the design that this kernel refuses to run
    /// (docs/deferred.md).
    #[error("{0}")]
    NotSupported(String),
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
            MeshError::RepeatedVertex { .. } => codes::MESH_REPEATED_VERTEX_IN_CELL,
            MeshError::RepeatedCell { .. } => codes::MESH_REPEATED_CELL,
            MeshError::SharedFacet { .. } => codes::MESH_SHARED_FACET,
            MeshError::UnknownCellType { .. } => codes::MESH_UNKNOWN_CELL_TYPE,
            MeshError::RefCellInvalid { .. } => codes::MESH_REFCELL_INVALID,
            MeshError::FacetNotFound { .. } => codes::MESH_FACET_NOT_FOUND,
            MeshError::InvertedCells { .. } => codes::MESH_INVERTED_CELL,
            MeshError::OrderingUnknown { .. } => codes::MESH_ORDERING_UNKNOWN,
            MeshError::Units { .. } => codes::MESH_UNITS,
            MeshError::Array(_) => codes::MESH_ARRAY,
            MeshError::NotSupported(_) => codes::PLAN_NOT_SUPPORTED,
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

/// One inverted cell, as the diagnostic shows it (L-24).
#[derive(Clone, Debug, PartialEq)]
pub struct InvertedCell {
    /// Block number.
    pub block: usize,
    /// Cell number in the block.
    pub cell: usize,
    /// Its cell type.
    pub cell_type: String,
    /// The mesh points of its vertices, in the order the mesh lists them.
    pub vertices: Vec<i32>,
    /// Signed length, area or volume.
    pub volume: f64,
    /// Local vertex where the Jacobian determinant is smallest.
    pub vertex: usize,
    /// That determinant.
    pub det: f64,
    /// The cell's centroid.
    pub at: [f64; 3],
}

impl InvertedCell {
    /// The cells an error lists; the others are only counted.
    pub const MAX_LISTED: usize = 20;
}

fn more(others: usize) -> String {
    match others {
        0 => String::new(),
        1 => "; one more cell is repeated".into(),
        n => format!("; {n} more cells are repeated"),
    }
}

fn inverted(cells: &[InvertedCell], count: usize) -> String {
    let mut s = match count {
        1 => "1 cell is inverted:".to_string(),
        n => format!("{n} cells are inverted:"),
    };
    for c in cells {
        let what = if c.volume > 0.0 {
            "it is folded over at a corner"
        } else {
            "its vertices are listed in the wrong order"
        };
        s += &format!(
            "\n  block {}, cell {} ({}), vertices {:?}, near {:?}: signed volume {:.3e}, Jacobian determinant {:.3e} at vertex {}; {what}",
            c.block, c.cell, c.cell_type, c.vertices, c.at, c.volume, c.det, c.vertex
        );
    }
    if count > cells.len() {
        s += &format!("\n  and {} more", count - cells.len());
    }
    s + "\nThe kernel does not reorder cells: list the vertices as pxf-1 does (positive Jacobian), or repair the mesh. When it is a whole surface, its outline goes round clockwise: in Gmsh, turn its Curve Loop round (the signs and the order of the curves)"
}
