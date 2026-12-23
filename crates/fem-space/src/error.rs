//! Errors of fem-space, each with its catalog code ("Mesh, topology and
//! spaces"). A failure names the builder (module or kernel default), the
//! cell and the dof.

use fem_ids::{Category, ErrorCode, codes};
use fem_mesh::MeshError;
use fem_pxf::PxfError;

/// Shorthand for results of this crate.
pub type Result<T> = std::result::Result<T, SpaceError>;

/// Everything fem-space can refuse.
#[derive(Debug, thiserror::Error)]
pub enum SpaceError {
    /// The element does not support the cell (or the order).
    #[error("element {element} does not support {cell}: {msg}")]
    ElementCell {
        /// The element.
        element: String,
        /// The cell type.
        cell: String,
        /// Why.
        msg: String,
    },
    /// A unit problem.
    #[error("space units: {0}")]
    Units(String),
    /// A dof index out of range.
    #[error("{source_name}: cell {cell} lists dof {dof}, but the space has {num} dofs")]
    DofRange {
        /// Builder.
        source_name: String,
        /// The cell.
        cell: usize,
        /// The dof.
        dof: i64,
        /// Dofs in the space.
        num: usize,
    },
    /// A dof no cell uses.
    #[error("{source_name}: dof {dof} is not used by any cell")]
    DofUnused {
        /// Builder.
        source_name: String,
        /// The dof.
        dof: usize,
    },
    /// Two cells disagree on the dofs of an entity they share.
    #[error("{source_name}: {msg}")]
    ShareMismatch {
        /// Builder.
        source_name: String,
        /// Which cells and which entity.
        msg: String,
    },
    /// An extraction matrix of the wrong shape.
    #[error("{source_name}: {msg}")]
    ExtractionShape {
        /// Builder.
        source_name: String,
        /// What was expected.
        msg: String,
    },
    /// Interpolation needs functionals the element does not have.
    #[error("{0}")]
    NoFunctionals(String),
    /// A CellMap that does not fit the meshes, or a point it cannot place
    /// (D-097).
    #[error("cell map: {0}")]
    CellMap(String),
    /// Constraints that depend on each other in a loop.
    #[error("{source_name}: constraints form a loop through dofs {dofs:?}")]
    ConstraintCycle {
        /// Builder.
        source_name: String,
        /// The dofs in the loop.
        dofs: Vec<i32>,
    },
    /// A module behind one of the space's plugs failed.
    #[error("{module}: {msg}")]
    Module {
        /// The error's code.
        code: ErrorCode,
        /// The module.
        module: String,
        /// What happened.
        msg: String,
    },
    /// A mesh or topology error.
    #[error(transparent)]
    Mesh(#[from] MeshError),
    /// A PXF error.
    #[error(transparent)]
    Pxf(#[from] PxfError),
}

impl SpaceError {
    /// The catalog code.
    pub fn code(&self) -> ErrorCode {
        match self {
            SpaceError::ElementCell { .. } => codes::SPACE_ELEMENT_CELL,
            SpaceError::Units(_) => codes::SPACE_UNITS,
            SpaceError::DofRange { .. } => codes::SPACE_DOF_RANGE,
            SpaceError::DofUnused { .. } => codes::SPACE_DOF_UNUSED,
            SpaceError::ShareMismatch { .. } => codes::SPACE_SHARE_MISMATCH,
            SpaceError::ExtractionShape { .. } => codes::SPACE_EXTRACTION_SHAPE,
            SpaceError::NoFunctionals(_) => codes::SPACE_NO_FUNCTIONALS,
            SpaceError::CellMap(_) => codes::SPACE_CELL_MAP,
            SpaceError::ConstraintCycle { .. } => codes::SPACE_CONSTRAINT_CYCLE,
            SpaceError::Module { code, .. } => *code,
            SpaceError::Mesh(e) => e.code(),
            SpaceError::Pxf(e) => e.code(),
        }
    }

    /// The category of the code.
    pub fn category(&self) -> Category {
        self.code().category().unwrap_or(Category::Internal)
    }
}
