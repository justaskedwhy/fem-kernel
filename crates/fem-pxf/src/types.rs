//! Marker types for the core object types (spec "Core object schemas").
//!
//! `fem_pxf::types::Mesh` names the PXF object type; the kernel's walkable
//! mesh is `fem_mesh::Mesh`, built from it.

use crate::spec::PxfType;

macro_rules! pxf_types {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {$(
        $(#[$doc])*
        #[derive(Copy, Clone, Debug, Default)]
        pub struct $name;
        impl PxfType for $name {
            const TYPE: &'static str = stringify!($name);
            const SCHEMA: &'static str = concat!(stringify!($name), "/1.0");
        }
    )*};
}

pxf_types!(
    /// A mesh in pxf-1 ordering.
    Mesh,
    /// A reference-cell descriptor (D-042).
    RefCell,
    /// A local element description.
    ElementSpec,
    /// Basis values and derivatives at reference points.
    BasisTable,
    /// Quadrature points and weights.
    QuadratureRule,
    /// Global dofs per cell.
    DofMap,
    /// Dense matrices per cell.
    LocalMatrices,
    /// Dense vectors per cell.
    LocalVectors,
    /// Sparse matrix in CSR form.
    CsrMatrix,
    /// A vector of dof values.
    Vector,
    /// A solution at one time.
    Solution,
    /// Values at nodes, cells, dofs or quadrature points.
    Field,
    /// What a solve did.
    LinalgReport,
    /// Parent cells after refining or coarsening (D-097).
    CellMap,
    /// Eigenpairs (D-118).
    EigenResult,
    /// A weak form as a JSON tree (D-028).
    WeakForm,
    /// The time structure of the equations (D-033).
    TimeSystem,
    /// General linear constraints (D-022).
    Constraints,
    /// What a function_space module builds (D-060).
    SpaceParts,
    /// A plain array on a port.
    Array,
    /// A linear operator without a matrix (D-089).
    Operator,
    /// Block structure of a mixed system (D-025).
    FieldSplit,
    /// Storage a form_transform asks for (D-041).
    AuxDecl,
    /// A block of cells for a formulation (D-063).
    CellBatch,
    /// A block of facets for a formulation (D-020).
    FacetBatch,
    /// Compiled kernels (D-030).
    CompiledFormulation,
    /// An error estimate per cell.
    ErrorIndicator,
    /// Connectivity tables of a mesh (D-077).
    MeshTopology,
);
