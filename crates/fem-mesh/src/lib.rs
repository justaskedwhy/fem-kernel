//! `fem-mesh` (layer L1): mesh topology, reference cells, orientation,
//! facets and checks.
//!
//! It turns a `Mesh` PXF object into something the kernel can walk: which
//! cells touch which edges, faces and facets, and how each edge and face is
//! oriented (D-024). It also owns the reference-cell registry (D-042) and
//! the node-ordering converters (D-017). It knows shapes and connections
//! only: nothing about basis functions, dofs or equations (fem-space,
//! fem-form), and it never calls modules.
//!
//! ```text
//! let reg  = RefCellRegistry::builtin();
//! let mesh = Arc::new(Mesh::from_pxf(obj, &reg)?);   // stage-2 checks
//! let topo = Topology::new(mesh.clone());
//! let c2e  = topo.connectivity(ctx, 2, 1)?;          // cell -> edges
//! let ori  = topo.orientations(ctx)?;                // edge flips, face codes
//! let fm   = topo.facet_map(ctx)?;                   // tagged facets -> (cell, local facet)
//! ```

#![forbid(unsafe_code)]

mod error;
mod geometry;
mod mesh;
pub mod ordering;
mod orient;
mod poly;
pub mod polygon;
mod refcell;
mod scale;
mod topology;

pub use error::{InvertedCell, MeshError, Result};
pub use geometry::flat_size;
pub use mesh::{CellBlock, FacetBlock, LocalList, Mesh, PolyFaces, is_mesh};
pub use ordering::{OrderingTable, Orderings, Rename, rename_cells};
pub use orient::{Orientations, face_code};
pub use refcell::{CellTypeId, Like, MAX_ORDER, NodeLayout, OrientRule, RefCell, RefCellRegistry};
pub use scale::in_unit;
pub use topology::{Csr, FacetMap, HangingEdge, HangingFace, Topology, TopologyNeeds};

#[cfg(test)]
mod tests;
