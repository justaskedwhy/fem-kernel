//! `fem-space` (layer L2): turns a mesh and an element choice into a
//! function space (D-043, D-060, D-082, D-083):
//!
//! - an **element** is local: a basis on the reference cell ([`Element`];
//!   built-in [`Lagrange`]);
//! - a **function space** is global: it numbers dofs, shares them between
//!   cells, adds the constraints it implies, and can interpolate or
//!   transfer ([`SpaceBuilder`]; the kernel's [`DefaultSpace`]);
//! - the **geometry map** is a field in a space behind one trait
//!   ([`GeometryMap`]; default [`NodeGeometry`] from the mesh nodes).
//!
//! Every builder's output passes the same checks ([`check`]) before it
//! becomes an immutable [`FunctionSpace`]. Assembly sees only the dof map,
//! extraction, constraints and geometry map, never which builder made
//! them. L2 projection is not here: it needs assembly (fem-exec).

mod constraints;
mod dofmap;
mod element;
mod error;
mod extraction;
mod geometry;
mod lagrange;
mod poly;
mod polygon;
mod space;
mod transfer;

pub use constraints::Constraints;
pub use dofmap::{DefaultSpace, DofMap};
pub use element::{BasisTable, Element, ElementSpec, LocalFunctionals, MapKind};
pub use error::{Result, SpaceError};
pub use extraction::Extraction;
pub use geometry::{GeomTable, GeometryMap, NodeGeometry};
pub use lagrange::{Lagrange, Perms, nodal_perms};
pub use polygon::{Polygonal, nodal};
pub use space::{
    BlockElements, EVALUATE_CELLS, Extractor, FunctionSpace, SpaceBuilder, SpaceParts, check,
};
pub use transfer::{CellMap, CellMapKind};

#[cfg(test)]
mod tests;
