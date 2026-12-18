//! `fem-pxf` (layer L1): buffers, PXF objects and their encodings.
//!
//! A PXF object is a JSON header (type, schema version, metadata) plus
//! named n-dimensional arrays. This crate is the one place that knows how
//! such an object is laid out in bytes. It builds objects, checks them
//! against their schema in `schemas/pxf/`, and moves them between three
//! encodings that carry exactly the same content (D-057, D-075):
//!
//! | Encoding | Used for | Arrays live in |
//! |---|---|---|
//! | [`shm`] | T1 and T2 calls, everything in RAM | fem-shm segments, `shm://<segment>/<offset>` |
//! | [`hdf5`] | T0 file exchange, output, saved runs | HDF5 datasets |
//! | [`bin`] | kernel-internal files: spill, cache, checkpoints | one flat file, mapped back into memory |
//!
//! The content hash ([`PxfObject::content_hash`]) is the same in all three.
//!
//! What it does not do: give meaning to a mesh (fem-mesh), convert node
//! orderings (fem-mesh, D-017), or decide where an object is stored
//! (fem-store). It is synchronous and starts no threads. Memory always comes
//! from the fem-shm [`fem_shm::Allocator`] passed in, so the budget sees
//! every byte.
//!
//! Rust note for readers new to the language: a *trait* is an interface,
//! like an abstract base class. [`PxfType`] is the interface every object
//! type implements; [`types`] holds one small marker type per object type.

#![forbid(unsafe_code)]

mod builder;
mod check;
pub mod codec;
mod dtype;
mod error;
mod hash;
mod object;
pub mod spec;
pub mod types;

pub use builder::{LARGE_ARRAY, PxfBuilder, Slot};
pub use check::I32_LIMIT;
#[cfg(feature = "hdf5")]
pub use codec::hdf5;
pub use codec::{bin, shm};
pub use dtype::{DType, Element};
pub use error::{PxfError, Result};
pub use hash::canonical as canonical_json;
pub use object::{
    ArrayMeta, ArrayPath, ArrayRead, Header, PXF_VERSION, PxfArray, PxfObject, Shape,
};
pub use spec::{ArraySpec, ObjectSpec, PxfType, ShapeDim, UnitRule, known_schemas, spec_for};

#[cfg(test)]
mod tests;
