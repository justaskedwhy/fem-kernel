//! Types generated from the JSON Schemas in `schemas/` by `cargo xtask gen`
//! (typify). Never edit these files by hand: change the schema, run
//! `cargo xtask gen`, and commit both. CI fails if they drift (D-070).

#![allow(
    missing_debug_implementations,
    missing_docs,
    clippy::all,
    clippy::pedantic
)]

pub mod attestation;
pub mod conformance;
pub mod envelope;
pub mod error;
pub mod hook;
pub mod iface;
pub mod lock;
pub mod manifest;
pub mod problem;
pub mod run;
