//! fem-tools: the commands of `fem` that run no problem (LLD 14, D-129):
//! modules, schema export, reports, `fem new`. fem-cli only parses the
//! command line and prints.

// Errors are fem-schema ErrorObjects (the wire type, D-096) throughout.
#![allow(clippy::result_large_err)]

mod git;
pub mod scaffold;
mod tools;

pub use tools::*;
