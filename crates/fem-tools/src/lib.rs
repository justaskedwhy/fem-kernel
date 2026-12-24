//! fem-tools: the commands of `fem` that run no problem (LLD 14, D-129):
//! modules, schemas, what a problem file may hold, explanations of codes,
//! reports, records of `fem conform`, `fem new`, `fem doctor`. fem-cli only
//! parses the command line and prints.

// Errors are fem-schema ErrorObjects (the wire type, D-096) throughout.
#![allow(clippy::result_large_err)]

mod build;
mod conformance;
mod diagnose;
mod doctor;
mod explain;
mod git;
pub mod problem;
mod replay;
pub mod scaffold;
mod show;
mod tools;

pub use conformance::*;
pub use diagnose::*;
pub use doctor::*;
pub use explain::*;
pub use replay::*;
pub use show::*;
pub use tools::*;
