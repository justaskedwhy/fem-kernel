//! fem-tools: the commands of `fem` that run no problem (LLD 14, D-129):
//! modules, schemas, what a problem file may hold, explanations of codes,
//! reports, records of `fem conform`, `fem new`, `fem doctor`. fem-cli only
//! parses the command line and prints.

// Errors are fem-schema ErrorObjects (the wire type, D-096) throughout.
#![allow(clippy::result_large_err)]

mod attest;
mod build;
mod cache;
mod conformance;
mod diagnose;
mod doctor;
mod explain;
mod git;
mod info;
pub mod problem;
mod replay;
pub mod scaffold;
mod services;
mod show;
mod tools;
mod update;
mod view;

pub use attest::*;
pub use cache::*;
pub use conformance::*;
pub use diagnose::*;
pub use doctor::*;
pub use explain::*;
pub use info::*;
pub use replay::*;
pub use services::*;
pub use show::*;
pub use tools::*;
pub use update::*;
pub use view::*;
