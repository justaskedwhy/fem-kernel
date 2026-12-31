//! `fem-schema` (layer L0): typed, validated Rust structs for everything
//! that crosses a boundary as text.
//!
//! All of them come from one folder, `schemas/` (D-048), which the SDKs
//! generate from too. `cargo xtask gen` turns each JSON Schema into Rust
//! types in [`generated`]; CI checks they are current (D-070).
//!
//! | Document | Schema | Rust type | Reading |
//! |---|---|---|---|
//! | problem.toml | `schemas/problem/1.0.json` | [`ProblemFile`] | strict |
//! | fem-module.toml | `schemas/manifest/1.1.json` | [`Manifest`] | strict |
//! | modules.lock | `schemas/lock/1.0.json` | [`Lock`] | strict |
//! | error object | `schemas/error/1.0.json` | [`ErrorObject`] | lenient |
//! | message frame | `schemas/msg/envelope/1.0.json` | [`Message`] | lenient |
//! | hook descriptor | `schemas/hook/1.0.json` | [`Hook`] | strict |
//! | interface descriptor | `schemas/iface/1.0.json` | [`Interface`] | strict |
//! | run.json | `schemas/run/1.0.json` | [`RunRecord`] | strict |
//! | attestation | `schemas/attestation/1.0.json` | [`Attestation`] | strict |
//! | conformance report | `schemas/conformance/report/1.0.json` | [`ConformanceReport`] | strict |
//!
//! Two more pieces are read at run time rather than generated: the 14
//! interface descriptors `schemas/iface/<type>/1.toml` ([`iface`]) and the
//! core service schemas `schemas/msg/services/core/1.0.json` ([`services`]).
//!
//! TOML is read in three steps: text → generic JSON value → validated
//! against the schema → the typed struct. JSON skips the first step.
//!
//! ```
//! use fem_schema::{ProblemFile, from_toml};
//!
//! let p: ProblemFile = from_toml(r#"
//!     schema = "fem.problem/1.0"
//!     [time]
//!     end = "600 s"
//! "#).unwrap();
//! assert!(p.time.is_some());
//!
//! // A typo is an error with a suggestion (D-070).
//! let err = from_toml::<ProblemFile>("schema = \"fem.problem/1.0\"\n[time]\nned = \"1 s\"\n").unwrap_err();
//! assert_eq!(err.code().as_str(), "schema.unknown_key");
//! ```
//!
//! Unit strings are plain strings here; fem-units is in the same layer, so
//! fem-host and fem-plan parse them right after loading. This crate does no
//! I/O: callers pass text in.

#![forbid(unsafe_code)]

pub mod diag;
mod error_object;
pub mod generated;
pub mod hook;
pub mod iface;
mod load;
pub mod paint;
pub mod services;
mod validate;
mod version;
pub mod words;

pub use diag::{Diagnostic, Diagnostics, Severity, Span, check_toml};
pub use load::{claimed_version, from_json, from_toml, from_value, to_json};
pub use validate::{Problem, check_value, closest, deprecated_in, is_cut, suggest, usage};
pub use version::{Schema, SchemaId, Strictness, negotiate};

/// Shared ids, defined in fem-ids (D-069) and re-exported here.
pub use fem_ids::{
    CallId, Category, ErrorCode, Hash256, LeaseId, ModuleId, ObjectId, StageId, TaskId,
};

pub use generated::attestation::Attestation;
pub use generated::conformance::ConformanceReport;
pub use generated::envelope::Message;
pub use generated::envelope::{
    BatchEntry, BatchEntryResult, BatchEntryResultStatus, BatchParams, BatchResult,
};
pub use generated::error::{ErrorObject, SourceSpan};
pub use generated::hook::Hook;
pub use generated::iface::Interface;
pub use generated::lock::Lock;
pub use generated::manifest::Manifest;
pub use generated::problem::ProblemFile;
pub use generated::run::RunRecord;

use fem_ids::codes;

/// Errors from reading a document.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SchemaError {
    /// Not valid JSON or TOML.
    #[error("syntax error at line {line}, column {col}: {message}")]
    Syntax {
        /// 1-based line (0 if unknown).
        line: usize,
        /// 1-based column (0 if unknown).
        col: usize,
        /// What the parser said.
        message: String,
    },
    /// The document does not match its schema. Every problem at once, each
    /// with a path such as `ports.inputs[2].unit` and its own code
    /// (`schema.unknown_key` or `schema.invalid`).
    #[error("{} does not match its schema: {}", schema, summary(problems))]
    Invalid {
        /// The schema it was checked against.
        schema: SchemaId,
        /// Every problem found.
        problems: Vec<Problem>,
    },
    /// The document uses a schema major version this kernel cannot read.
    #[error("{schema}: version {found} is not supported (supported: {supported})")]
    UnsupportedVersion {
        /// The schema.
        schema: SchemaId,
        /// The version the document claims.
        found: String,
        /// The versions this kernel reads.
        supported: String,
    },
}

fn summary(problems: &[Problem]) -> String {
    match problems {
        [] => "no details".into(),
        [p] => describe(p),
        [p, rest @ ..] => format!("{} (and {} more)", describe(p), rest.len()),
    }
}

fn describe(p: &Problem) -> String {
    let at = if p.path.is_empty() {
        String::new()
    } else {
        format!("{}: ", p.path)
    };
    match &p.suggestion {
        Some(s) => format!("{at}{} ({s})", p.message),
        None => format!("{at}{}", p.message),
    }
}

impl SchemaError {
    /// The catalog code. For [`SchemaError::Invalid`] it is
    /// `schema.unknown_key` when every problem is an unknown key, else
    /// `schema.invalid`; each [`Problem`] also carries its own code.
    pub fn code(&self) -> ErrorCode {
        match self {
            SchemaError::Syntax { .. } => codes::SCHEMA_SYNTAX,
            SchemaError::Invalid { problems, .. } => {
                if !problems.is_empty()
                    && problems.iter().all(|p| p.code == codes::SCHEMA_UNKNOWN_KEY)
                {
                    codes::SCHEMA_UNKNOWN_KEY
                } else {
                    codes::SCHEMA_INVALID
                }
            }
            SchemaError::UnsupportedVersion { .. } => codes::SCHEMA_UNSUPPORTED_VERSION,
        }
    }

    /// The category, from the catalog.
    pub fn category(&self) -> Category {
        self.code()
            .category()
            .expect("every schema code has a category")
    }
}

macro_rules! impl_schema {
    ($ty:ty, $name:literal, $major:literal, $minor:literal, $file:literal, $strict:ident, $key:expr) => {
        impl Schema for $ty {
            const ID: SchemaId = SchemaId {
                name: $name,
                major: $major,
                minor: $minor,
            };
            const SOURCE: &'static str = include_str!(concat!("../../../schemas/", $file));
            const STRICTNESS: Strictness = Strictness::$strict;
            const VERSION_KEY: Option<&'static str> = $key;
            fn validator() -> &'static jsonschema::Validator {
                static C: version::Compiled = version::Compiled::new();
                C.validator(Self::SOURCE)
            }
            fn schema_value() -> &'static serde_json::Value {
                static C: version::Compiled = version::Compiled::new();
                C.value(Self::SOURCE)
            }
        }
    };
}

impl_schema!(
    ProblemFile,
    "problem",
    1,
    0,
    "problem/1.0.json",
    Strict,
    Some("schema")
);
impl_schema!(
    Manifest,
    "manifest",
    1,
    1,
    "manifest/1.1.json",
    Strict,
    Some("manifest_version")
);
impl_schema!(
    Lock,
    "lock",
    1,
    0,
    "lock/1.0.json",
    Strict,
    Some("lock_version")
);
impl_schema!(ErrorObject, "error", 1, 0, "error/1.0.json", Lenient, None);
impl_schema!(Interface, "iface", 1, 0, "iface/1.0.json", Strict, None);
impl_schema!(Hook, "hook", 1, 0, "hook/1.0.json", Strict, None);
impl_schema!(
    RunRecord,
    "run",
    1,
    0,
    "run/1.0.json",
    Strict,
    Some("run_version")
);
impl_schema!(
    Attestation,
    "attestation",
    1,
    0,
    "attestation/1.0.json",
    Strict,
    Some("attestation_version")
);
impl_schema!(
    ConformanceReport,
    "conformance.report",
    1,
    0,
    "conformance/report/1.0.json",
    Strict,
    Some("report_version")
);
impl_schema!(
    Message,
    "msg.envelope",
    1,
    0,
    "msg/envelope/1.0.json",
    Lenient,
    None
);

/// Every schema this kernel reads, for the module handshake (D-070).
pub const SUPPORTED: &[SchemaId] = &[
    <ProblemFile as Schema>::ID,
    <Interface as Schema>::ID,
    <Hook as Schema>::ID,
    <RunRecord as Schema>::ID,
    <ConformanceReport as Schema>::ID,
    <Attestation as Schema>::ID,
    <Manifest as Schema>::ID,
    <Lock as Schema>::ID,
    <ErrorObject as Schema>::ID,
    <Message as Schema>::ID,
];

#[cfg(test)]
mod tests;
