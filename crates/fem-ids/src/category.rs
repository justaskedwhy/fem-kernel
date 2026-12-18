//! The eight error categories (D-096).

use std::fmt;

use serde::{Deserialize, Serialize};

/// What kind of failure an error is. The category drives control flow (retry,
/// stop, blame); the dotted [`crate::ErrorCode`] is for people and scripts.
///
/// Each category has a fixed JSON-RPC error number, which is what travels as
/// `error.code` on the wire.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    /// The request itself is wrong: bad parameter, unknown key, wrong type.
    InvalidParams,
    /// A valid request the receiver cannot do (capability missing, version too new).
    Unsupported,
    /// Input data breaks a contract (bad mesh, unit mismatch, index out of range).
    InvalidInput,
    /// A module's output broke its stage contract.
    InvalidOutput,
    /// No convergence, singular matrix, NaN.
    Numerical,
    /// Deadline passed, user cancelled, or the kernel cancelled.
    TimeoutCancelled,
    /// Process died, library signalled, panic.
    Crash,
    /// A kernel bug.
    Internal,
}

impl Category {
    /// Every category, in catalog order.
    pub const ALL: [Category; 8] = [
        Category::InvalidParams,
        Category::Unsupported,
        Category::InvalidInput,
        Category::InvalidOutput,
        Category::Numerical,
        Category::TimeoutCancelled,
        Category::Crash,
        Category::Internal,
    ];

    /// The JSON-RPC error number for this category.
    pub const fn jsonrpc_code(self) -> i32 {
        match self {
            Category::InvalidParams => -32001,
            Category::Unsupported => -32002,
            Category::InvalidInput => -32003,
            Category::InvalidOutput => -32004,
            Category::Numerical => -32005,
            Category::TimeoutCancelled => -32006,
            Category::Crash => -32007,
            Category::Internal => -32603,
        }
    }

    /// The category for a JSON-RPC error number, if it is one of the eight.
    pub fn from_jsonrpc_code(code: i32) -> Option<Category> {
        Category::ALL.into_iter().find(|c| c.jsonrpc_code() == code)
    }

    /// The name used in the catalog and on the wire, e.g. `"invalid_params"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Category::InvalidParams => "invalid_params",
            Category::Unsupported => "unsupported",
            Category::InvalidInput => "invalid_input",
            Category::InvalidOutput => "invalid_output",
            Category::Numerical => "numerical",
            Category::TimeoutCancelled => "timeout_cancelled",
            Category::Crash => "crash",
            Category::Internal => "internal",
        }
    }

    /// The category with this name, if any.
    pub fn from_name(name: &str) -> Option<Category> {
        Category::ALL.into_iter().find(|c| c.as_str() == name)
    }
}

impl fmt::Display for Category {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One entry of the error catalog (`schemas/error/catalog.toml`).
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct CatalogEntry {
    /// The dotted code.
    pub code: crate::ErrorCode,
    /// Its fixed category; `None` for wrappers that inherit it and for warnings.
    pub category: Option<Category>,
    /// One-line meaning.
    pub meaning: &'static str,
    /// The decision the code comes from, e.g. `"D-067"`.
    pub from: &'static str,
}
