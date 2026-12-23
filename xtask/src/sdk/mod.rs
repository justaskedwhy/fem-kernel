//! The generated parts of the SDKs (D-070, L-09): message types, service
//! methods, error codes and one decorator set (Python) or base class (C++)
//! per module interface, all from `schemas/`.
//!
//! The generator is our own instead of quicktype and
//! datamodel-code-generator: one small description of the schemas
//! ([`ir`]) feeds both languages, and `cargo xtask check` needs neither
//! Node nor Python.

mod cpp;
mod ir;
mod py;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub use ir::Schemas;

/// Every generated SDK file: path and full contents.
pub fn generate(root: &Path) -> Result<BTreeMap<PathBuf, String>, String> {
    let s = Schemas::load(root)?;
    let mut out = BTreeMap::new();
    let mut add = |dir: &str, files: Vec<(String, String)>| {
        for (name, text) in files {
            out.insert(root.join(dir).join(name), text);
        }
    };
    add("sdk/python/fem_sdk", py::files(&s)?);
    add("sdk/cpp/include/fem", cpp::files(&s)?);
    Ok(out)
}
