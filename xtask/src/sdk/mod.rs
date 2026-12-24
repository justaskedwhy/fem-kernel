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

pub use ir::{Port, Schemas};

/// Every generated SDK file: path and full contents.
pub fn generate(root: &Path, s: &Schemas) -> Result<BTreeMap<PathBuf, String>, String> {
    let mut out = BTreeMap::new();
    let mut add = |dir: &str, files: Vec<(String, String)>| {
        for (name, text) in files {
            out.insert(root.join(dir).join(name), text);
        }
    };
    add("sdk/python/fem_sdk", py::files(s)?);
    add("sdk/cpp", cpp::files(s)?);
    // The systems and meshes of the fixture pack, for `fem_sdk.testing` and
    // its C++ equivalent.
    for name in ["systems", "meshes"] {
        let from = root.join(format!("crates/fem-fixtures/data/{name}.json"));
        let text =
            std::fs::read_to_string(&from).map_err(|e| format!("{}: {e}", from.display()))?;
        let source = cpp::fixtures(name, &text);
        let python = vec![(format!("testing/_{name}.json"), text)];
        add("sdk/python/fem_sdk", python);
        let file = format!("src/gen/fixture_{name}.cpp");
        add("sdk/cpp", vec![(file, source)]);
    }
    Ok(out)
}
