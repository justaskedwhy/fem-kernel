//! The hook descriptors (D-145), embedded at compile time from
//! `schemas/hook/<name>/1.toml` and checked against `schemas/hook/1.0.json`
//! on first use.
//!
//! A hook is a fixed point inside a stage where the kernel calls a module:
//! the kernel defines the name and the signature, and a module of any type
//! says in `[[provides.hook]]` that it answers.
//!
//! ```
//! let h = fem_schema::hook::descriptor("output.interpolate").unwrap();
//! assert_eq!(h.hook.as_str(), "output.interpolate/1.0");
//! ```

use std::collections::BTreeMap;
use std::sync::OnceLock;

use crate::generated::hook::Hook;

/// `(name, descriptor TOML)` for every hook.
pub const SOURCES: &[(&str, &str)] = &[(
    OUTPUT_INTERPOLATE,
    include_str!("../../../schemas/hook/output.interpolate/1.toml"),
)];

/// The solution between two steps.
pub const OUTPUT_INTERPOLATE: &str = "output.interpolate";

fn all() -> &'static BTreeMap<&'static str, Hook> {
    static ALL: OnceLock<BTreeMap<&'static str, Hook>> = OnceLock::new();
    ALL.get_or_init(|| {
        let read = |(n, src): &(&'static str, &str)| {
            let d: Hook = crate::from_toml(src).unwrap_or_else(|e| panic!("schemas/hook/{n}: {e}"));
            (*n, d)
        };
        SOURCES.iter().map(read).collect()
    })
}

/// The descriptor of a hook.
pub fn descriptor(name: &str) -> Option<&'static Hook> {
    all().get(name)
}

/// Every descriptor, by name.
pub fn descriptors() -> impl Iterator<Item = (&'static str, &'static Hook)> {
    all().iter().map(|(k, v)| (*k, v))
}
