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
//!
//! A hook is of one of two kinds (D-148). At an `answer` hook one module is
//! asked and the kernel uses what it returns. At an `event` hook any number
//! of modules hear what happened, and what they return is not used.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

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

/// Hooks that only a test has.
static OF_TESTS: Mutex<Vec<(&str, &Hook)>> = Mutex::new(Vec::new());

/// Adds a hook for the tests of this process. Only [`descriptor`] knows it:
/// it is in no list and no problem file can name it.
#[doc(hidden)]
pub fn add_for_tests(name: &'static str, source: &str) {
    let d: Hook = crate::from_toml(source).unwrap_or_else(|e| panic!("hook {name}: {e}"));
    let mut g = OF_TESTS.lock().unwrap_or_else(|e| e.into_inner());
    if !g.iter().any(|(n, _)| *n == name) {
        g.push((name, Box::leak(Box::new(d))));
    }
}

/// The descriptor of a hook.
pub fn descriptor(name: &str) -> Option<&'static Hook> {
    all().get(name).or_else(|| {
        let g = OF_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        g.iter().find(|(n, _)| *n == name).map(|(_, h)| *h)
    })
}

/// Every descriptor, by name.
pub fn descriptors() -> impl Iterator<Item = (&'static str, &'static Hook)> {
    all().iter().map(|(k, v)| (*k, v))
}
