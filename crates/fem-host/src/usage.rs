//! What a module uses that is on its way out, or that this kernel is too old
//! for (D-070). It runs all the same: these are warnings, one per module and
//! thing.

use fem_ids::{ErrorCode, warnings};
use fem_schema::{ErrorObject, Problem};
use serde_json::Value;

use crate::registry::{MANIFEST_FILE, ModuleRecord};

fn warning(rec: &ModuleRecord, p: Problem) -> ErrorObject {
    let e = ErrorObject::new(p.code, format!("{}: {}", rec.label(), p.message));
    let e = e.with_module(rec.id.as_str());
    match p.help {
        Some(h) => e.with_hint(h),
        None => e,
    }
}

fn old(rec: &ModuleRecord, what: &str, instead: &str) -> ErrorObject {
    let m = format!("{}: {what} is deprecated; it still works", rec.label());
    let e = ErrorObject::new(warnings::SCHEMA_DEPRECATED, m);
    e.with_module(rec.id.as_str())
        .with_hint(format!("use {instead}"))
}

/// The manifest: its keys, the services it asks for and the hooks it answers.
pub fn manifest(rec: &ModuleRecord) -> Vec<ErrorObject> {
    // A module of the calling program has no file.
    let text = std::fs::read_to_string(rec.root.join(MANIFEST_FILE)).unwrap_or_default();
    let value = text.parse::<toml::Table>().ok();
    let value = value.and_then(|t| serde_json::to_value(t).ok());
    let keys = value.map(|v| fem_schema::usage::<fem_schema::Manifest>(&v));
    let keys = keys.unwrap_or_default().into_iter();
    let mut out: Vec<_> = keys.map(|p| warning(rec, p)).collect();
    for name in crate::services::requires_of(rec) {
        let spec = fem_schema::services::spec(&name);
        if let Some(new) = spec.and_then(|s| s.deprecated.as_ref()) {
            out.push(old(rec, &format!("the service {name}"), new));
        }
    }
    out
}

/// A call of an operation that has a better one by now.
pub fn operation(rec: &ModuleRecord, name: &str) -> Option<ErrorObject> {
    let iface = fem_schema::iface::descriptor(&rec.module_type())?;
    let new = fem_schema::iface::operation(iface, name)?
        .deprecated
        .as_ref()?;
    Some(old(rec, &format!("the operation {name}"), new))
}

/// A message of the module: `def` is the part of `root` it follows. `what`
/// names it for people.
pub fn message(
    rec: &ModuleRecord,
    (root, def): (&Value, &str),
    what: &str,
    value: &Value,
) -> Vec<ErrorObject> {
    let at = format!("/$defs/{def}");
    let list = fem_schema::deprecated_in(root, &at, value).into_iter();
    let mut out: Vec<_> = list
        .map(|mut p| {
            p.message = format!("{what}: {}", p.message);
            warning(rec, p)
        })
        .collect();
    let props = root.pointer(&at).and_then(|d| d.get("properties"));
    let known = |k: &String| props.is_none_or(|p| p.get(k).is_some());
    let new = value.as_object().into_iter().flat_map(|m| m.keys());
    for k in new.filter(|k| !known(k)) {
        let m = format!(
            "{}: {what} has a field `{k}` this kernel does not know; it is left out",
            rec.label()
        );
        let code: ErrorCode = warnings::SCHEMA_NEWER_MINOR;
        out.push(ErrorObject::new(code, m).with_module(rec.id.as_str()));
    }
    out
}
