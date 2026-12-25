//! Versions and capabilities (spec "Versioning and capability negotiation"):
//! what a manifest asks for is checked before anything runs, and the answer
//! to `initialize` when an instance starts.

use fem_ids::codes;
use fem_schema::{ErrorObject, SchemaId, iface, negotiate};
use fem_units::UnitTable;
use semver::{Version, VersionReq};
use serde_json::{Map, Value, json};

use crate::host::KERNEL_API;
use crate::registry::ModuleRecord;

/// The object schemas (PXF) this kernel reads and writes.
pub const PXF: &str = "1.0";

fn version(v: &str) -> SchemaId {
    let mut n = v.split('.').map(|n| n.parse().unwrap_or(0));
    SchemaId {
        name: "",
        major: n.next().unwrap_or(0),
        minor: n.next().unwrap_or(0),
    }
}

fn unsupported(rec: &ModuleRecord, m: String) -> ErrorObject {
    ErrorObject::new(
        codes::SCHEMA_UNSUPPORTED_VERSION,
        format!("{}: {m}", rec.label()),
    )
    .with_module(rec.id.as_str())
}

/// The versions a manifest asks for: `[interface]` kernel_api, pxf and
/// implements, and the `schema` of its ports. A module this kernel cannot
/// serve is refused, in dev mode too.
pub fn check_versions(rec: &ModuleRecord) -> Result<(), ErrorObject> {
    let accepts = |what: &str, range: &str, have: &str| {
        let bad = |e: semver::Error| {
            ErrorObject::new(
                codes::HOST_MANIFEST,
                format!("{}: {what} = {range:?}: {e}", rec.label()),
            )
            .with_module(rec.id.as_str())
        };
        let req = VersionReq::parse(range).map_err(bad)?;
        let v = version(have);
        if req.matches(&Version::new(v.major.into(), v.minor.into(), 0)) {
            return Ok(());
        }
        Err(
            unsupported(rec, format!("{what} is {range}, this kernel has {have}"))
                .with_hint("use a version of the module made for this kernel, or another kernel"),
        )
    };
    let i = &rec.manifest.interface;
    if let Some(r) = &i.kernel_api {
        accepts("[interface] kernel_api", r, KERNEL_API)?;
    }
    if let Some(r) = &i.pxf {
        accepts("[interface] pxf", r, PXF)?;
    }
    let ty = rec.module_type();
    if let Some(ours) = interface_version(&ty).map(version) {
        let own = i.implements.iter().filter_map(|i| i.split_once('/'));
        let own: Vec<&str> = own.filter(|(t, _)| *t == ty).map(|(_, v)| v).collect();
        if !own.iter().any(|v| version(v).major == ours.major) {
            let m = format!(
                "it implements {ty}/{}, this kernel has {ty}/{}",
                own.join(" and /"),
                ours.major
            );
            return Err(unsupported(rec, m));
        }
    }
    for (side, ports) in rec
        .manifest
        .ports
        .iter()
        .flat_map(|p| [("inputs", &p.inputs), ("outputs", &p.outputs)])
    {
        for (name, p) in ports.iter() {
            let Some(range) = &p.schema else { continue };
            // The highest version this kernel has of the type.
            let ty = p.type_.trim_end_matches(['?', '[', ']']);
            if fem_pxf::spec_for(&format!("{ty}/{PXF}")).is_some() {
                accepts(&format!("[ports.{side}.{name}] schema of {ty}"), range, PXF)?;
            }
        }
    }
    Ok(())
}

/// The version of an interface this kernel has. Modules of the type
/// `provider` have no operations of their own, so no descriptor (D-145).
fn interface_version(ty: &str) -> Option<&'static str> {
    match ty {
        "provider" => Some("1.0"),
        _ => iface::descriptor(ty)?.interface.split('/').nth(1),
    }
}

/// What the kernel offers in `initialize`.
pub(crate) fn offer(rec: &ModuleRecord, run: &str, threads: u32) -> Value {
    let list = rec.manifest.interface.implements.iter();
    let types: Map<String, Value> = list
        .filter_map(|i| {
            let ty = i.split('/').next()?;
            let own = interface_version(ty)?;
            Some((ty.to_string(), json!([own])))
        })
        .collect();
    json!({
        "kernel_api": KERNEL_API,
        "pxf": [PXF],
        "interfaces": types,
        "transports": ["shm", "file"],
        "host": {"os": std::env::consts::OS, "threads": threads, "run_id": run},
    })
}

/// Checks the answer to `initialize`: the versions the module picked must be
/// ones the kernel offered. Returns the capabilities the module gives up; it
/// cannot add any that its manifest does not have.
pub(crate) fn accept(rec: &ModuleRecord, r: &Value) -> Result<Map<String, Value>, ErrorObject> {
    let text = |k: &str| r.get(k).and_then(Value::as_str);
    let same = |what: &str, ours: &str, theirs: &str| {
        let (a, b) = (version(ours), version(theirs));
        // The lower minor is the one both know; it must be the module's.
        match negotiate(&[a], &[b]) {
            Some(v) if v.minor == b.minor => Ok(()),
            _ => Err(unsupported(
                rec,
                format!("it answered with {what} {theirs}, the kernel offered {ours}"),
            )),
        }
    };
    if let Some(v) = text("kernel_api") {
        same("kernel_api", KERNEL_API, v)?;
    }
    if let Some(v) = text("pxf") {
        same("pxf", PXF, v)?;
    }
    if let Some((ty, v)) = text("interface").and_then(|i| i.split_once(['/', '@'])) {
        match interface_version(ty) {
            Some(own) if ty == rec.module_type() => same(&format!("interface {ty}"), own, v)?,
            _ => {
                let m = format!(
                    "it answered as a {ty} module, its manifest says {}",
                    rec.module_type()
                );
                return Err(unsupported(rec, m));
            }
        }
    }
    let mut out = Map::new();
    for (k, v) in r
        .get("capabilities")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
    {
        if !narrower(k, v, rec.capability(k)) {
            let have = rec.capability(k).map_or("nothing".into(), Value::to_string);
            let m = format!(
                "{}: capability {k} is {v} in the answer to initialize, and {have} in the manifest; a module can only take capabilities back",
                rec.label()
            );
            return Err(ErrorObject::new(codes::HOST_MANIFEST, m).with_module(rec.id.as_str()));
        }
        out.insert(k.clone(), v.clone());
    }
    Ok(out)
}

/// `new` promises no more than `old`.
fn narrower(key: &str, new: &Value, old: Option<&Value>) -> bool {
    let Some(old) = old else { return false };
    match (new, old) {
        (Value::Array(n), Value::Array(o)) => n.iter().all(|x| o.contains(x)),
        (Value::Bool(n), Value::Bool(o)) => *o || !*n,
        (Value::Number(n), Value::Number(o)) => {
            let (n, o) = (n.as_f64(), o.as_f64());
            // 0 cells means no limit.
            n == o || o == Some(0.0) && key == "max_cells" || n > Some(0.0) && n <= o
        }
        _ => new == old,
    }
}

/// The units a manifest may use: the built-in ones and its own
/// `[units] aliases` (D-067).
pub fn unit_table(m: &fem_schema::Manifest) -> Result<UnitTable, fem_units::UnitsError> {
    let own = m.units.iter().flat_map(|u| &u.aliases);
    let mut own: Vec<(String, String)> = own.map(|(k, v)| (k.clone(), v.clone())).collect();
    own.sort();
    UnitTable::builtin().with_aliases(&own)
}

/// A length of time on the clock, such as `"90 s"` or `"2 h"`.
pub fn seconds(text: &str, table: &UnitTable) -> Result<std::time::Duration, String> {
    let bad = || format!("\"{text}\" is not a length of time, such as \"90 s\" or \"2 h\"");
    let (v, u) = text.trim().split_once(' ').ok_or_else(bad)?;
    let v: f64 = v.parse().map_err(|_| bad())?;
    let u = table
        .parse(u.trim())
        .map_err(|e| format!("{}: {e}", bad()))?;
    fem_units::nondimensionalize_time(fem_units::Unit::ONE, u).map_err(|_| bad())?;
    let v = u.scale.apply(v);
    match v > 0.0 {
        true => std::time::Duration::try_from_secs_f64(v).map_err(|_| bad()),
        false => Err(bad()),
    }
}

/// Cells in a mesh object.
pub fn cells(o: &fem_pxf::PxfObject) -> u64 {
    let count = |b: usize| -> Option<u64> {
        let rows = |k: &str| {
            let a = o.get(&format!("blocks/{b}/{k}"))?;
            Some(a.meta().shape.first().copied().unwrap_or(0) as u64)
        };
        let ends = || rows("cell_faces").or_else(|| rows("offsets"));
        rows("connectivity").or_else(|| Some(ends()?.saturating_sub(1)))
    };
    (0..).map_while(count).sum()
}
