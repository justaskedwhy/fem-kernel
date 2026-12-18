//! The three encodings. They share one header layout (spec, encoding B):
//!
//! ```json
//! {"pxf_version": "1.0", "type": "Mesh", "schema": "Mesh/1.0",
//!  "meta": {...}, "producer": "...",
//!  "arrays": {"points": {"dtype": "f64", "shape": [4, 3], "unit": "m",
//!                        "ref": "shm://fem-1f/0", "nbytes": 96}}}
//! ```

pub mod bin;
#[cfg(feature = "hdf5")]
pub mod hdf5;
pub mod shm;

use fem_units::Unit;
use serde_json::{Value, json};

use crate::object::{ArrayMeta, Header, Shape};
use crate::{DType, PxfError, PxfObject, Result};

/// One array entry parsed from a header.
pub(crate) struct RawEntry {
    pub path: String,
    pub meta: ArrayMeta,
    pub reference: String,
}

/// Writes a header with each array's reference given by `refs`.
pub(crate) fn write_header(obj: &PxfObject, mut refs: impl FnMut(&str) -> String) -> Value {
    let h = obj.header();
    let arrays: serde_json::Map<String, Value> = obj
        .arrays()
        .iter()
        .map(|(p, a)| {
            let mut m = a.meta().to_json();
            m.insert("ref".into(), json!(refs(p.as_str())));
            m.insert("nbytes".into(), json!(a.meta().nbytes()));
            (p.to_string(), Value::Object(m))
        })
        .collect();
    let mut out = json!({
        "pxf_version": h.pxf_version,
        "type": h.object_type,
        "schema": h.schema,
        "meta": h.meta,
        "arrays": arrays,
    });
    if let Some(p) = &h.producer {
        out["producer"] = json!(p);
    }
    out
}

fn field<'v>(v: &'v Value, key: &str) -> Result<&'v Value> {
    v.get(key)
        .ok_or_else(|| PxfError::schema("PXF", format!("header has no `{key}`")))
}

fn string(v: &Value, key: &str) -> Result<String> {
    field(v, key)?
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| PxfError::schema("PXF", format!("header `{key}` must be a string")))
}

/// Parses a header into its parts. Accepts `"schema": "1.0"` together with
/// `"type"` (the short form in run replies) as well as `"Mesh/1.0"`.
pub(crate) fn read_header(v: &Value) -> Result<(Header, Vec<RawEntry>)> {
    let object_type = string(v, "type")?;
    let mut schema = string(v, "schema")?;
    if !schema.contains('/') {
        schema = format!("{object_type}/{schema}");
    }
    let header = Header {
        pxf_version: v
            .get("pxf_version")
            .and_then(Value::as_str)
            .unwrap_or(crate::PXF_VERSION)
            .to_string(),
        object_type,
        schema,
        meta: v.get("meta").cloned().unwrap_or(json!({})),
        producer: v
            .get("producer")
            .and_then(Value::as_str)
            .map(str::to_string),
    };
    let mut entries = Vec::new();
    if let Some(arrays) = v.get("arrays") {
        let arrays = arrays
            .as_object()
            .ok_or_else(|| PxfError::schema("PXF", "header `arrays` must be an object"))?;
        for (path, a) in arrays {
            entries.push(read_entry(path, a)?);
        }
    }
    Ok((header, entries))
}

fn read_entry(path: &str, a: &Value) -> Result<RawEntry> {
    let bad = |m: String| PxfError::schema("PXF", format!("array `{path}`: {m}"));
    let dname = string(a, "dtype").map_err(|_| bad("no dtype".into()))?;
    let dtype = DType::parse(&dname).ok_or_else(|| bad(format!("unknown dtype `{dname}`")))?;
    let shape: Shape = field(a, "shape")
        .map_err(|_| bad("no shape".into()))?
        .as_array()
        .ok_or_else(|| bad("shape must be a list".into()))?
        .iter()
        .map(|d| d.as_u64().map(|d| d as usize))
        .collect::<Option<Shape>>()
        .ok_or_else(|| bad("shape entries must be counts".into()))?;
    let unit = match a.get("unit").or_else(|| a.get("units")) {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            Some(Unit::parse(s).map_err(|e| bad(format!("unit `{s}` does not parse: {e}")))?)
        }
        Some(_) => return Err(bad("unit must be a string".into())),
    };
    if a.get("device").is_some_and(|d| d.as_str() != Some("cpu")) {
        return Err(bad("device must be \"cpu\" in v1 (D-007)".into()));
    }
    let meta = ArrayMeta { dtype, shape, unit };
    let nbytes = a.get("nbytes").and_then(Value::as_u64);
    if let Some(n) = nbytes.filter(|&n| n as usize != meta.nbytes()) {
        return Err(bad(format!(
            "nbytes {n} does not match dtype and shape ({})",
            meta.nbytes()
        )));
    }
    let reference = string(a, "ref").map_err(|_| bad("no ref".into()))?;
    Ok(RawEntry {
        path: path.to_string(),
        meta,
        reference,
    })
}
