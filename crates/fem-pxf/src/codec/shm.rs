//! The shared-memory encoding: header JSON with `shm://<segment>/<offset>`
//! references, sent in a control frame; the bytes stay in segments.

use std::collections::{BTreeMap, HashMap};

use fem_shm::Segment;
use serde_json::Value;

use crate::object::{ArrayPath, PxfArray};
use crate::{PxfError, PxfObject, Result};

/// Finds a segment by the name used in `shm://` references. fem-transport
/// keeps one table per module process.
pub trait SegmentResolver {
    /// The segment with this name, if known.
    fn resolve(&self, name: &str) -> Option<Segment>;
}

impl SegmentResolver for HashMap<String, Segment> {
    fn resolve(&self, name: &str) -> Option<Segment> {
        self.get(name).cloned()
    }
}

impl SegmentResolver for BTreeMap<String, Segment> {
    fn resolve(&self, name: &str) -> Option<Segment> {
        self.get(name).cloned()
    }
}

/// The name of a segment in references: `fem-<id in hex>`.
pub fn segment_name(seg: &Segment) -> String {
    format!("fem-{:x}", seg.id().0)
}

/// The distinct segments an object's arrays live in, in path order. These
/// are what fem-transport shares with a module before sending the header.
pub fn segments(obj: &PxfObject) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::new();
    for a in obj.arrays().values() {
        if !out.iter().any(|s| s.id() == a.segment().id()) {
            out.push(a.segment().clone());
        }
    }
    out
}

/// The header with `shm://` references (encoding B).
pub fn encode_header(obj: &PxfObject) -> Result<Value> {
    Ok(super::write_header(obj, |p| {
        let a = obj.get(p).expect("path from the object");
        format!("shm://{}/{}", segment_name(a.segment()), a.offset())
    }))
}

/// Reads a header whose arrays point into segments the resolver knows,
/// seals those segments and checks the object.
pub fn decode(header: &Value, resolver: &dyn SegmentResolver) -> Result<PxfObject> {
    let (h, entries) = super::read_header(header)?;
    let mut arrays = BTreeMap::new();
    for e in entries {
        let (name, offset) = parse_ref(&e.reference)?;
        let seg = resolver.resolve(name).ok_or_else(|| PxfError::BadRef {
            reference: e.reference.clone(),
            message: format!("unknown segment `{name}`"),
        })?;
        let arr = PxfArray::new(e.meta, seg, offset).map_err(|err| match err {
            PxfError::BadRef { message, .. } => PxfError::BadRef {
                reference: e.reference.clone(),
                message,
            },
            other => other,
        })?;
        arrays.insert(ArrayPath::new(&e.path)?, arr);
    }
    PxfObject::assemble(h, arrays)
}

/// Splits `shm://<name>/<offset>`.
pub fn parse_ref(r: &str) -> Result<(&str, usize)> {
    let bad = |m: &str| PxfError::BadRef {
        reference: r.to_string(),
        message: m.to_string(),
    };
    let rest = r
        .strip_prefix("shm://")
        .ok_or_else(|| bad("expected shm://<segment>/<offset>"))?;
    let (name, off) = rest
        .rsplit_once('/')
        .ok_or_else(|| bad("expected shm://<segment>/<offset>"))?;
    if name.is_empty() {
        return Err(bad("empty segment name"));
    }
    let off = off.parse().map_err(|_| bad("offset is not a number"))?;
    Ok((name, off))
}
