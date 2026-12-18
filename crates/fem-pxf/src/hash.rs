//! Deterministic content hash (D-067).

use fem_ids::Hash256;

use crate::PxfObject;

/// BLAKE3 over: the canonical header JSON (sorted keys, no references), a
/// zero byte, then each array's bytes in path order.
pub(crate) fn content_hash(obj: &PxfObject) -> Hash256 {
    let mut h = blake3::Hasher::new();
    let header =
        serde_json::to_vec(&canonical(&obj.canonical_header())).expect("header serializes");
    h.update(&(header.len() as u64).to_le_bytes());
    h.update(&header);
    for a in obj.arrays().values() {
        let r = a.read().expect("finished objects are sealed and readable");
        h.update(r.bytes());
    }
    Hash256(*h.finalize().as_bytes())
}

/// The same JSON with every object's keys sorted, whatever map order
/// serde_json was built with.
pub(crate) fn canonical(v: &serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|k| (k.clone(), canonical(&m[k])))
                    .collect(),
            )
        }
        Value::Array(a) => Value::Array(a.iter().map(canonical).collect()),
        other => other.clone(),
    }
}
