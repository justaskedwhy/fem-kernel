//! BatchExecutor (D-100, D-101): many service requests in one frame.
//!
//! [`BatchExecutor::check`] runs before anything else and refuses the whole
//! batch (`invalid_params`) when the entry count is over the limit, ids
//! repeat, a `$ref` points forward or nowhere, a method is not in the
//! module's `[requires.services]`, or a referenced result's type cannot
//! feed its parameter. [`BatchExecutor::run`] then serves the entries in
//! order and stops at the first failure; the rest are `skipped`.

use std::collections::{BTreeMap, BTreeSet};

use fem_ids::codes;
use fem_schema::ErrorObject;
use serde_json::{Map, Value, json};

use crate::services::{ALWAYS_ALLOWED, ServiceSet};

/// Default `[runtime] batch_max_entries`.
pub const DEFAULT_MAX_ENTRIES: usize = 256;

/// One entry.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    /// Local id, unique in the batch.
    pub id: String,
    /// Service name.
    pub method: String,
    /// Params, possibly with `{"$ref": "<id>"}` values.
    pub params: Value,
    /// Keep the result after the batch (D-101).
    pub keep: bool,
}

/// What happened to one entry.
#[derive(Clone, Debug, PartialEq)]
pub enum EntryResult {
    /// Served.
    Ok(Value),
    /// Failed; the batch stopped here.
    Error(ErrorObject),
    /// Not run because an earlier entry failed.
    Skipped,
}

/// Runs batches.
#[derive(Copy, Clone, Debug)]
pub struct BatchExecutor {
    /// `[runtime] batch_max_entries`.
    pub max_entries: usize,
}

impl Default for BatchExecutor {
    fn default() -> Self {
        BatchExecutor {
            max_entries: DEFAULT_MAX_ENTRIES,
        }
    }
}

fn invalid(code: fem_ids::ErrorCode, msg: String) -> ErrorObject {
    ErrorObject::new(code, msg)
}

/// Every `$ref` target inside `v`, with the top-level param it sits under.
fn refs<'a>(v: &'a Value, top: Option<&'a str>, out: &mut Vec<(Option<&'a str>, &'a str)>) {
    match v {
        Value::Object(m) => {
            if m.len() == 1 {
                if let Some(Value::String(r)) = m.get("$ref") {
                    out.push((top, r));
                    return;
                }
            }
            for x in m.values() {
                refs(x, top, out);
            }
        }
        Value::Array(a) => {
            for x in a {
                refs(x, top, out);
            }
        }
        _ => {}
    }
}

fn alternatives(t: &str) -> BTreeSet<&str> {
    t.split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

impl BatchExecutor {
    /// Reads `{"requests": [...]}`.
    pub fn parse(&self, params: &Value) -> Result<Vec<Entry>, ErrorObject> {
        let typed: fem_schema::BatchParams = serde_json::from_value(params.clone())
            .map_err(|e| ErrorObject::new(codes::TRANSPORT_BAD_MESSAGE, format!("batch: {e}")))?;
        let v = serde_json::to_value(&typed).expect("json");
        Ok(v["requests"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|e| Entry {
                        id: e["id"].as_str().unwrap_or_default().to_string(),
                        method: e["method"].as_str().unwrap_or_default().to_string(),
                        params: e.get("params").cloned().unwrap_or_else(|| json!({})),
                        keep: e.get("keep").and_then(Value::as_bool).unwrap_or(false),
                    })
                    .collect()
            })
            .unwrap_or_default())
    }

    /// The checks of D-101. Nothing runs if this fails.
    pub fn check(&self, entries: &[Entry], allowed: &ServiceSet) -> Result<(), ErrorObject> {
        if entries.len() > self.max_entries {
            return Err(invalid(
                codes::BATCH_TOO_MANY,
                format!(
                    "batch has {} entries; [runtime] batch_max_entries is {}",
                    entries.len(),
                    self.max_entries
                ),
            )
            .with_detail("entries", entries.len())
            .with_detail("max", self.max_entries));
        }
        let mut seen: BTreeMap<&str, &str> = BTreeMap::new();
        for e in entries {
            if e.method == "batch" {
                return Err(invalid(
                    codes::BATCH_BAD_REF,
                    format!("entry {}: a batch cannot contain a batch (D-101)", e.id),
                ));
            }
            if !allowed.contains(&e.method) && !ALWAYS_ALLOWED.contains(&e.method.as_str()) {
                return Err(ErrorObject::new(
                    codes::HOST_SERVICE_MISSING,
                    format!(
                        "entry {}: {} is not in the module's [requires.services]",
                        e.id, e.method
                    ),
                )
                .with_detail("entry", e.id.clone()));
            }
            let spec = fem_schema::services::spec(&e.method);
            let mut rs = Vec::new();
            if let Value::Object(m) = &e.params {
                for (k, v) in m {
                    refs(v, Some(k.as_str()), &mut rs);
                }
            }
            for (param, target) in rs {
                let Some(src_method) = seen.get(target) else {
                    return Err(invalid(
                        codes::BATCH_BAD_REF,
                        format!(
                            "entry {}: $ref {target} is not an earlier entry of this batch",
                            e.id
                        ),
                    )
                    .with_detail("entry", e.id.clone())
                    .with_detail("ref", target.to_string()));
                };
                let src_returns =
                    fem_schema::services::spec(src_method).and_then(|s| s.returns.clone());
                let want = spec
                    .as_ref()
                    .and_then(|s| param.and_then(|p| s.param_types.get(p).cloned()));
                if let Some(src_spec) = fem_schema::services::spec(src_method) {
                    if src_spec.returns.is_none() {
                        return Err(invalid(
                            codes::BATCH_TYPE_MISMATCH,
                            format!("entry {}: {target} ({src_method}) returns nothing", e.id),
                        ));
                    }
                }
                if let (Some(want), Some(have)) = (want, src_returns) {
                    let w = alternatives(&want);
                    let h = alternatives(&have);
                    if w.is_disjoint(&h) {
                        return Err(invalid(
                            codes::BATCH_TYPE_MISMATCH,
                            format!(
                                "entry {}: param {} wants {want}, but {target} ({src_method}) returns {have}",
                                e.id,
                                param.unwrap_or("?")
                            ),
                        )
                        .with_detail("entry", e.id.clone())
                        .with_detail("ref", target.to_string()));
                    }
                }
            }
            if seen.insert(e.id.as_str(), e.method.as_str()).is_some() {
                return Err(invalid(
                    codes::BATCH_DUPLICATE_ID,
                    format!("batch id {} is used twice", e.id),
                )
                .with_detail("entry", e.id.clone()));
            }
        }
        Ok(())
    }

    /// Serves the entries in order through `serve`, replacing each `$ref`
    /// with the earlier result's object or handle id. Returns the results
    /// and the ids of unkept results that only fed later entries (the
    /// caller drops them, D-101).
    pub fn run(
        &self,
        entries: Vec<Entry>,
        serve: &mut dyn FnMut(&Entry) -> Result<Value, ErrorObject>,
    ) -> (Vec<(String, EntryResult)>, Vec<String>) {
        let mut ids: BTreeMap<String, String> = BTreeMap::new();
        let mut used: BTreeSet<String> = BTreeSet::new();
        let mut out = Vec::with_capacity(entries.len());
        let mut failed = false;
        let keep: BTreeMap<String, bool> = entries.iter().map(|e| (e.id.clone(), e.keep)).collect();
        for mut e in entries {
            if failed {
                out.push((e.id, EntryResult::Skipped));
                continue;
            }
            let mut missing = None;
            resolve(&mut e.params, &ids, &mut used, &mut missing);
            let r = match missing {
                Some(t) => Err(ErrorObject::new(
                    codes::BATCH_TYPE_MISMATCH,
                    format!("entry {}: {t} gave no object or handle to pass on", e.id),
                )),
                None => serve(&e),
            };
            match r {
                Ok(v) => {
                    if let Some(id) = v
                        .get("ref")
                        .or_else(|| v.get("handle"))
                        .and_then(Value::as_str)
                    {
                        ids.insert(e.id.clone(), id.to_string());
                    }
                    out.push((e.id, EntryResult::Ok(v)));
                }
                Err(err) => {
                    failed = true;
                    out.push((e.id, EntryResult::Error(err)));
                }
            }
        }
        let drop = ids
            .iter()
            .filter(|(local, id)| {
                !keep.get(*local).copied().unwrap_or(false)
                    && used.contains(*local)
                    && id.starts_with("obj:")
            })
            .map(|(_, id)| id.clone())
            .collect();
        (out, drop)
    }

    /// The reply frame (`BatchResult`).
    pub fn reply(results: &[(String, EntryResult)]) -> Value {
        let list: Vec<Value> = results
            .iter()
            .map(|(id, r)| {
                let mut m = Map::new();
                m.insert("id".into(), json!(id));
                match r {
                    EntryResult::Ok(v) => {
                        m.insert("status".into(), json!("ok"));
                        m.insert("result".into(), v.clone());
                    }
                    EntryResult::Error(e) => {
                        m.insert("status".into(), json!("error"));
                        m.insert("error".into(), serde_json::to_value(e).expect("json"));
                    }
                    EntryResult::Skipped => {
                        m.insert("status".into(), json!("skipped"));
                    }
                }
                Value::Object(m)
            })
            .collect();
        json!({ "results": list })
    }
}

fn resolve(
    v: &mut Value,
    ids: &BTreeMap<String, String>,
    used: &mut BTreeSet<String>,
    missing: &mut Option<String>,
) {
    match v {
        Value::Object(m) => {
            if m.len() == 1 {
                if let Some(Value::String(r)) = m.get("$ref") {
                    let r = r.clone();
                    used.insert(r.clone());
                    match ids.get(&r) {
                        Some(id) => *v = Value::String(id.clone()),
                        None => *missing = Some(r),
                    }
                    return;
                }
            }
            for x in m.values_mut() {
                resolve(x, ids, used, missing);
            }
        }
        Value::Array(a) => {
            for x in a {
                resolve(x, ids, used, missing);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(v: Value) -> Vec<Entry> {
        BatchExecutor::default().parse(&v).unwrap()
    }

    fn allowed(names: &[&str]) -> ServiceSet {
        names.iter().map(|s| s.to_string()).collect()
    }

    const BE: &str = include_str!("../../../schemas/examples/valid/batch/backward_euler.json");

    fn be_allowed() -> ServiceSet {
        allowed(&[
            "core.assemble.combination",
            "core.assemble.action",
            "core.assemble.force",
            "core.vector.combine",
            "core.linalg.solve",
        ])
    }

    #[test]
    fn the_backward_euler_batch_checks_and_runs_in_order() {
        let ex = BatchExecutor::default();
        let es = entries(serde_json::from_str(BE).unwrap());
        ex.check(&es, &be_allowed()).unwrap();
        let mut seen = Vec::new();
        let mut n = 100;
        let (res, drop) = ex.run(es, &mut |e| {
            seen.push((e.id.clone(), e.params.clone()));
            n += 1;
            Ok(json!({"ref": format!("obj:{n}")}))
        });
        assert_eq!(res.len(), 5);
        assert!(res.iter().all(|(_, r)| matches!(r, EntryResult::Ok(_))));
        // b = Mu + f: the refs became the earlier results.
        assert_eq!(seen[3].1["terms"][0][1], json!("obj:102"));
        assert_eq!(seen[3].1["terms"][1][1], json!("obj:103"));
        assert_eq!(seen[4].1["a"], json!("obj:101"));
        // A is kept; Mu, f and b only fed later entries; x is the answer.
        let mut drop = drop;
        drop.sort();
        assert_eq!(drop, ["obj:102", "obj:103", "obj:104"]);
    }

    #[test]
    fn the_first_failure_skips_the_rest() {
        let ex = BatchExecutor::default();
        let es = entries(serde_json::from_str(BE).unwrap());
        let (res, _) = ex.run(es, &mut |e| {
            if e.id == "f" {
                Err(ErrorObject::new(codes::ASSEMBLY_NONFINITE, "NaN in cell 3"))
            } else {
                Ok(json!({"ref": "obj:1"}))
            }
        });
        let st: Vec<_> = res
            .iter()
            .map(|(_, r)| match r {
                EntryResult::Ok(_) => "ok",
                EntryResult::Error(_) => "error",
                EntryResult::Skipped => "skipped",
            })
            .collect();
        assert_eq!(st, ["ok", "ok", "error", "skipped", "skipped"]);
        let reply = BatchExecutor::reply(&res);
        assert_eq!(reply["results"][2]["error"]["code"], "assembly.nonfinite");
        let typed: fem_schema::BatchResult = serde_json::from_value(reply).unwrap();
        assert_eq!(typed.results.len(), 5);
    }

    #[test]
    fn check_refuses_bad_batches() {
        let ex = BatchExecutor { max_entries: 4 };
        let es = entries(serde_json::from_str(BE).unwrap());
        assert_eq!(
            ex.check(&es, &be_allowed()).unwrap_err().code.as_str(),
            "batch.too_many"
        );
        let ex = BatchExecutor::default();
        let fwd = entries(json!({"requests": [
            {"id": "b", "method": "core.vector.norm", "params": {"x": {"$ref": "a"}}},
            {"id": "a", "method": "core.assemble.force", "params": {}}
        ]}));
        let all = allowed(&[
            "core.vector.norm",
            "core.assemble.force",
            "core.history.open",
            "core.vector.dot",
        ]);
        assert_eq!(
            ex.check(&fwd, &all).unwrap_err().code.as_str(),
            "batch.bad_ref"
        );
        let dup = entries(json!({"requests": [
            {"id": "a", "method": "core.assemble.force", "params": {}},
            {"id": "a", "method": "core.assemble.force", "params": {}}
        ]}));
        assert_eq!(
            ex.check(&dup, &all).unwrap_err().code.as_str(),
            "batch.duplicate_id"
        );
        let ty = entries(json!({"requests": [
            {"id": "h", "method": "core.history.open", "params": {"name": "u"}},
            {"id": "d", "method": "core.vector.dot", "params": {"x": {"$ref": "h"}, "y": {"$ref": "h"}}}
        ]}));
        assert_eq!(
            ex.check(&ty, &all).unwrap_err().code.as_str(),
            "batch.type_mismatch"
        );
        let undeclared = entries(json!({"requests": [
            {"id": "a", "method": "core.linalg.eigen", "params": {}}
        ]}));
        assert_eq!(
            ex.check(&undeclared, &all).unwrap_err().code.as_str(),
            "host.service_missing"
        );
    }
}
