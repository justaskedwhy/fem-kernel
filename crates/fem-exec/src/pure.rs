//! Results of pure services, kept from run to run (D-137). A service is
//! kept when its manifest entry says `pure = true` and the problem file
//! lists it in `cache` of its `[[service_provider]]`.
//!
//! The result lies in `.fem/cache` under a key made of the module (id,
//! version, content hash), its params, the service and its arguments, with
//! objects by their content. Objects of a result are entries of their own.
//! Whatever is missing or damaged is a miss.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use fem_host::services::{ServiceCtx, ServiceProvider};
use fem_ids::ServiceName;
use fem_plan::resolve::CachedService;
use fem_pxf::PxfObject;
use fem_schema::ErrorObject;
use fem_store::CacheKey;
use serde_json::{Value, json};

use crate::engine::{Engine, store_err};

/// How often the cache had the answer, for the report.
#[derive(Debug, Default)]
pub(crate) struct Count {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
}

struct Kept {
    inner: Arc<dyn ServiceProvider>,
    of: CachedService,
    eng: Arc<Engine>,
    count: Arc<Count>,
}

/// `inner` with its results kept.
pub(crate) fn keep(
    inner: Arc<dyn ServiceProvider>,
    of: CachedService,
    eng: Arc<Engine>,
    count: Arc<Count>,
) -> Arc<dyn ServiceProvider> {
    Arc::new(Kept {
        inner,
        of,
        eng,
        count,
    })
}

/// `v` with every text that `f` has something for replaced.
fn swap(v: &Value, f: &mut dyn FnMut(&str) -> Option<String>) -> Value {
    match v {
        Value::String(s) => json!(f(s).unwrap_or_else(|| s.clone())),
        Value::Array(l) => l.iter().map(|x| swap(x, f)).collect(),
        Value::Object(m) => {
            let all = m.iter().map(|(k, x)| (k.clone(), swap(x, f)));
            Value::Object(all.collect())
        }
        _ => v.clone(),
    }
}

/// The name of the object number `k` of a kept result.
fn part(k: usize) -> String {
    format!("part:{k}")
}

impl Kept {
    fn key(&self, inputs: Value) -> CacheKey {
        let r = &self.of.record;
        let all = json!({
            "content": r.hash.to_hex(), "service": self.of.name, "params": self.of.params,
            "inputs": inputs,
        });
        CacheKey::new(&r.id, &r.version.to_string(), &all)
    }

    fn find(&self, cx: &ServiceCtx<'_>, args: &Value) -> Option<Value> {
        let mut st = self.eng.store();
        let path = st.cache_file(&self.key(args.clone()), "json");
        let text = std::fs::read_to_string(path).ok()?;
        let kept: Value = serde_json::from_str(&text).ok()?;
        let mut ids = Vec::new();
        for k in 0..kept["parts"].as_u64()? as usize {
            let key = self.key(json!([args, k]));
            let o: PxfObject = st.cache_get(&key).ok()??;
            ids.push(cx.put(Arc::new(o)));
        }
        Some(swap(&kept["result"], &mut |s| {
            let k: usize = s.strip_prefix("part:")?.parse().ok()?;
            ids.get(k).cloned()
        }))
    }

    fn put(&self, cx: &ServiceCtx<'_>, args: &Value, v: &Value) -> Result<(), ErrorObject> {
        let mut parts: Vec<String> = Vec::new();
        let result = swap(v, &mut |s| {
            cx.object(&json!(s)).ok()?;
            let known = parts.iter().position(|p| p == s);
            let k = known.unwrap_or_else(|| {
                parts.push(s.to_string());
                parts.len() - 1
            });
            Some(part(k))
        });
        let mut st = self.eng.store();
        for (k, id) in parts.iter().enumerate() {
            let o = cx.object(&json!(id))?;
            let key = self.key(json!([args, k]));
            st.cache_put(&key, &o).map_err(store_err)?;
        }
        // Last, and at once: a result is there when all of it is.
        let path = st.cache_file(&self.key(args.clone()), "json");
        let text = json!({"parts": parts.len(), "result": result}).to_string();
        let near = path.with_extension(format!("{}.tmp", std::process::id()));
        let io = |e: std::io::Error| {
            let m = format!("{}: {e}", path.display());
            ErrorObject::new(fem_ids::codes::STORE_SPILL_IO, m)
        };
        let dir = path.parent().unwrap_or(&path);
        std::fs::create_dir_all(dir).map_err(io)?;
        std::fs::write(&near, text).map_err(io)?;
        std::fs::rename(&near, &path).map_err(io)
    }
}

impl ServiceProvider for Kept {
    fn name(&self) -> &ServiceName {
        self.inner.name()
    }

    fn version(&self) -> Option<&str> {
        self.inner.version()
    }

    fn provided_by(&self) -> Option<String> {
        self.inner.provided_by()
    }

    fn call(&self, cx: &ServiceCtx<'_>, args: Value) -> Result<Value, ErrorObject> {
        // Arguments by content: `obj:3` says nothing in another run.
        let content = swap(&args, &mut |s| {
            let o = cx.object(&json!(s)).ok()?;
            Some(format!("blake3:{}", o.content_hash().to_hex()))
        });
        if let Some(v) = self.find(cx, &content) {
            self.count.hits.fetch_add(1, Ordering::Relaxed);
            tracing::info!(target: "host", service = %self.of.name, "answered from the cache");
            return Ok(v);
        }
        self.count.misses.fetch_add(1, Ordering::Relaxed);
        let v = self.inner.call(cx, args)?;
        if let Err(e) = self.put(cx, &content, &v) {
            tracing::warn!(target: "host", service = %self.of.name, "not kept: {}", e.message);
        }
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texts_are_swapped_at_any_depth() {
        let v = json!({"ref": "obj:1", "l": ["obj:2", 3, {"x": "other"}]});
        let mut f = |s: &str| s.strip_prefix("obj:").map(|n| format!("part:{n}"));
        let w = swap(&v, &mut f);
        assert_eq!(
            w,
            json!({"ref": "part:1", "l": ["part:2", 3, {"x": "other"}]})
        );
    }
}
