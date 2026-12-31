//! The artifact cache (D-039): content-addressed bin files in `.fem/cache/`,
//! kept across runs, never evicted automatically. Every hit is logged.

use std::path::PathBuf;

use fem_ids::{Hash256, ModuleId, codes};
use fem_pxf::codec::bin;
use fem_pxf::{PxfError, PxfObject};
use serde_json::{Value, json};

use crate::budget::StoreWarning;
use crate::store::Store;
use crate::{Result, StoreError};

/// What a cached artifact depends on: the module id and version and the
/// inputs the module chose (D-039). Equal keys mean equal artifacts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheKey {
    hash: Hash256,
}

impl CacheKey {
    /// A key from the module id, its version and its chosen inputs (any
    /// JSON: object hashes as hex strings, parameters as values). Object
    /// keys are sorted before hashing, so their order does not matter.
    pub fn new(module: &ModuleId, version: &str, inputs: &Value) -> CacheKey {
        let v = json!({ "module": module.as_str(), "version": version, "inputs": inputs });
        let text = serde_json::to_vec(&fem_pxf::canonical_json(&v)).expect("serializes");
        CacheKey {
            hash: Hash256(*blake3::hash(&text).as_bytes()),
        }
    }

    /// The key's hash (the file name in the cache).
    pub fn hash(&self) -> Hash256 {
        self.hash
    }
}

impl Store {
    fn cache_path(&self, key: &CacheKey) -> PathBuf {
        self.cfg
            .cache_dir
            .join(format!("{}.pxfb", key.hash.to_hex()))
    }

    /// Stores an artifact under `key`; false when there was one already, which
    /// is kept.
    pub fn cache_put(&mut self, key: &CacheKey, obj: &PxfObject) -> Result<bool> {
        std::fs::create_dir_all(&self.cfg.cache_dir)
            .map_err(|e| StoreError::spill_io(&self.cfg.cache_dir, e))?;
        let path = self.cache_path(key);
        if path.exists() {
            return Ok(false);
        }
        bin::write(obj, &path)?;
        tracing::debug!(target: "store.cache", key = %key.hash.to_hex(), "stored");
        Ok(true)
    }

    /// Where a file that belongs to the artifact under `key` goes.
    pub fn cache_file(&self, key: &CacheKey, extension: &str) -> PathBuf {
        self.cache_path(key).with_extension(extension)
    }

    /// As [`Store::cache_put`], but in place of what is there: for an
    /// artifact that turned out to be of no use.
    pub fn cache_replace(&mut self, key: &CacheKey, obj: &PxfObject) -> Result<()> {
        let path = self.cache_path(key);
        if path.exists() {
            std::fs::remove_file(&path).map_err(|e| StoreError::spill_io(&path, e))?;
        }
        self.cache_put(key, obj).map(|_| ())
    }

    /// The artifact under `key`, if there is one. A file that fails its
    /// hash check is removed, a `store.cache_corrupt` warning is recorded,
    /// and the result is a miss, so the caller recomputes.
    pub fn cache_get(&mut self, key: &CacheKey) -> Result<Option<PxfObject>> {
        let path = self.cache_path(key);
        if !path.exists() {
            tracing::debug!(target: "store.cache", key = %key.hash.to_hex(), "miss");
            return Ok(None);
        }
        match bin::map(&path, &self.alloc) {
            Ok(obj) => {
                tracing::info!(target: "store.cache", key = %key.hash.to_hex(), path = %path.display(), "cache hit");
                Ok(Some(obj))
            }
            Err(e @ (PxfError::BinCorrupt { .. } | PxfError::Schema { .. })) => {
                let _ = std::fs::remove_file(&path);
                let err = StoreError::CacheCorrupt {
                    path: path.display().to_string(),
                    msg: e.to_string(),
                };
                tracing::warn!(target: "store.cache", "{err}");
                self.warnings.push(StoreWarning {
                    code: codes::STORE_CACHE_CORRUPT,
                    owner: None,
                    message: err.to_string(),
                    hint: "the artifact is recomputed; nothing to do".into(),
                });
                Ok(None)
            }
            Err(e) => Err(e.into()),
        }
    }
}
