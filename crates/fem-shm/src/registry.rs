//! The lease registry: who holds which segment, in which mode, since when.
//! For diagnostics and the run report only (D-064); it decides nothing.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use fem_ids::{LeaseId, SegmentId};

/// Read or write.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum LeaseMode {
    /// Shared read access.
    Read,
    /// Exclusive write access.
    Write,
}

/// One held guard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseRecord {
    /// The segment.
    pub segment: SegmentId,
    /// The arbiter's lease id, if the guard was taken for one.
    pub holder: Option<LeaseId>,
    /// Read or write.
    pub mode: LeaseMode,
    /// When the guard was taken.
    pub since: Instant,
}

#[derive(Debug, Default)]
pub(crate) struct Registry {
    next: AtomicU64,
    entries: Mutex<HashMap<u64, LeaseRecord>>,
}

impl Registry {
    pub fn insert(&self, rec: LeaseRecord) -> u64 {
        let key = self.next.fetch_add(1, Ordering::Relaxed);
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, rec);
        key
    }

    pub fn remove(&self, key: u64) {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
    }

    pub fn snapshot(&self) -> Vec<LeaseRecord> {
        let mut v: Vec<_> = self
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        v.sort_by_key(|r| (r.segment, r.since));
        v
    }
}
