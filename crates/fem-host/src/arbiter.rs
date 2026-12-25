//! ModuleArbiter: leases for module calls (D-064, D-068).
//!
//! A module asks for a lease with `lease.acquire` and ends it with
//! `lease.release`. Requests are served in arrival order on the calling
//! thread; a request that cannot be granted yet waits (with backoff) for
//! the holder to release, up to [`ModuleArbiter::wait`]. When a call ends,
//! by any route, [`LeaseArbiter::release_all`] ends what is left and the
//! host logs `host.lease_leak` (D-107).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use fem_ids::{IdGen, LeaseId};
use fem_shm::{LeaseArbiter, LeaseMode, ReadGuard, Segment, WriteGuard};

/// One held lease.
#[derive(Debug)]
enum Held {
    Read(#[allow(dead_code)] ReadGuard),
    Write(#[allow(dead_code)] WriteGuard),
}

/// The arbiter for module calls. `holder` is the call id.
pub struct ModuleArbiter {
    ids: IdGen<LeaseId>,
    held: Mutex<BTreeMap<u64, Vec<(LeaseId, Held)>>>,
    given: std::sync::atomic::AtomicU64,
    /// How long a request may wait for a conflicting lease to end.
    pub wait: Duration,
}

impl std::fmt::Debug for ModuleArbiter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModuleArbiter")
            .field("holders", &self.held().len())
            .field("wait", &self.wait)
            .finish()
    }
}

impl Default for ModuleArbiter {
    fn default() -> Self {
        ModuleArbiter::new(Duration::from_secs(30))
    }
}

impl ModuleArbiter {
    /// An arbiter whose requests wait at most `wait`.
    pub fn new(wait: Duration) -> ModuleArbiter {
        ModuleArbiter {
            ids: IdGen::new(),
            held: Mutex::new(BTreeMap::new()),
            given: Default::default(),
            wait,
        }
    }

    fn held(&self) -> std::sync::MutexGuard<'_, BTreeMap<u64, Vec<(LeaseId, Held)>>> {
        self.held.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Leases given so far.
    pub fn given(&self) -> u64 {
        self.given.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Ends one lease. False when `holder` does not hold it.
    pub fn release(&self, holder: u64, lease: LeaseId) -> bool {
        let mut g = self.held();
        let Some(v) = g.get_mut(&holder) else {
            return false;
        };
        let before = v.len();
        v.retain(|(id, _)| *id != lease);
        let found = v.len() != before;
        if v.is_empty() {
            g.remove(&holder);
        }
        found
    }

    /// Leases `holder` holds now.
    pub fn count(&self, holder: u64) -> usize {
        self.held().get(&holder).map_or(0, Vec::len)
    }
}

impl LeaseArbiter for ModuleArbiter {
    type Lease = LeaseId;

    fn acquire(
        &self,
        holder: u64,
        _order: u64,
        segment: &Segment,
        mode: LeaseMode,
    ) -> Option<LeaseId> {
        // Calls run one at a time per module and fem-exec issues them in
        // graph order (D-064), so arrival order is graph order here.
        if mode == LeaseMode::Write && segment.is_sealed() {
            return None;
        }
        let id = self.ids.next();
        let start = Instant::now();
        let mut pause = Duration::from_micros(50);
        loop {
            let got = match mode {
                LeaseMode::Read => segment.try_read_as(id).map(Held::Read),
                LeaseMode::Write => segment.try_write_as(id).map(Held::Write),
            };
            if let Some(h) = got {
                let one = std::sync::atomic::Ordering::Relaxed;
                self.given.fetch_add(1, one);
                self.held().entry(holder).or_default().push((id, h));
                return Some(id);
            }
            if start.elapsed() >= self.wait {
                return None;
            }
            std::thread::sleep(pause);
            pause = (pause * 2).min(Duration::from_millis(20));
        }
    }

    fn release_all(&self, holder: u64) -> usize {
        self.held().remove(&holder).map_or(0, |v| v.len())
    }
}
