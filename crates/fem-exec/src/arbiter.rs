//! TaskArbiter: fem-exec's LeaseArbiter for kernel tasks (D-064, D-068).
//!
//! The scheduler asks for a task's leases before it runs the task; a lease
//! that is not free now is not waited for here: the request joins a queue
//! ordered by graph order, and the scheduler tries again when a holder
//! releases. One arbiter, no locks beyond its own table (D-064).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use fem_ids::{IdGen, LeaseId};
use fem_shm::{LeaseArbiter, LeaseMode, ReadGuard, Segment, WriteGuard};

#[derive(Debug)]
enum Held {
    Read(#[allow(dead_code)] ReadGuard),
    Write(#[allow(dead_code)] WriteGuard),
}

/// Leases of kernel tasks; `holder` is the task id, `order` its place in
/// graph order.
#[derive(Debug, Default)]
pub struct TaskArbiter {
    ids: IdGen<LeaseId>,
    held: Mutex<BTreeMap<u64, Vec<(LeaseId, Held)>>>,
    waiting: Mutex<BTreeSet<(u64, u64)>>,
}

impl TaskArbiter {
    /// The waiting requests as (order, holder), first to serve first.
    pub fn waiting(&self) -> Vec<(u64, u64)> {
        self.waiting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .collect()
    }

    /// Leases `holder` holds.
    pub fn count(&self, holder: u64) -> usize {
        self.held
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&holder)
            .map_or(0, Vec::len)
    }
}

impl LeaseArbiter for TaskArbiter {
    type Lease = LeaseId;

    fn acquire(
        &self,
        holder: u64,
        order: u64,
        segment: &Segment,
        mode: LeaseMode,
    ) -> Option<LeaseId> {
        if mode == LeaseMode::Write && segment.is_sealed() {
            return None;
        }
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        // An earlier task in graph order that is still waiting goes first.
        if waiting
            .iter()
            .next()
            .is_some_and(|&(o, h)| o < order && h != holder)
        {
            waiting.insert((order, holder));
            return None;
        }
        let id = self.ids.next();
        let got = match mode {
            LeaseMode::Read => segment.try_read_as(id).map(Held::Read),
            LeaseMode::Write => segment.try_write_as(id).map(Held::Write),
        };
        match got {
            Some(h) => {
                waiting.remove(&(order, holder));
                self.held
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .entry(holder)
                    .or_default()
                    .push((id, h));
                Some(id)
            }
            None => {
                waiting.insert((order, holder));
                None
            }
        }
    }

    fn release_all(&self, holder: u64) -> usize {
        self.waiting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&(_, h)| h != holder);
        self.held
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&holder)
            .map_or(0, |v| v.len())
    }
}
