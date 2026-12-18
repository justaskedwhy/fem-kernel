//! Counting of granted cores. Never grants more than the budget.

use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug)]
pub(crate) struct Budget {
    total: usize,
    free: AtomicUsize,
}

impl Budget {
    pub fn new(total: usize) -> Budget {
        Budget {
            total,
            free: AtomicUsize::new(total),
        }
    }

    pub fn total(&self) -> usize {
        self.total
    }

    pub fn free(&self) -> usize {
        self.free.load(Ordering::Acquire)
    }

    /// Takes between 1 and `want` cores, as many as are free. `None` if no
    /// core is free. One compare-and-swap loop, no lock.
    pub fn grant(&self, want: usize) -> Option<usize> {
        let want = want.max(1);
        let mut cur = self.free.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return None;
            }
            let take = want.min(cur);
            match self.free.compare_exchange_weak(
                cur,
                cur - take,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(take),
                Err(now) => cur = now,
            }
        }
    }

    pub fn release(&self, n: usize) {
        let before = self.free.fetch_add(n, Ordering::AcqRel);
        debug_assert!(before + n <= self.total, "released more cores than granted");
    }
}

/// Gives the cores back when dropped, also when the task panics.
pub(crate) struct Grant {
    pub budget: std::sync::Arc<Budget>,
    pub cores: usize,
}

impl Drop for Grant {
    fn drop(&mut self) {
        self.budget.release(self.cores);
    }
}
