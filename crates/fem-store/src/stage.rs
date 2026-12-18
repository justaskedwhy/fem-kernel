//! Step staging (D-099, D-101): a time step is all or nothing.
//!
//! - [`StateSet`]: committed and scratch copies of the state vectors (u, and
//!   u', u'' when the order needs them); accepting a step swaps them.
//! - [`StepStage`]: while it is open, history appends and drops are staged
//!   and qp_state writes go to the trial copy. `commit` makes them real,
//!   `discard` forgets them.
//!
//! Checkpoints are refused while a step is open, so they never hold staged
//! data.

use fem_runtime::TaskCtx;
use fem_shm::{Backing, Segment, SegmentSpec};

use crate::budget::Owner;
use crate::store::Store;
use crate::{Result, StoreError};

/// Committed and scratch state vectors. The step call reads the committed
/// ones and writes the scratch ones; on accept [`StateSet::swap`] exchanges
/// them without copying.
#[derive(Debug)]
pub struct StateSet {
    committed: Vec<Segment>,
    scratch: Vec<Segment>,
}

impl StateSet {
    /// `count` vectors (1 for u, 2 with u', 3 with u'') of `bytes` each,
    /// twice.
    pub fn new(
        store: &mut Store,
        ctx: &TaskCtx,
        count: usize,
        bytes: usize,
        owner: &Owner,
    ) -> Result<StateSet> {
        let mut committed = Vec::with_capacity(count);
        let mut scratch = Vec::with_capacity(count);
        for _ in 0..count {
            committed.push(store.alloc(ctx, heap(bytes), owner)?);
            scratch.push(store.alloc(ctx, heap(bytes), owner)?);
        }
        Ok(StateSet { committed, scratch })
    }

    /// The accepted state, read by the step call.
    pub fn committed(&self) -> &[Segment] {
        &self.committed
    }

    /// Where the step call writes the new state.
    pub fn scratch(&self) -> &[Segment] {
        &self.scratch
    }

    /// Accepts the step: scratch becomes committed. Swaps handles, copies
    /// nothing.
    pub fn swap(&mut self) {
        std::mem::swap(&mut self.committed, &mut self.scratch);
    }
}

fn heap(bytes: usize) -> SegmentSpec {
    SegmentSpec {
        bytes,
        backing: Backing::Heap,
    }
}

/// Per-quadrature-point state (D-041): a committed copy and a trial copy.
#[derive(Debug)]
pub(crate) struct QpState {
    pub(crate) owner: Owner,
    pub(crate) committed: Segment,
    pub(crate) trial: Segment,
}

impl QpState {
    pub(crate) fn bytes(&self) -> u64 {
        (self.committed.len() + self.trial.len()) as u64
    }
}

/// Marks that a step is open.
#[derive(Debug, Default)]
pub(crate) struct StepState {}

/// An open step. Returned by [`Store::begin_step`]; must end with
/// [`StepStage::commit`] or [`StepStage::discard`].
#[derive(Debug)]
#[must_use = "a step must be committed or discarded"]
pub struct StepStage {
    _private: (),
}

impl StepStage {
    /// The step was accepted: staged history changes become real and every
    /// trial qp_state becomes committed.
    pub fn commit(self, store: &mut Store, ctx: &TaskCtx) -> Result<()> {
        let ids = store.history_ids();
        for id in ids {
            let mut h = store.histories.remove(&id).expect("listed");
            let r = store.commit_history(Some(ctx), &mut h);
            store.histories.insert(id, h);
            r?;
        }
        for q in store.qp.values_mut() {
            std::mem::swap(&mut q.committed, &mut q.trial);
        }
        store.step = None;
        Ok(())
    }

    /// The step was rejected or failed: nothing it staged is kept.
    pub fn discard(self, store: &mut Store) {
        let ids = store.history_ids();
        for id in ids {
            let mut h = store.histories.remove(&id).expect("listed");
            store.discard_history(&mut h);
            store.histories.insert(id, h);
        }
        store.step = None;
    }
}

impl Store {
    /// Opens a step. Every trial qp_state starts as a copy of its committed
    /// state.
    pub fn begin_step(&mut self) -> Result<StepStage> {
        assert!(self.step.is_none(), "a step is already open");
        for q in self.qp.values() {
            let src = q.committed.try_read().expect("no writer between steps");
            let mut dst = q.trial.try_write().expect("no reader between steps");
            dst.bytes_mut().copy_from_slice(src.bytes());
        }
        self.step = Some(StepState::default());
        Ok(StepStage { _private: () })
    }

    /// True while a step is open.
    pub fn step_open(&self) -> bool {
        self.step.is_some()
    }

    /// Creates a qp_state field of `bytes` bytes (D-041), zero-filled.
    pub fn qp_open(&mut self, ctx: &TaskCtx, name: &str, bytes: usize, owner: Owner) -> Result<()> {
        let committed = self.alloc(ctx, heap(bytes), &owner)?;
        let trial = self.alloc(ctx, heap(bytes), &owner)?;
        self.qp.insert(
            name.to_string(),
            QpState {
                owner,
                committed,
                trial,
            },
        );
        Ok(())
    }

    /// The committed copy (what the last accepted step left).
    pub fn qp_committed(&self, name: &str) -> Result<&Segment> {
        self.qp
            .get(name)
            .map(|q| &q.committed)
            .ok_or_else(|| StoreError::QpUnknown(name.to_string()))
    }

    /// The trial copy, written during a step.
    pub fn qp_trial(&self, name: &str) -> Result<&Segment> {
        self.qp
            .get(name)
            .map(|q| &q.trial)
            .ok_or_else(|| StoreError::QpUnknown(name.to_string()))
    }

    /// Names of the qp_state fields.
    pub fn qp_names(&self) -> Vec<String> {
        self.qp.keys().cloned().collect()
    }
}
