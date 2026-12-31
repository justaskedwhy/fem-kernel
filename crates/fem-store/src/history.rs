//! The history store (D-035, D-079, D-080): series of vectors a module
//! appends to, kept in fixed-size chunks that can be spilled one by one.
//!
//! The kernel never decides what is kept: the module appends, drops the
//! oldest or newest entries, and closes the series. Out of room is an error.
//!
//! Entry `k = 0` is the newest. During a time step (see [`crate::StepStage`])
//! appends and drops are staged: reads and weighted sums in the same step see
//! them, and they become real only on commit (D-099, D-101).

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;

use fem_ids::HistoryId;
use fem_pxf::{ArrayMeta, DType, PxfArray, Shape};
use fem_runtime::TaskCtx;
use fem_shm::{Backing, ReadGuard, Segment, SegmentSpec, ShmError};
use fem_units::Unit;

use crate::budget::{Owner, Reservation};
use crate::store::Store;
use crate::{Result, StoreError};

/// Most entries one chunk holds. Keeps chunks of small entries small; large
/// entries fill a chunk of `history_chunk_bytes`.
pub const MAX_ENTRIES_PER_CHUNK: usize = 1024;

/// How [`Store::history_combine`] adds up the weighted entries.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum SumMode {
    /// Compensated (Kahan) summation in fixed forward order, k = 0 first
    /// (D-080 default).
    #[default]
    Kahan,
    /// Plain summation in the same order.
    Plain,
}

/// What a history holds, for `core.history.info`.
#[derive(Clone, Debug, PartialEq)]
pub struct HistoryInfo {
    /// The history.
    pub id: HistoryId,
    /// Entries visible now (staged ones included during a step).
    pub len: usize,
    /// Capacity, if the module set one.
    pub capacity: Option<usize>,
    /// Values per entry.
    pub entry_len: usize,
    /// Unit of every value.
    pub unit: Option<Unit>,
    /// Entries per chunk.
    pub per_chunk: usize,
    /// Chunks held in memory.
    pub chunks_ram: usize,
    /// Chunks spilled to disk.
    pub chunks_disk: usize,
}

#[derive(Debug)]
pub(crate) enum Chunk {
    Ram { seg: Segment, serial: u64 },
    Disk { path: PathBuf, serial: u64 },
}

impl Chunk {
    fn serial(&self) -> u64 {
        match self {
            Chunk::Ram { serial, .. } | Chunk::Disk { serial, .. } => *serial,
        }
    }

    fn remove_file(&self) {
        if let Chunk::Disk { path, .. } = self {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Staged changes of the open step: `a` appends written after the committed
/// entries, the `t` newest committed entries dropped, then the `s` oldest of
/// what remains dropped.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct Stage {
    a: usize,
    s: usize,
    t: usize,
}

#[derive(Debug)]
pub(crate) struct History {
    pub(crate) id: HistoryId,
    pub(crate) owner: Owner,
    pub(crate) entry: ArrayMeta,
    pub(crate) n: usize,
    pub(crate) per_chunk: usize,
    pub(crate) ring: VecDeque<Chunk>,
    pub(crate) front_skip: usize,
    pub(crate) len: usize,
    pub(crate) cap: Option<usize>,
    pub(crate) stage: Stage,
    pub(crate) reservation: Option<Reservation>,
}

impl History {
    fn chunk_bytes(&self) -> usize {
        self.per_chunk * self.n * 8
    }

    /// Entries visible now.
    pub(crate) fn visible(&self) -> usize {
        (self.len - self.stage.t + self.stage.a) - self.stage.s
    }

    /// Physical slot (counted from the first slot of the first chunk) of
    /// visible entry `k` (0 = newest).
    fn slot_of(&self, k: usize) -> usize {
        let l = self.len - self.stage.t + self.stage.a;
        let j = l - 1 - k; // index in the list before the oldest drop
        if j < self.len - self.stage.t {
            self.front_skip + j
        } else {
            self.front_skip + self.len + (j - (self.len - self.stage.t))
        }
    }

    /// Chunks needed to hold every slot in use (committed and staged).
    fn chunks_needed(&self) -> usize {
        (self.front_skip + self.len + self.stage.a).div_ceil(self.per_chunk)
    }

    pub(crate) fn ram_bytes(&self) -> u64 {
        self.ring
            .iter()
            .map(|c| match c {
                Chunk::Ram { seg, .. } => seg.len() as u64,
                Chunk::Disk { .. } => 0,
            })
            .sum()
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        (self.ring.len() * self.chunk_bytes()) as u64
    }

    fn remove_files(&self) {
        for c in &self.ring {
            c.remove_file();
        }
    }
}

impl Store {
    /// Opens a history whose entries look like `entry` (dtype f64, any
    /// shape, a unit). With a capacity, the memory for that many entries is
    /// reserved now, so running out shows at plan time.
    pub fn history_open(
        &mut self,
        entry: ArrayMeta,
        capacity: Option<usize>,
        owner: Owner,
    ) -> Result<HistoryId> {
        let id = HistoryId(self.next_history);
        self.open_history_as(id, entry, capacity, owner)?;
        Ok(id)
    }

    pub(crate) fn open_history_as(
        &mut self,
        id: HistoryId,
        entry: ArrayMeta,
        capacity: Option<usize>,
        owner: Owner,
    ) -> Result<()> {
        if entry.dtype != DType::F64 {
            return Err(StoreError::HistoryShape {
                id,
                msg: format!("entries must be f64, not {:?}", entry.dtype),
            });
        }
        let n = entry.len().max(1);
        let mut per_chunk =
            (self.cfg.history_chunk_bytes / (n * 8)).clamp(1, MAX_ENTRIES_PER_CHUNK);
        if let Some(c) = capacity {
            per_chunk = per_chunk.min(c.max(1));
        }
        let reservation = match capacity {
            Some(c) => {
                let bytes = (c.div_ceil(per_chunk) * per_chunk * n * 8) as u64;
                Some(self.reserve(bytes, owner.clone())?)
            }
            None => None,
        };
        self.next_history = self.next_history.max(id.0 + 1);
        self.histories.insert(
            id,
            History {
                id,
                owner,
                entry,
                n,
                per_chunk,
                ring: VecDeque::new(),
                front_skip: 0,
                len: 0,
                cap: capacity,
                stage: Stage::default(),
                reservation,
            },
        );
        tracing::debug!(target: "store.history", id = id.0, n, per_chunk, ?capacity, "opened");
        Ok(())
    }

    fn take_history(&mut self, id: HistoryId) -> Result<History> {
        self.histories
            .remove(&id)
            .ok_or(StoreError::HistoryUnknown(id))
    }

    fn with_history<R>(
        &mut self,
        id: HistoryId,
        f: impl FnOnce(&mut Store, &mut History) -> Result<R>,
    ) -> Result<R> {
        let mut h = self.take_history(id)?;
        let r = f(self, &mut h);
        self.histories.insert(id, h);
        r
    }

    /// Appends one entry (staged while a step is open).
    pub fn history_append(&mut self, ctx: &TaskCtx, id: HistoryId, values: &[f64]) -> Result<()> {
        let in_step = self.step.is_some();
        self.with_history(id, |st, h| {
            if values.len() != h.n {
                return Err(StoreError::HistoryShape {
                    id,
                    msg: format!(
                        "entry has {} values, the history holds {}",
                        values.len(),
                        h.n
                    ),
                });
            }
            if let Some(cap) = h.cap {
                if h.visible() >= cap {
                    return Err(StoreError::HistoryFull {
                        id,
                        reason: format!("capacity of {cap} entries reached"),
                    });
                }
            }
            let slot = h.front_skip + h.len + h.stage.a;
            st.ensure_chunks(ctx, h, slot / h.per_chunk + 1)?;
            st.write_slot(ctx, h, slot, values)?;
            h.stage.a += 1;
            if !in_step {
                st.commit_history(None, h)?;
            }
            Ok(())
        })
    }

    /// Drops the `n` oldest entries (staged while a step is open).
    pub fn history_drop_oldest(&mut self, id: HistoryId, n: usize) -> Result<()> {
        let in_step = self.step.is_some();
        self.with_history(id, |st, h| {
            check_count(h, n, "drop_oldest")?;
            h.stage.s += n;
            if !in_step {
                st.commit_history(None, h)?;
            }
            Ok(())
        })
    }

    /// Drops the `n` newest entries (staged while a step is open).
    pub fn history_drop_newest(&mut self, id: HistoryId, n: usize) -> Result<()> {
        let in_step = self.step.is_some();
        self.with_history(id, |st, h| {
            check_count(h, n, "drop_newest")?;
            if n <= h.stage.a {
                h.stage.a -= n;
            } else {
                h.stage.t += n - h.stage.a;
                h.stage.a = 0;
            }
            if !in_step {
                st.commit_history(None, h)?;
            }
            Ok(())
        })
    }

    /// Entry `k` (0 = newest) as a new vector.
    pub fn history_read(&mut self, _ctx: &TaskCtx, id: HistoryId, k: usize) -> Result<Vec<f64>> {
        let h = self
            .histories
            .get(&id)
            .ok_or(StoreError::HistoryUnknown(id))?;
        if k >= h.visible() {
            return Err(StoreError::HistoryRange {
                id,
                msg: format!("entry {k} asked, {} stored", h.visible()),
            });
        }
        let slot = h.slot_of(k);
        let mut guards = BTreeMap::new();
        let x = self.slot_slice(h, slot, &mut guards)?;
        Ok(x.to_vec())
    }

    /// `sum_k weights[k] * entry_k`, k = 0 the newest, as one vector
    /// (D-035): a sealed `(n,)` array with the entries' unit, in its own
    /// shared segment charged to the history's owner, so the kernel can
    /// hand it to a module without a copy (LLD 7, D-121). The sum runs
    /// over k in fixed forward order for every value, so the result is
    /// the same for any thread count (D-054, D-080).
    pub fn history_combine(
        &mut self,
        ctx: &TaskCtx,
        id: HistoryId,
        weights: &[f64],
        mode: SumMode,
    ) -> Result<PxfArray> {
        let (n, unit, owner) = {
            let h = self
                .histories
                .get(&id)
                .ok_or(StoreError::HistoryUnknown(id))?;
            (h.n, h.entry.unit, h.owner.clone())
        };
        let values = self.combine_values(ctx, id, weights, mode)?;
        let meta = ArrayMeta {
            dtype: DType::F64,
            shape: Shape::from_slice(&[n]),
            unit,
        };
        let seg = self.alloc(
            ctx,
            SegmentSpec {
                bytes: meta.nbytes(),
                backing: Backing::Shared,
            },
            &owner,
        )?;
        {
            let mut w = seg.try_write().ok_or(StoreError::Alloc(ShmError::Busy))?;
            w.window_mut::<f64>(0, n)?.copy_from_slice(&values);
        }
        match seg.seal() {
            Ok(()) | Err(ShmError::SealUnsupported) => {}
            Err(e) => return Err(e.into()),
        }
        Ok(PxfArray::new(meta, seg, 0)?)
    }

    fn combine_values(
        &mut self,
        ctx: &TaskCtx,
        id: HistoryId,
        weights: &[f64],
        mode: SumMode,
    ) -> Result<Vec<f64>> {
        let h = self
            .histories
            .get(&id)
            .ok_or(StoreError::HistoryUnknown(id))?;
        if weights.len() > h.visible() {
            return Err(StoreError::HistoryRange {
                id,
                msg: format!(
                    "{} weights given, {} entries stored",
                    weights.len(),
                    h.visible()
                ),
            });
        }
        let mut guards = BTreeMap::new();
        for k in 0..weights.len() {
            self.load_guard(h, h.slot_of(k) / h.per_chunk, &mut guards)?;
        }
        let slices: Vec<&[f64]> = (0..weights.len())
            .map(|k| {
                let slot = h.slot_of(k);
                let g: &ReadGuard = &guards[&(slot / h.per_chunk)];
                let at = (slot % h.per_chunk) * h.n;
                &g.as_slice::<f64>().expect("f64 chunk")[at..at + h.n]
            })
            .collect();
        let out = ctx.par_reduce(
            h.n,
            |r| {
                let mut part = Vec::with_capacity(r.len());
                for c in r {
                    part.push(weighted(&slices, weights, c, mode));
                }
                part
            },
            |mut a, b| {
                a.extend_from_slice(&b);
                a
            },
        );
        Ok(out)
    }

    /// What a history holds.
    pub fn history_info(&self, id: HistoryId) -> Result<HistoryInfo> {
        let h = self
            .histories
            .get(&id)
            .ok_or(StoreError::HistoryUnknown(id))?;
        let ram = h
            .ring
            .iter()
            .filter(|c| matches!(c, Chunk::Ram { .. }))
            .count();
        Ok(HistoryInfo {
            id,
            len: h.visible(),
            capacity: h.cap,
            entry_len: h.n,
            unit: h.entry.unit,
            per_chunk: h.per_chunk,
            chunks_ram: ram,
            chunks_disk: h.ring.len() - ram,
        })
    }

    /// Closes a history and frees its chunks and spill files.
    pub fn history_close(&mut self, id: HistoryId) -> Result<()> {
        let h = self.take_history(id)?;
        h.remove_files();
        Ok(())
    }

    /// Ids of open histories.
    pub fn history_ids(&self) -> Vec<HistoryId> {
        self.histories.keys().copied().collect()
    }

    // ------------------------------------------------------------ internals

    fn ensure_chunks(&mut self, ctx: &TaskCtx, h: &mut History, count: usize) -> Result<()> {
        while h.ring.len() < count {
            let seg = self.alloc_chunk(ctx, h)?;
            let serial = self.chunk_serial();
            h.ring.push_back(Chunk::Ram { seg, serial });
        }
        Ok(())
    }

    fn alloc_chunk(&mut self, ctx: &TaskCtx, h: &mut History) -> Result<Segment> {
        let spec = SegmentSpec {
            bytes: h.chunk_bytes(),
            backing: Backing::Heap,
        };
        let res = match h.reservation.as_mut() {
            Some(r) if r.bytes() > 0 => self.alloc_reserved(ctx, spec, r),
            _ => self.alloc(ctx, spec, &h.owner.clone()),
        };
        res.map_err(|e| match e {
            StoreError::OverBudget { need, free, .. } => StoreError::HistoryFull {
                id: h.id,
                reason: format!("memory budget exhausted ({need} bytes needed, {free} free)"),
            },
            other => other,
        })
    }

    /// Brings chunk `ci` back into memory if it was spilled, so it can be
    /// written.
    fn chunk_to_ram(&mut self, ctx: &TaskCtx, h: &mut History, ci: usize) -> Result<()> {
        let path = match &h.ring[ci] {
            Chunk::Ram { .. } => return Ok(()),
            Chunk::Disk { path, .. } => path.clone(),
        };
        let seg = self.alloc_chunk(ctx, h)?;
        let bytes = std::fs::read(&path).map_err(|e| StoreError::spill_io(&path, e))?;
        {
            let mut g = seg.try_write().expect("new segment has no other holder");
            g.bytes_mut()[..bytes.len()].copy_from_slice(&bytes);
        }
        let _ = std::fs::remove_file(&path);
        let serial = h.ring[ci].serial();
        h.ring[ci] = Chunk::Ram { seg, serial };
        Ok(())
    }

    fn write_slot(&mut self, ctx: &TaskCtx, h: &mut History, slot: usize, v: &[f64]) -> Result<()> {
        let ci = slot / h.per_chunk;
        self.chunk_to_ram(ctx, h, ci)?;
        let Chunk::Ram { seg, .. } = &h.ring[ci] else {
            unreachable!("chunk_to_ram")
        };
        let mut g = seg
            .try_write()
            .expect("history chunks are only touched by the scheduler thread");
        let at = (slot % h.per_chunk) * h.n;
        g.as_mut_slice::<f64>().expect("f64 chunk")[at..at + h.n].copy_from_slice(v);
        Ok(())
    }

    fn copy_slot(&mut self, ctx: &TaskCtx, h: &mut History, from: usize, to: usize) -> Result<()> {
        let v = {
            let mut guards = BTreeMap::new();
            self.slot_slice(h, from, &mut guards)?.to_vec()
        };
        self.write_slot(ctx, h, to, &v)
    }

    fn load_guard(
        &self,
        h: &History,
        ci: usize,
        guards: &mut BTreeMap<usize, ReadGuard>,
    ) -> Result<()> {
        if guards.contains_key(&ci) {
            return Ok(());
        }
        let seg = match &h.ring[ci] {
            Chunk::Ram { seg, .. } => seg.clone(),
            Chunk::Disk { path, .. } => self.alloc.map_file(path, false)?,
        };
        let g = seg
            .try_read()
            .expect("history chunks are only written by the scheduler thread");
        guards.insert(ci, g);
        Ok(())
    }

    fn slot_slice<'g>(
        &self,
        h: &History,
        slot: usize,
        guards: &'g mut BTreeMap<usize, ReadGuard>,
    ) -> Result<&'g [f64]> {
        let ci = slot / h.per_chunk;
        self.load_guard(h, ci, guards)?;
        let at = (slot % h.per_chunk) * h.n;
        Ok(&guards[&ci].as_slice::<f64>().expect("f64 chunk")[at..at + h.n])
    }

    /// Makes the staged changes of one history real. Staged appends already
    /// sit in their slots; when newest committed entries were dropped in the
    /// same step, the staged ones move back to close the gap (this needs
    /// `ctx`, and can only happen inside a step).
    pub(crate) fn commit_history(&mut self, ctx: Option<&TaskCtx>, h: &mut History) -> Result<()> {
        let Stage { a, s, t } = h.stage;
        if t > 0 && a > 0 {
            let ctx = ctx.expect("moves only happen when a step commits, which passes a context");
            for i in 0..a {
                let from = h.front_skip + h.len + i;
                let to = h.front_skip + h.len - t + i;
                self.copy_slot(ctx, h, from, to)?;
            }
        }
        h.len = h.len - t + a;
        h.front_skip += s;
        h.len -= s;
        h.stage = Stage::default();
        self.trim_chunks(h);
        Ok(())
    }

    /// Drops the staged changes of one history.
    pub(crate) fn discard_history(&mut self, h: &mut History) {
        h.stage = Stage::default();
        self.trim_chunks(h);
    }

    fn trim_chunks(&mut self, h: &mut History) {
        while h.front_skip >= h.per_chunk && !h.ring.is_empty() {
            if let Some(c) = h.ring.pop_front() {
                c.remove_file();
            }
            h.front_skip -= h.per_chunk;
        }
        if h.len == 0 && h.stage.a == 0 {
            h.front_skip = 0;
        }
        let need = h.chunks_needed();
        while h.ring.len() > need {
            if let Some(c) = h.ring.pop_back() {
                c.remove_file();
            }
        }
    }

    /// Spills the oldest history chunks (by creation) until `bytes` fit.
    /// Never the chunk holding the newest entry.
    pub(crate) fn spill_history_chunks(&mut self, bytes: u64) -> Result<()> {
        let mut cands: Vec<(u64, HistoryId, usize)> = Vec::new();
        for (id, h) in &self.histories {
            let last = h.chunks_needed().saturating_sub(1);
            for (ci, c) in h.ring.iter().enumerate() {
                if let Chunk::Ram { seg, serial } = c {
                    if ci < last && seg.ref_count() == 1 {
                        cands.push((*serial, *id, ci));
                    }
                }
            }
        }
        cands.sort();
        for (serial, id, ci) in cands {
            if self.budget.excess(bytes) == 0 {
                break;
            }
            let path = self
                .cfg
                .spill_dir
                .join(format!("history-{}-{serial}.chunk", id.0));
            let h = self.histories.get_mut(&id).expect("listed");
            let Chunk::Ram { seg, .. } = &h.ring[ci] else {
                continue;
            };
            {
                let g = seg.try_read().expect("not written now");
                std::fs::write(&path, g.bytes()).map_err(|e| StoreError::spill_io(&path, e))?;
            }
            h.ring[ci] = Chunk::Disk { path, serial };
            tracing::debug!(target: "store.spill", history = id.0, chunk = serial, "spilled history chunk");
        }
        Ok(())
    }
}

fn check_count(h: &History, n: usize, what: &str) -> Result<()> {
    if n > h.visible() {
        return Err(StoreError::HistoryRange {
            id: h.id,
            msg: format!("{what}({n}) asked, {} stored", h.visible()),
        });
    }
    Ok(())
}

fn weighted(slices: &[&[f64]], w: &[f64], c: usize, mode: SumMode) -> f64 {
    match mode {
        SumMode::Plain => {
            let mut s = 0.0;
            for (k, x) in slices.iter().enumerate() {
                s += w[k] * x[c];
            }
            s
        }
        SumMode::Kahan => {
            let mut s = 0.0f64;
            let mut comp = 0.0f64;
            for (k, x) in slices.iter().enumerate() {
                let y = w[k] * x[c] - comp;
                let t = s + y;
                comp = (t - s) - y;
                s = t;
            }
            s
        }
    }
}
