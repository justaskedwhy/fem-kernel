//! The object table, allocation through the budget, spill and reload
//! (LLD fem-store, "How spilling works").

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use fem_ids::{Hash256, HistoryId, ObjectId, SegmentId, warnings};
use fem_pxf::PxfObject;
use fem_pxf::codec::bin;
use fem_runtime::TaskCtx;
use fem_shm::{Allocator, HugePages, Segment, SegmentSpec};

use crate::budget::{Budget, Owner, Reservation, SPILL_AT, StoreHook, StoreWarning};
use crate::history::History;
use crate::stage::{QpState, StepState};
use crate::{Result, StoreError};

/// A position in the plan's graph order (from fem-plan). Spill takes the
/// object whose next use is furthest away first (L-28, D-079).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct StageTick(pub u64);

/// How a store is set up. fem-plan fills it from `--mem`, `[memory]` and
/// the run folder (D-061).
#[derive(Clone, Debug)]
pub struct StoreConfig {
    /// Budget in bytes (default 60% of RAM, D-065).
    pub limit: u64,
    /// Warn when use passes this fraction of the limit.
    pub warn_at: f32,
    /// Where spill files go (inside the run folder).
    pub spill_dir: PathBuf,
    /// Where the artifact cache lives (`.fem/cache/`, D-039).
    pub cache_dir: PathBuf,
    /// Huge pages for large heap segments (D-074).
    pub huge_pages: HugePages,
    /// Smallest segment that gets huge pages.
    pub huge_pages_min: usize,
    /// Target bytes of one history chunk (D-079: fixed-size chunks).
    pub history_chunk_bytes: usize,
}

impl StoreConfig {
    /// Defaults: 60% of RAM, warn at 85%, history chunks of 256 MiB.
    pub fn new(spill_dir: impl Into<PathBuf>, cache_dir: impl Into<PathBuf>) -> StoreConfig {
        StoreConfig {
            limit: crate::budget::default_limit(),
            warn_at: 0.85,
            spill_dir: spill_dir.into(),
            cache_dir: cache_dir.into(),
            huge_pages: HugePages::Off,
            huge_pages_min: 32 << 20,
            history_chunk_bytes: 256 << 20,
        }
    }
}

/// Where an object's bytes are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Residence {
    /// Only in memory.
    Ram,
    /// Only in a spill file.
    Disk {
        /// The bin file.
        path: PathBuf,
    },
    /// In memory and in a spill file (reloaded, or spilled earlier).
    Both {
        /// The bin file.
        path: PathBuf,
    },
}

impl Residence {
    fn path(&self) -> Option<&PathBuf> {
        match self {
            Residence::Ram => None,
            Residence::Disk { path } | Residence::Both { path } => Some(path),
        }
    }
}

#[derive(Debug)]
pub(crate) struct Entry {
    pub(crate) obj: Option<Arc<PxfObject>>,
    pub(crate) residence: Residence,
    pub(crate) bytes: u64,
    pub(crate) hash: Hash256,
    pub(crate) next_use: Option<StageTick>,
    /// Count of the puts and gets of the store when it was last one of them.
    pub(crate) used: u64,
    pub(crate) owner: Owner,
    pub(crate) refs: u32,
    pub(crate) pinned: bool,
}

/// What one object looks like from outside, for reports and tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryInfo {
    /// Where its bytes are.
    pub residence: Residence,
    /// Its size.
    pub bytes: u64,
    /// Its content hash.
    pub hash: Hash256,
    /// Who put it.
    pub owner: Owner,
    /// How many `put`s of the same content are not yet dropped.
    pub refs: u32,
}

/// The object store. Changed only on the scheduler thread (D-045, D-052);
/// the budget counters inside are atomics because memory is freed on any
/// thread.
#[derive(Debug)]
pub struct Store {
    pub(crate) budget: Arc<Budget>,
    pub(crate) alloc: Arc<Allocator>,
    pub(crate) cfg: StoreConfig,
    pub(crate) table: BTreeMap<ObjectId, Entry>,
    pub(crate) by_hash: HashMap<Hash256, ObjectId>,
    pub(crate) next_object: u64,
    pub(crate) tick: StageTick,
    pub(crate) histories: BTreeMap<HistoryId, History>,
    pub(crate) next_history: u64,
    pub(crate) next_chunk: u64,
    pub(crate) qp: BTreeMap<String, QpState>,
    pub(crate) step: Option<StepState>,
    pub(crate) warnings: Vec<StoreWarning>,
    spills: Vec<ObjectId>,
    warned_high: bool,
    warned_spill: bool,
    hints: HashMap<Owner, u64>,
    hint_warned: Vec<Owner>,
    growth: HashMap<Owner, (u64, u32, bool)>,
    uses: u64,
}

/// Iterations in a row that must grow before [`Store::end_iteration`] warns:
/// more than a multistep method needs to fill its window.
pub const GROWING: u32 = 10;

impl Store {
    /// Builds a store with its own allocator, whose release hook counts
    /// into the budget.
    pub fn new(cfg: StoreConfig) -> Result<Store> {
        let budget = Budget::new(cfg.limit, cfg.warn_at);
        let alloc = Allocator::new(StoreHook::new(budget.clone()))
            .with_huge_pages(cfg.huge_pages, cfg.huge_pages_min);
        std::fs::create_dir_all(&cfg.spill_dir)
            .map_err(|e| StoreError::spill_io(&cfg.spill_dir, e))?;
        Ok(Store {
            budget,
            alloc: Arc::new(alloc),
            cfg,
            table: BTreeMap::new(),
            by_hash: HashMap::new(),
            next_object: 1,
            uses: 0,
            tick: StageTick(0),
            histories: BTreeMap::new(),
            next_history: 1,
            next_chunk: 1,
            qp: BTreeMap::new(),
            step: None,
            warnings: Vec::new(),
            spills: Vec::new(),
            warned_high: false,
            warned_spill: false,
            hints: HashMap::new(),
            hint_warned: Vec::new(),
            growth: HashMap::new(),
        })
    }

    /// The budget.
    pub fn budget(&self) -> &Arc<Budget> {
        &self.budget
    }

    /// The allocator every kernel object is built with, so its bytes count.
    pub fn allocator(&self) -> &Arc<Allocator> {
        &self.alloc
    }

    /// The configuration.
    pub fn config(&self) -> &StoreConfig {
        &self.cfg
    }

    // ---------------------------------------------------------------- plan

    /// Promises `bytes` to `owner` (D-055). Fails early, at plan time, if all
    /// promises together could never fit in the limit.
    pub fn reserve(&mut self, bytes: u64, owner: Owner) -> Result<Reservation> {
        let reserved = self.budget.reserved();
        if reserved.saturating_add(bytes) > self.budget.limit() {
            return Err(StoreError::ReserveImpossible {
                bytes,
                owner: owner.to_string(),
                reserved,
                limit: self.budget.limit(),
            });
        }
        Ok(Reservation::new(bytes, owner, self.budget.clone()))
    }

    /// The stage now running. Objects whose next use is this stage are not
    /// spilled.
    pub fn set_tick(&mut self, tick: StageTick) {
        self.tick = tick;
    }

    /// The stage now running.
    pub fn tick(&self) -> StageTick {
        self.tick
    }

    /// Records when an object is next needed (from fem-plan's graph).
    pub fn hint_next_use(&mut self, id: ObjectId, tick: Option<StageTick>) {
        if let Some(e) = self.table.get_mut(&id) {
            e.next_use = tick;
        }
    }

    /// An optional memory hint for an owner (D-066: hints are optional;
    /// going far above one gives a warning).
    pub fn set_hint(&mut self, owner: Owner, bytes: u64) {
        self.hints.insert(owner, bytes);
    }

    // ------------------------------------------------------------- objects

    /// Takes an object into the store. Identical content (same hash) is
    /// stored once: the second `put` returns the first id and counts one
    /// more reference.
    pub fn put(&mut self, obj: PxfObject, owner: Owner) -> Result<ObjectId> {
        let hash = obj.content_hash();
        self.uses += 1;
        if let Some(&id) = self.by_hash.get(&hash) {
            let e = self.table.get_mut(&id).expect("by_hash and table agree");
            e.used = self.uses;
            e.refs += 1;
            return Ok(id);
        }
        let bytes = obj.nbytes() as u64;
        let id = ObjectId(self.next_object);
        self.next_object += 1;
        self.table.insert(
            id,
            Entry {
                obj: Some(Arc::new(obj)),
                residence: Residence::Ram,
                bytes,
                hash,
                next_use: None,
                used: self.uses,
                owner: owner.clone(),
                refs: 1,
                pinned: false,
            },
        );
        self.by_hash.insert(hash, id);
        self.after_alloc(&owner, bytes);
        tracing::debug!(target: "store.put", id = id.0, bytes, %owner);
        Ok(id)
    }

    /// The object, mapped back from its spill file if it was spilled.
    pub fn get(&mut self, _ctx: &TaskCtx, id: ObjectId) -> Result<Arc<PxfObject>> {
        let alloc = &self.alloc;
        let e = self.table.get_mut(&id).ok_or(StoreError::NotFound(id))?;
        self.uses += 1;
        e.used = self.uses;
        if let Some(obj) = &e.obj {
            return Ok(obj.clone());
        }
        let path = e
            .residence
            .path()
            .expect("not in RAM means on disk")
            .clone();
        let obj = Arc::new(bin::map(&path, alloc)?);
        debug_assert_eq!(obj.content_hash(), e.hash, "reload keeps the content hash");
        tracing::debug!(target: "store.reload", id = id.0, path = %path.display());
        e.obj = Some(obj.clone());
        e.residence = Residence::Both { path };
        Ok(obj)
    }

    /// The content hash of an object.
    pub fn hash_of(&self, id: ObjectId) -> Result<Hash256> {
        self.table
            .get(&id)
            .map(|e| e.hash)
            .ok_or(StoreError::NotFound(id))
    }

    /// Where an object is and how big it is.
    pub fn info(&self, id: ObjectId) -> Option<EntryInfo> {
        self.table.get(&id).map(|e| EntryInfo {
            residence: e.residence.clone(),
            bytes: e.bytes,
            hash: e.hash,
            owner: e.owner.clone(),
            refs: e.refs,
        })
    }

    /// Ids of every object, in id order.
    pub fn ids(&self) -> Vec<ObjectId> {
        self.table.keys().copied().collect()
    }

    /// The owner no longer needs the object. When the last reference goes,
    /// the entry and its spill file are removed; the memory itself is freed
    /// when the last `Arc` held anywhere is dropped (D-064).
    pub fn drop_ref(&mut self, id: ObjectId) -> Result<()> {
        let e = self.table.get_mut(&id).ok_or(StoreError::NotFound(id))?;
        e.refs -= 1;
        if e.refs == 0 {
            let e = self.table.remove(&id).expect("present");
            self.by_hash.remove(&e.hash);
            if let Some(p) = e.residence.path() {
                let _ = std::fs::remove_file(p);
            }
        }
        Ok(())
    }

    /// Keeps an object in RAM until [`Store::unpin`].
    pub fn pin(&mut self, id: ObjectId) -> Result<()> {
        self.table
            .get_mut(&id)
            .map(|e| e.pinned = true)
            .ok_or(StoreError::NotFound(id))
    }

    /// Lets a pinned object be spilled again.
    pub fn unpin(&mut self, id: ObjectId) -> Result<()> {
        self.table
            .get_mut(&id)
            .map(|e| e.pinned = false)
            .ok_or(StoreError::NotFound(id))
    }

    // ---------------------------------------------------------- allocation

    /// Allocates a segment for `owner`, spilling first if it would pass the
    /// limit.
    pub fn alloc(&mut self, ctx: &TaskCtx, spec: SegmentSpec, owner: &Owner) -> Result<Segment> {
        let bytes = spec.bytes as u64;
        self.make_room(ctx, bytes)?;
        let seg = self.alloc.alloc(spec)?;
        self.after_alloc(owner, bytes);
        Ok(seg)
    }

    /// Allocates against a reservation: the reserved bytes are claimed
    /// first, so the allocation only needs room for what was not reserved.
    pub fn alloc_reserved(
        &mut self,
        ctx: &TaskCtx,
        spec: SegmentSpec,
        r: &mut Reservation,
    ) -> Result<Segment> {
        let bytes = spec.bytes as u64;
        let claimed = r.claim(bytes);
        if let Err(e) = self.make_room(ctx, bytes) {
            // Nothing was allocated: the promise stands as before.
            r.unclaim(claimed);
            return Err(e);
        }
        let seg = match self.alloc.alloc(spec) {
            Ok(s) => s,
            Err(e) => {
                r.unclaim(claimed);
                return Err(e.into());
            }
        };
        let owner = r.owner().clone();
        self.after_alloc(&owner, bytes);
        Ok(seg)
    }

    /// Spills unleased objects (furthest next use first), then the oldest
    /// history chunks, until the run is below [`Budget::spill_at`] with
    /// `bytes` more. Fails with `store.over_budget` and the biggest holders
    /// when even that does not keep it under the limit.
    pub fn make_room(&mut self, ctx: &TaskCtx, bytes: u64) -> Result<()> {
        let need = self.budget.excess(bytes);
        if need == 0 {
            return Ok(());
        }
        let picked = self.pick_spill(need);
        if !picked.is_empty() {
            self.spill_objects(ctx, &picked)?;
        }
        if self.budget.excess(bytes) > 0 {
            self.spill_history_chunks(bytes)?;
        }
        if !self.budget.fits(bytes) {
            return Err(StoreError::OverBudget {
                need: bytes,
                free: self.budget.free(),
                limit: self.budget.limit(),
                holders: self.holders_text(),
            });
        }
        Ok(())
    }

    /// Spills every object that can be spilled now, whatever the budget.
    /// For tests and for `--mem` experiments.
    pub fn spill_all(&mut self, ctx: &TaskCtx) -> Result<usize> {
        let picked = self.pick_spill(u64::MAX);
        let n = picked.len();
        self.spill_objects(ctx, &picked)?;
        Ok(n)
    }

    /// Bytes an object would free if spilled now, or `None` if it cannot be
    /// spilled: someone else holds it or one of its segments (an open lease
    /// holds a segment), it is pinned, or it is needed by the current stage.
    fn freeable(&self, e: &Entry) -> Option<u64> {
        let obj = e.obj.as_ref()?;
        if e.pinned || e.next_use == Some(self.tick) || Arc::strong_count(obj) != 1 {
            return None;
        }
        let mut segs: BTreeMap<SegmentId, (usize, usize, usize)> = BTreeMap::new();
        for a in obj.arrays().values() {
            let s = a.segment();
            let slot = segs.entry(s.id()).or_insert((0, s.ref_count(), s.len()));
            slot.0 += 1;
        }
        let mut freed = 0u64;
        for (_, (held_here, refs, len)) in segs {
            if refs != held_here {
                return None;
            }
            freed += len as u64;
        }
        Some(freed)
    }

    /// The spill choice: depends only on the plan's hints and the sizes,
    /// never on timing (D-054). No next use first, then furthest next use,
    /// then lower id.
    fn pick_spill(&self, need: u64) -> Vec<ObjectId> {
        let mut cands: Vec<(u8, std::cmp::Reverse<StageTick>, u64, ObjectId, u64)> = self
            .table
            .iter()
            .filter_map(|(id, e)| {
                let f = self.freeable(e)?;
                // Without a known next use, the least recently used first.
                let (rank, tick, used) = match e.next_use {
                    None => (0, StageTick(u64::MAX), e.used),
                    Some(t) => (1, t, 0),
                };
                Some((rank, std::cmp::Reverse(tick), used, *id, f))
            })
            .collect();
        cands.sort();
        let mut got = 0u64;
        let mut out = Vec::new();
        for (_, _, _, id, f) in cands {
            if got >= need {
                break;
            }
            got = got.saturating_add(f);
            out.push(id);
        }
        out
    }

    fn spill_path(&self, hash: &Hash256) -> PathBuf {
        self.cfg.spill_dir.join(format!("{}.pxfb", hash.to_hex()))
    }

    fn spill_objects(&mut self, ctx: &TaskCtx, ids: &[ObjectId]) -> Result<()> {
        // Write the files in parallel, then drop the RAM copies in id order.
        let jobs: Vec<(ObjectId, Arc<PxfObject>, PathBuf, bool)> = ids
            .iter()
            .map(|id| {
                let e = &self.table[id];
                let path = self.spill_path(&e.hash);
                let exists = matches!(e.residence, Residence::Both { .. }) || path.exists();
                (*id, e.obj.clone().expect("in RAM"), path, exists)
            })
            .collect();
        let failed: Mutex<Option<StoreError>> = Mutex::new(None);
        ctx.par_for(jobs.len(), |r| {
            for (_, obj, path, exists) in &jobs[r] {
                if *exists {
                    continue;
                }
                if let Err(e) = bin::write(obj, path) {
                    let mut f = failed.lock().unwrap_or_else(|p| p.into_inner());
                    f.get_or_insert(StoreError::spill_io(path, e));
                }
            }
        });
        if let Some(e) = failed.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
        let mut total = 0u64;
        for (id, obj, path, _) in jobs {
            drop(obj);
            let e = self.table.get_mut(&id).expect("present");
            e.obj = None;
            e.residence = Residence::Disk { path };
            total += e.bytes;
            self.spills.push(id);
            tracing::debug!(target: "store.spill", id = id.0, bytes = e.bytes);
        }
        self.note_spill(total, ids.len());
        Ok(())
    }

    /// The objects spilled so far, in order; one that was read back and
    /// spilled again is there twice.
    pub fn spills(&self) -> &[ObjectId] {
        &self.spills
    }

    fn note_spill(&mut self, bytes: u64, count: usize) {
        tracing::info!(target: "store.spill", count, bytes, "spilled objects to disk");
        if !self.warned_spill {
            self.warned_spill = true;
            self.warnings.push(StoreWarning {
                code: warnings::STORE_SPILLING,
                owner: None,
                message: format!(
                    "objects are being spilled to disk ({count} objects, {bytes} bytes so far this time); that starts at {:.0}% of the budget of {} bytes",
                    SPILL_AT * 100.0,
                    self.budget.limit()
                ),
                hint: "raise --mem or `budget` in [memory] to keep everything in RAM; results do not change".into(),
            });
        }
    }

    /// Live bytes per owner (objects and histories), largest first.
    pub fn holders(&self) -> Vec<(Owner, u64)> {
        let mut by: BTreeMap<Owner, u64> = BTreeMap::new();
        for e in self.table.values() {
            if e.obj.is_some() {
                *by.entry(e.owner.clone()).or_default() += e.bytes;
            }
        }
        for h in self.histories.values() {
            *by.entry(h.owner.clone()).or_default() += h.ram_bytes();
        }
        for q in self.qp.values() {
            *by.entry(q.owner.clone()).or_default() += q.bytes();
        }
        let mut v: Vec<(Owner, u64)> = by.into_iter().filter(|(_, b)| *b > 0).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        v
    }

    fn holders_text(&self) -> String {
        let v = self.holders();
        if v.is_empty() {
            return "none".into();
        }
        v.iter()
            .take(5)
            .map(|(o, b)| format!("{o} {b} bytes"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    // ------------------------------------------------------------ warnings

    pub(crate) fn after_alloc(&mut self, owner: &Owner, bytes: u64) {
        let limit = self.budget.limit();
        if bytes.saturating_mul(4) > limit {
            self.warnings.push(StoreWarning {
                code: warnings::STORE_HIGH_USAGE,
                owner: Some(owner.clone()),
                message: format!(
                    "{owner} allocated {bytes} bytes at once, more than 25% of the {limit} byte budget"
                ),
                hint: "check the problem size, or raise --mem".into(),
            });
        }
        if self.budget.above_warning() {
            if !self.warned_high {
                self.warned_high = true;
                self.warnings.push(StoreWarning {
                    code: warnings::STORE_HIGH_USAGE,
                    owner: None,
                    message: format!(
                        "memory use {} bytes is above {:.0}% of the {limit} byte budget; biggest holders: {}",
                        self.budget.used(),
                        self.budget.warn_at() * 100.0,
                        self.holders_text()
                    ),
                    hint: "what could be moved to disk is there already; a run that passes its budget is stopped".into(),
                });
            }
        } else {
            self.warned_high = false;
        }
        if let Some(&hint) = self.hints.get(owner) {
            let have = self.owner_bytes(owner);
            if have > hint.saturating_mul(2) && !self.hint_warned.contains(owner) {
                self.hint_warned.push(owner.clone());
                self.warnings.push(StoreWarning {
                    code: warnings::STORE_HIGH_USAGE,
                    owner: Some(owner.clone()),
                    message: format!(
                        "{owner} holds {have} bytes, more than twice its memory hint of {hint} bytes"
                    ),
                    hint: "update the module's memory hint, or look for a leak".into(),
                });
            }
        }
    }

    fn owner_bytes(&self, owner: &Owner) -> u64 {
        let objects: u64 = self
            .table
            .values()
            .filter(|e| &e.owner == owner)
            .map(|e| e.bytes)
            .sum();
        let hist: u64 = self
            .histories
            .values()
            .filter(|h| &h.owner == owner)
            .map(|h| h.total_bytes())
            .sum();
        let qp: u64 = self
            .qp
            .values()
            .filter(|q| &q.owner == owner)
            .map(|q| q.bytes())
            .sum();
        objects + hist + qp
    }

    /// Called by fem-plan at the end of each loop iteration (time step or
    /// nonlinear iteration). A module whose bytes grew [`GROWING`]
    /// iterations in a row gets one "growing like a leak" warning. What it
    /// reserved up front (a history with a capacity) does not count, nor
    /// what the kernel keeps itself.
    pub fn end_iteration(&mut self) {
        let mut owners: Vec<Owner> = self.table.values().map(|e| e.owner.clone()).collect();
        owners.extend(self.histories.values().map(|h| h.owner.clone()));
        owners.retain(|o| matches!(o, Owner::Module(_)));
        owners.sort();
        owners.dedup();
        for o in owners {
            let reserved = self.histories.values();
            let reserved = reserved.filter(|h| h.owner == o && h.cap.is_some());
            let reserved: u64 = reserved.map(|h| h.ram_bytes()).sum();
            let now = self.owner_bytes(&o).saturating_sub(reserved);
            let slot = self.growth.entry(o.clone()).or_insert((now, 0, false));
            if now > slot.0 {
                slot.1 += 1;
            } else {
                slot.1 = 0;
            }
            slot.0 = now;
            if slot.1 >= GROWING && !slot.2 {
                slot.2 = true;
                self.warnings.push(StoreWarning {
                    code: warnings::STORE_HIGH_USAGE,
                    owner: Some(o.clone()),
                    message: format!(
                        "{o} grew in each of the last {GROWING} iterations and now holds {now} bytes"
                    ),
                    hint: "this looks like a leak: release objects or history entries no longer needed, or open the history with a capacity".into(),
                });
            }
        }
    }

    /// Takes the warnings collected so far.
    pub fn take_warnings(&mut self) -> Vec<StoreWarning> {
        std::mem::take(&mut self.warnings)
    }

    pub(crate) fn chunk_serial(&mut self) -> u64 {
        let s = self.next_chunk;
        self.next_chunk += 1;
        s
    }
}
