//! The allocator: the only way memory is created (only fem-store calls it).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fem_ids::{IdGen, SegmentId};

use crate::registry::Registry;
use crate::segment::Segment;
use crate::{ShmError, os};

/// Segment ids of the whole process, not of one allocator: a segment is
/// named by its id in `shm://` references, and one object (or call) may hold
/// segments of several allocators.
static SEGMENT_IDS: IdGen<SegmentId> = IdGen::new();

/// Where a segment's bytes live.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Backing {
    /// Private process memory. Fastest; never shared with a module process.
    Heap,
    /// Shared memory a T1 module can map (memfd on Linux, shm_open on macOS,
    /// D-074).
    Shared,
    /// A memory-mapped file (spill, inputs).
    File {
        /// The file.
        path: PathBuf,
        /// Map for writing as well as reading.
        writable: bool,
    },
}

/// [`Backing`] without its data, as reported to the release hook.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BackingKind {
    /// Private process memory.
    Heap,
    /// Shared memory.
    Shared,
    /// A mapped file.
    File,
}

/// What to allocate. Alignment is always 64 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentSpec {
    /// Size in bytes.
    pub bytes: usize,
    /// Where it lives. `File` here means "map this file" (see
    /// [`Allocator::map_file`]).
    pub backing: Backing,
}

/// Implemented by fem-store (D-064): told exactly once per segment when its
/// memory is gone, with the right byte count.
pub trait ReleaseHook: Send + Sync {
    /// The segment's memory was released.
    fn released(&self, id: SegmentId, bytes: usize, backing: BackingKind);

    /// A segment was created (or a file mapped). Called once per segment,
    /// before it is handed out, so the budget can count bytes in as well as
    /// out (added in M2 for fem-store; the default does nothing).
    fn allocated(&self, _id: SegmentId, _bytes: usize, _backing: BackingKind) {}
}

/// A hook that does nothing, for tests and tools.
#[derive(Copy, Clone, Debug, Default)]
pub struct NoopHook;

impl ReleaseHook for NoopHook {
    fn released(&self, _: SegmentId, _: usize, _: BackingKind) {}
}

/// Huge pages for large segments (D-074). Off by default; Linux only,
/// with a quiet fallback to normal pages.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum HugePages {
    /// Normal pages (default).
    #[default]
    Off,
    /// Ask the kernel for transparent huge pages (madvise).
    Transparent,
    /// Use reserved huge pages (MAP_HUGETLB) on the heap, falling back to
    /// normal pages; for shared segments the same as `Transparent`.
    Reserved,
}

/// Creates segments. Holds the release hook, the segment id counter and the
/// diagnostic lease registry.
#[derive(Clone)]
pub struct Allocator {
    hook: Arc<dyn ReleaseHook>,
    registry: Arc<Registry>,
    huge_pages: HugePages,
    huge_pages_min: usize,
    shared: bool,
}

impl std::fmt::Debug for Allocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Allocator")
            .field("segments_issued", &SEGMENT_IDS.issued())
            .field("huge_pages", &self.huge_pages)
            .finish_non_exhaustive()
    }
}

/// Default size from which huge pages are used (D-074): 32 MiB.
pub const HUGE_PAGES_MIN: usize = 32 << 20;

impl Allocator {
    /// An allocator that reports every release to `hook`.
    pub fn new(hook: Arc<dyn ReleaseHook>) -> Allocator {
        Allocator {
            hook,
            registry: Arc::new(Registry::default()),
            huge_pages: HugePages::Off,
            huge_pages_min: HUGE_PAGES_MIN,
            shared: false,
        }
    }

    /// The same allocator for objects whose reader is a process (`shared`)
    /// or not: where builders put arrays when they are not told (D-055).
    pub fn placed(&self, shared: bool) -> Allocator {
        Allocator {
            shared,
            ..self.clone()
        }
    }

    /// Where arrays go when nobody says it.
    pub fn backing(&self) -> Backing {
        match self.shared {
            true => Backing::Shared,
            false => Backing::Heap,
        }
    }

    /// Turns huge pages on for heap and shared segments of at least `min_bytes`.
    pub fn with_huge_pages(mut self, mode: HugePages, min_bytes: usize) -> Allocator {
        self.huge_pages = mode;
        self.huge_pages_min = min_bytes;
        self
    }

    /// The huge-page mode and the smallest segment it is used for.
    pub fn huge_pages(&self) -> (HugePages, usize) {
        (self.huge_pages, self.huge_pages_min)
    }

    /// Allocates a zero-filled segment (L-17). `Backing::File` maps the file
    /// instead, like [`Allocator::map_file`].
    pub fn alloc(&self, spec: SegmentSpec) -> Result<Segment, ShmError> {
        let id = SEGMENT_IDS.next();
        let huge = match spec.bytes >= self.huge_pages_min {
            true => self.huge_pages,
            false => HugePages::Off,
        };
        let (mem, kind) = match &spec.backing {
            Backing::Heap => (os::heap(spec.bytes, huge)?, BackingKind::Heap),
            Backing::Shared => (os::shared(spec.bytes, id, huge)?, BackingKind::Shared),
            Backing::File { path, writable } => return self.map_file(path, *writable),
        };
        tracing::trace!(target: "shm.alloc", id = id.0, bytes = spec.bytes, ?kind);
        self.hook.allocated(id, mem.len(), kind);
        Ok(Segment::new(
            id,
            mem,
            kind,
            false,
            self.hook.clone(),
            self.registry.clone(),
        ))
    }

    /// Maps a file. A read-only mapping is sealed from the start: it never
    /// grants a write guard.
    pub fn map_file(&self, path: &Path, writable: bool) -> Result<Segment, ShmError> {
        let id = SEGMENT_IDS.next();
        let mem = os::map_file(path, writable)?;
        tracing::trace!(target: "shm.alloc", id = id.0, path = %path.display(), writable);
        self.hook.allocated(id, mem.len(), BackingKind::File);
        Ok(Segment::new(
            id,
            mem,
            BackingKind::File,
            !writable,
            self.hook.clone(),
            self.registry.clone(),
        ))
    }

    /// Every guard currently held, for diagnostics and the run report.
    pub fn leases(&self) -> Vec<crate::LeaseRecord> {
        self.registry.snapshot()
    }

    /// Maps a shared segment another process created, from its handle: what
    /// a module (or a test standing in for one) does. Read-only unless
    /// `writable`; a sealed segment refuses a writable mapping on Linux.
    pub fn open_shared(
        &self,
        handle: &crate::ShareHandle,
        writable: bool,
    ) -> Result<Segment, ShmError> {
        let id = SEGMENT_IDS.next();
        let mem = os::open_shared(handle, writable)?;
        self.hook.allocated(id, mem.len(), BackingKind::Shared);
        Ok(Segment::new(
            id,
            mem,
            BackingKind::Shared,
            !writable,
            self.hook.clone(),
            self.registry.clone(),
        ))
    }
}
