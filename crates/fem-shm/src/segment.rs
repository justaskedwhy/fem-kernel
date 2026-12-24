//! Segment: reference-counted memory with a lease state word.

use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use bytemuck::Pod;
use fem_ids::{LeaseId, SegmentId};

use crate::lease::{LeaseState, ReadGuard, WriteGuard};
use crate::registry::{LeaseMode, LeaseRecord, Registry};
use crate::{ALIGN, BackingKind, ReleaseHook, ShmError, os};

/// How the bytes were obtained, so they are freed the same way.
#[derive(Debug)]
pub(crate) enum Memory {
    /// Zero bytes: nothing to free.
    Empty,
    /// From the Rust allocator with 64-byte alignment.
    Heap { ptr: NonNull<u8>, len: usize },
    /// From mmap (anonymous, shared or file).
    Mapped {
        ptr: NonNull<u8>,
        len: usize,
        /// Bytes mapped: more than `len` with reserved huge pages, which
        /// come whole.
        mapped: usize,
        /// The shared-memory or file descriptor, kept for sharing and sealing.
        /// On macOS the shm_open name is unlinked right after creation, so
        /// this descriptor is the only way to the memory (LLD fem-transport).
        fd: Option<OwnedFd>,
    },
    /// A shared segment of zero bytes: a descriptor but no mapping.
    EmptyShared { fd: OwnedFd },
}

impl Memory {
    /// Bytes held by this memory (zero for the empty kinds).
    pub(crate) fn len(&self) -> usize {
        match self {
            Memory::Heap { len, .. } | Memory::Mapped { len, .. } => *len,
            Memory::Empty | Memory::EmptyShared { .. } => 0,
        }
    }

    fn ptr(&self) -> *mut u8 {
        match self {
            Memory::Heap { ptr, .. } | Memory::Mapped { ptr, .. } => ptr.as_ptr(),
            // A dangling but 64-byte aligned pointer: valid for slices of
            // length zero of any Pod type.
            Memory::Empty | Memory::EmptyShared { .. } => std::ptr::without_provenance_mut(ALIGN),
        }
    }

    pub(crate) fn fd(&self) -> Option<BorrowedFd<'_>> {
        match self {
            Memory::Mapped { fd: Some(fd), .. } | Memory::EmptyShared { fd, .. } => {
                Some(fd.as_fd())
            }
            _ => None,
        }
    }
}

pub(crate) struct SegmentInner {
    id: SegmentId,
    len: usize,
    kind: BackingKind,
    mem: Memory,
    /// False for read-only file mappings: never hand out a write guard.
    writable: bool,
    pub(crate) state: LeaseState,
    os_sealed: AtomicBool,
    hook: Arc<dyn ReleaseHook>,
    registry: Arc<Registry>,
    share_name: Option<String>,
}

// SAFETY: `SegmentInner` owns its memory exclusively (the raw pointer in
// `mem` is never shared outside a guard). All access to the bytes goes
// through `ReadGuard` / `WriteGuard`, whose creation is serialized by the
// atomic lease state word, so moving or sharing the handle between threads
// cannot create a data race.
unsafe impl Send for SegmentInner {}
// SAFETY: see `Send` above; `&SegmentInner` only exposes atomics and
// immutable fields, and byte access requires a guard.
unsafe impl Sync for SegmentInner {}

impl std::fmt::Debug for SegmentInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Segment")
            .field("id", &self.id)
            .field("len", &self.len)
            .field("backing", &self.kind)
            .field("sealed", &self.state.is_sealed())
            .finish()
    }
}

impl Drop for SegmentInner {
    fn drop(&mut self) {
        let mem = std::mem::replace(&mut self.mem, Memory::Empty);
        os::free(mem);
        // Exactly once: `Drop` of the last `Arc` runs once.
        self.hook.released(self.id, self.len, self.kind);
        tracing::trace!(target: "shm.release", id = self.id.0, bytes = self.len);
    }
}

/// A reference-counted block of memory. `clone()` adds a reference; it never
/// copies the bytes. The memory is freed when the last reference (including
/// the ones inside guards) is dropped.
#[derive(Clone, Debug)]
pub struct Segment(Arc<SegmentInner>);

/// What another process needs to map the same memory (D-081: the
/// descriptor itself travels over the module's socket with SCM_RIGHTS; the
/// name is the fallback and is what tests use).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareHandle {
    /// A path to the kernel's descriptor: `/proc/<pid>/fd/<n>` on Linux,
    /// `/dev/fd/<n>` on macOS (valid in this process and in a child that
    /// inherits the descriptor; modules get the descriptor itself over
    /// SCM_RIGHTS, D-081). There is no global name: on macOS the shm_open
    /// name is unlinked as soon as the segment exists.
    pub name: String,
    /// Size in bytes.
    pub len: usize,
    /// True once the segment is sealed (read-only for everyone).
    pub sealed: bool,
}

/// Knows whether a [`Segment`] still exists without keeping it alive.
#[derive(Clone, Debug)]
pub struct WeakSegment(std::sync::Weak<SegmentInner>);

impl WeakSegment {
    /// Whether any handle to the segment is left.
    pub fn is_alive(&self) -> bool {
        self.0.strong_count() > 0
    }
}

impl Segment {
    pub(crate) fn new(
        id: SegmentId,
        mem: Memory,
        kind: BackingKind,
        read_only: bool,
        hook: Arc<dyn ReleaseHook>,
        registry: Arc<Registry>,
    ) -> Segment {
        let len = mem.len();
        debug_assert_eq!(
            mem.ptr() as usize % ALIGN,
            0,
            "segments are 64-byte aligned"
        );
        let share_name = match kind {
            BackingKind::Shared => os::share_name(&mem),
            _ => None,
        };
        Segment(Arc::new(SegmentInner {
            id,
            len,
            kind,
            mem,
            writable: !read_only,
            state: LeaseState::new(read_only),
            os_sealed: AtomicBool::new(false),
            hook,
            registry,
            share_name,
        }))
    }

    pub(crate) fn inner(&self) -> &SegmentInner {
        &self.0
    }

    /// The segment's id.
    pub fn id(&self) -> SegmentId {
        self.0.id
    }

    /// Size in bytes.
    pub fn len(&self) -> usize {
        self.0.len
    }

    /// True for a segment of zero bytes.
    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }

    /// Heap, shared or file.
    pub fn backing(&self) -> BackingKind {
        self.0.kind
    }

    /// Number of live references (handles plus guards), for diagnostics.
    pub fn ref_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    /// A handle that does not keep the segment alive.
    pub fn downgrade(&self) -> WeakSegment {
        WeakSegment(Arc::downgrade(&self.0))
    }

    /// What a T1 module needs to map this memory. `None` for heap segments,
    /// which never leave the kernel process.
    pub fn share_handle(&self) -> Option<ShareHandle> {
        let name = match self.0.kind {
            BackingKind::Heap => return None,
            BackingKind::Shared => self.0.share_name.clone()?,
            BackingKind::File => os::fd_path(self.0.mem.fd()?)?,
        };
        Some(ShareHandle {
            name,
            len: self.0.len,
            sealed: self.is_sealed(),
        })
    }

    /// The descriptor to pass to a module with SCM_RIGHTS (fem-transport).
    /// `None` for heap segments.
    pub fn share_fd(&self) -> Option<BorrowedFd<'_>> {
        match self.0.kind {
            BackingKind::Heap => None,
            _ => self.0.mem.fd(),
        }
    }

    /// Forbids further writes (D-065): no write guard is ever granted again.
    ///
    /// For a shared segment on Linux the memfd is also sealed, so no module
    /// process can map it writable. Where OS seals are not available (macOS,
    /// old Linux) the segment is still sealed for the kernel and this
    /// returns [`ShmError::SealUnsupported`], so fem-store can fall back to
    /// a hash check in strict mode. Errors with [`ShmError::Busy`] while a
    /// writer holds the segment.
    pub fn seal(&self) -> Result<(), ShmError> {
        self.0.state.seal()?;
        if self.0.kind != BackingKind::Shared || self.0.os_sealed.load(Ordering::Acquire) {
            return Ok(());
        }
        let Some(fd) = self.0.mem.fd() else {
            return Ok(());
        };
        os::seal(fd)?;
        self.0.os_sealed.store(true, Ordering::Release);
        Ok(())
    }

    /// True once sealed (or for a read-only file mapping).
    pub fn is_sealed(&self) -> bool {
        self.0.state.is_sealed()
    }

    /// True once the operating system enforces the seal for other processes.
    pub fn is_os_sealed(&self) -> bool {
        self.0.os_sealed.load(Ordering::Acquire)
    }

    /// A read guard, or `None` if a writer holds the segment. Never waits.
    pub fn try_read(&self) -> Option<ReadGuard> {
        ReadGuard::try_new(self, None)
    }

    /// A write guard, or `None` if anyone holds the segment or it is sealed.
    /// Never waits.
    pub fn try_write(&self) -> Option<WriteGuard> {
        WriteGuard::try_new(self, None)
    }

    /// Like [`Segment::try_read`], recording the arbiter's lease id in the
    /// diagnostic registry.
    pub fn try_read_as(&self, lease: LeaseId) -> Option<ReadGuard> {
        ReadGuard::try_new(self, Some(lease))
    }

    /// Like [`Segment::try_write`], recording the arbiter's lease id.
    pub fn try_write_as(&self, lease: LeaseId) -> Option<WriteGuard> {
        WriteGuard::try_new(self, Some(lease))
    }

    pub(crate) fn writable_mapping(&self) -> bool {
        self.0.writable
    }

    pub(crate) fn register(&self, holder: Option<LeaseId>, mode: LeaseMode) -> u64 {
        self.0.registry.insert(LeaseRecord {
            segment: self.0.id,
            holder,
            mode,
            since: Instant::now(),
        })
    }

    pub(crate) fn unregister(&self, key: u64) {
        self.0.registry.remove(key);
    }

    /// Checks a window of `count` elements of `T` at `byte_offset` and
    /// returns its start pointer and element count.
    pub(crate) fn view<T: Pod>(
        &self,
        byte_offset: usize,
        count: usize,
    ) -> Result<(*mut u8, usize), ShmError> {
        let size = std::mem::size_of::<T>();
        let bad = || ShmError::BadView {
            len: count.saturating_mul(size),
            elem: size,
        };
        let bytes = count.checked_mul(size).ok_or_else(bad)?;
        let end = byte_offset.checked_add(bytes).ok_or_else(bad)?;
        if end > self.0.len && bytes > 0 || byte_offset > self.0.len {
            return Err(bad());
        }
        // `wrapping_add` keeps provenance and never dereferences; the bounds
        // check above keeps the result inside the allocation (or at its end).
        let ptr = self
            .0
            .mem
            .ptr()
            .wrapping_add(if bytes == 0 { 0 } else { byte_offset });
        if ptr as usize % std::mem::align_of::<T>() != 0 {
            return Err(bad());
        }
        Ok((ptr, count))
    }
}
