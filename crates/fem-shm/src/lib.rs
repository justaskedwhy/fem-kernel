//! `fem-shm` (layer L0): owns all of memory, as mechanism (D-068).
//!
//! Everything is a [`Segment`]: a block of bytes, 64-byte aligned and
//! zero-filled, behind a reference count. Cloning a `Segment` adds a
//! reference (no bytes are copied); the memory is freed when the last one
//! drops, and then the [`ReleaseHook`] is called exactly once, so fem-store
//! can credit its memory budget.
//!
//! To touch the bytes, take a guard from the segment's lease state word:
//! a [`ReadGuard`] (many at once) or a [`WriteGuard`] (exactly one, with no
//! readers). The guard hands out the slice of numbers, and Rust's lifetimes
//! make sure the slice cannot outlive the guard. This is where the
//! single-writer rule (D-058) becomes something the compiler enforces.
//! `try_read` and `try_write` never wait: when the answer is no they return
//! `None`, and the lease arbiter in fem-host or fem-exec decides whether to
//! queue the request (D-064, D-068).
//!
//! ```
//! use std::sync::Arc;
//! use fem_shm::{Allocator, Backing, NoopHook, SegmentSpec};
//!
//! let alloc = Allocator::new(Arc::new(NoopHook));
//! let seg = alloc.alloc(SegmentSpec { bytes: 8 * 4, backing: Backing::Heap }).unwrap();
//! {
//!     let mut w = seg.try_write().unwrap();        // the only writer
//!     w.as_mut_slice::<f64>().unwrap().copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
//!     assert!(seg.try_read().is_none());           // no readers while writing
//! }                                                // write guard dropped here
//! seg.seal().unwrap();                             // published: read-only from now on
//! assert!(seg.try_write().is_none());
//! let r = seg.try_read().unwrap();
//! assert_eq!(r.as_slice::<f64>().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
//! ```
//!
//! What this crate does not do: budgets, placement, ordering of waiting
//! requests, or giving meaning to the bytes beyond "plain old data". Those
//! belong to fem-store, fem-exec and the arbiters. Only fem-store calls the
//! [`Allocator`], so the budget sees every byte (C-3).
//!
//! This is one of the two crates allowed `unsafe` code (D-019). Every
//! `unsafe` block carries a `// SAFETY:` comment saying which invariant
//! makes it sound.

#![allow(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![cfg(unix)]

mod alloc;
mod footprint;
mod lease;
mod os;
mod registry;
mod segment;

pub use alloc::{Allocator, Backing, BackingKind, HugePages, NoopHook, ReleaseHook, SegmentSpec};
pub use footprint::{Footprint, footprint, free_space, trim_heap};
pub use lease::{ReadGuard, WriteGuard};
pub use registry::{LeaseArbiter, LeaseMode, LeaseRecord};
pub use segment::{Segment, ShareHandle, WeakSegment};

/// Re-exported so callers can name the element types a view accepts.
pub use bytemuck::Pod;

use fem_ids::{ErrorCode, codes};

/// Every segment is aligned to this many bytes.
pub const ALIGN: usize = 64;

/// Errors from fem-shm.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ShmError {
    /// A system call failed (mmap, memfd_create, shm_open, ...).
    #[error("{op} failed: {}", std::io::Error::from_raw_os_error(*errno))]
    Os {
        /// The operation.
        op: &'static str,
        /// The OS error number.
        errno: i32,
    },
    /// The operating system refused memory. The budget check happens
    /// earlier, in fem-store.
    #[error("out of memory allocating {bytes} bytes")]
    OutOfMemory {
        /// Bytes asked for.
        bytes: usize,
    },
    /// A view does not fit: the length is not a multiple of the element
    /// size, or a window lies outside its segment, or is misaligned.
    #[error("bad view: {len} bytes as elements of {elem} bytes")]
    BadView {
        /// Bytes in the view.
        len: usize,
        /// Element size.
        elem: usize,
    },
    /// OS-level sealing is not available (macOS, or an old Linux). The
    /// segment is still sealed for the kernel; fem-store falls back to a
    /// hash check in strict mode (D-065).
    #[error("memory seals are not available on this system")]
    SealUnsupported,
    /// Seal asked for while a writer holds the segment.
    #[error("cannot seal a segment while it is being written")]
    Busy,
    /// A file could not be mapped.
    #[error("could not map file {path}: {}", std::io::Error::from_raw_os_error(*errno))]
    FileMap {
        /// The file.
        path: String,
        /// The OS error number.
        errno: i32,
    },
}

impl ShmError {
    /// The catalog code.
    pub fn code(&self) -> ErrorCode {
        match self {
            ShmError::Os { .. } => codes::SHM_OS,
            ShmError::OutOfMemory { .. } => codes::SHM_OOM,
            ShmError::BadView { .. } => codes::SHM_BAD_VIEW,
            ShmError::SealUnsupported => codes::SHM_SEAL_UNSUPPORTED,
            ShmError::Busy => codes::SHM_BUSY,
            ShmError::FileMap { .. } => codes::SHM_FILE_MAP,
        }
    }

    /// The category, from the catalog.
    pub fn category(&self) -> fem_ids::Category {
        self.code().category().expect("shm codes have categories")
    }

    pub(crate) fn last_os(op: &'static str) -> ShmError {
        ShmError::Os {
            op,
            errno: std::io::Error::last_os_error().raw_os_error().unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests;
