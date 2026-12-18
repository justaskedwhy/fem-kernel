//! The lease state word and the guards that hand out slices.
//!
//! Each segment has one 64-bit atomic word (D-064):
//!
//! ```text
//! bit 63      writer present
//! bit 62      sealed
//! bits 0..62  number of readers
//! ```
//!
//! `try_read` and `try_write` change it with a single compare-and-swap, so no
//! lock is ever taken (D-058), and they never wait.

#[cfg(loom)]
use loom::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(loom))]
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::Pod;
use fem_ids::LeaseId;

use crate::ShmError;
use crate::registry::LeaseMode;
use crate::segment::Segment;

pub(crate) const WRITER: u64 = 1 << 63;
pub(crate) const SEALED: u64 = 1 << 62;
pub(crate) const READERS: u64 = SEALED - 1;

/// The per-segment lease state word. Contains no unsafe code; the guards
/// below rely on its invariants:
///
/// - never a writer together with readers, never two writers;
/// - once sealed, never a writer again.
#[derive(Debug)]
pub(crate) struct LeaseState(AtomicU64);

impl LeaseState {
    pub fn new(sealed: bool) -> LeaseState {
        LeaseState(AtomicU64::new(if sealed { SEALED } else { 0 }))
    }

    /// Adds a reader unless a writer is present.
    pub fn acquire_read(&self) -> bool {
        let mut cur = self.0.load(Ordering::Acquire);
        loop {
            if cur & WRITER != 0 || cur & READERS == READERS {
                return false;
            }
            match self
                .0
                .compare_exchange(cur, cur + 1, Ordering::Acquire, Ordering::Acquire)
            {
                Ok(_) => return true,
                Err(now) => cur = now,
            }
        }
    }

    pub fn release_read(&self) {
        let before = self.0.fetch_sub(1, Ordering::Release);
        debug_assert!(before & READERS != 0, "release_read without a reader");
    }

    /// Becomes the writer if nobody holds the segment and it is not sealed.
    pub fn acquire_write(&self) -> bool {
        self.0
            .compare_exchange(0, WRITER, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }

    pub fn release_write(&self) {
        let before = self.0.fetch_and(!WRITER, Ordering::Release);
        debug_assert!(before & WRITER != 0, "release_write without a writer");
    }

    /// Sets the sealed bit unless a writer is present.
    pub fn seal(&self) -> Result<(), ShmError> {
        let mut cur = self.0.load(Ordering::Acquire);
        loop {
            if cur & WRITER != 0 {
                return Err(ShmError::Busy);
            }
            match self
                .0
                .compare_exchange(cur, cur | SEALED, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Ok(()),
                Err(now) => cur = now,
            }
        }
    }

    pub fn is_sealed(&self) -> bool {
        self.0.load(Ordering::Acquire) & SEALED != 0
    }

    #[cfg(loom)]
    pub fn load(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }
}

/// Shared read access to a segment. Many may exist at once; none while a
/// [`WriteGuard`] exists. Dropping it ends the read lease.
#[derive(Debug)]
pub struct ReadGuard {
    seg: Segment,
    reg_key: u64,
}

/// Exclusive write access to a segment. Dropping it ends the write lease.
#[derive(Debug)]
pub struct WriteGuard {
    seg: Segment,
    reg_key: u64,
}

impl ReadGuard {
    pub(crate) fn try_new(seg: &Segment, holder: Option<LeaseId>) -> Option<ReadGuard> {
        if !seg.inner().state.acquire_read() {
            return None;
        }
        let reg_key = seg.register(holder, LeaseMode::Read);
        Some(ReadGuard {
            seg: seg.clone(),
            reg_key,
        })
    }

    /// The whole segment as a slice of `T`. Errors if the length is not a
    /// multiple of `size_of::<T>()`.
    pub fn as_slice<T: Pod>(&self) -> Result<&[T], ShmError> {
        let size = elem::<T>().max(1);
        if self.seg.len() % size != 0 {
            return Err(ShmError::BadView {
                len: self.seg.len(),
                elem: elem::<T>(),
            });
        }
        self.window(0, self.seg.len() / size)
    }

    /// `count` elements of `T` starting `byte_offset` bytes into the segment.
    /// Errors if the window leaves the segment or is misaligned for `T`.
    pub fn window<T: Pod>(&self, byte_offset: usize, count: usize) -> Result<&[T], ShmError> {
        let (ptr, n) = self.seg.view::<T>(byte_offset, count)?;
        // SAFETY: `view` checked that `byte_offset .. byte_offset + count *
        // size_of::<T>()` lies inside the segment and is aligned for `T`. The
        // memory is initialized (zero-filled at allocation) and any bit
        // pattern is a valid `T` because `T: Pod`. A read lease is held for
        // the lifetime of `&self`, so no writer can exist (lease word
        // invariant), and the segment memory lives while `self.seg` holds a
        // reference.
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const T, n) })
    }

    /// The bytes of the whole segment.
    pub fn bytes(&self) -> &[u8] {
        self.window::<u8>(0, self.seg.len())
            .expect("a byte view always fits")
    }

    /// The segment this guard reads.
    pub fn segment(&self) -> &Segment {
        &self.seg
    }
}

impl Drop for ReadGuard {
    fn drop(&mut self) {
        self.seg.unregister(self.reg_key);
        self.seg.inner().state.release_read();
    }
}

impl WriteGuard {
    pub(crate) fn try_new(seg: &Segment, holder: Option<LeaseId>) -> Option<WriteGuard> {
        if !seg.writable_mapping() || !seg.inner().state.acquire_write() {
            return None;
        }
        let reg_key = seg.register(holder, LeaseMode::Write);
        Some(WriteGuard {
            seg: seg.clone(),
            reg_key,
        })
    }

    /// The whole segment as a mutable slice of `T`.
    pub fn as_mut_slice<T: Pod>(&mut self) -> Result<&mut [T], ShmError> {
        let size = elem::<T>().max(1);
        if self.seg.len() % size != 0 {
            return Err(ShmError::BadView {
                len: self.seg.len(),
                elem: elem::<T>(),
            });
        }
        let len = self.seg.len() / size;
        self.window_mut(0, len)
    }

    /// `count` elements of `T` starting `byte_offset` bytes in, writable.
    pub fn window_mut<T: Pod>(
        &mut self,
        byte_offset: usize,
        count: usize,
    ) -> Result<&mut [T], ShmError> {
        let (ptr, n) = self.seg.view::<T>(byte_offset, count)?;
        // SAFETY: bounds and alignment checked by `view`; memory initialized;
        // `T: Pod` accepts any bit pattern. This guard is the only writer and
        // no reader exists (lease word invariant), and `&mut self` makes this
        // slice the only one handed out by this guard at a time, so no other
        // reference aliases it. The mapping is writable (checked in
        // `try_new`), and the memory lives while `self.seg` holds a reference.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr as *mut T, n) })
    }

    /// The bytes of the whole segment, writable.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let len = self.seg.len();
        self.window_mut::<u8>(0, len)
            .expect("a byte view always fits")
    }

    /// The segment this guard writes.
    pub fn segment(&self) -> &Segment {
        &self.seg
    }
}

impl Drop for WriteGuard {
    fn drop(&mut self) {
        self.seg.unregister(self.reg_key);
        self.seg.inner().state.release_write();
    }
}

fn elem<T>() -> usize {
    std::mem::size_of::<T>()
}

#[cfg(loom)]
mod loom_tests {
    //! Model tests: every interleaving of readers, writers and seal keeps
    //! the invariants. Run with `RUSTFLAGS="--cfg loom" cargo test -p
    //! fem-shm --release --lib loom`.
    use super::*;
    use loom::sync::Arc;
    use loom::sync::atomic::AtomicUsize;

    #[test]
    fn loom_never_writer_with_readers() {
        loom::model(|| {
            let s = Arc::new(LeaseState::new(false));
            let inside = Arc::new(AtomicUsize::new(0)); // readers + 100 * writers
            let threads: Vec<_> = (0..3)
                .map(|i| {
                    let (s, inside) = (s.clone(), inside.clone());
                    loom::thread::spawn(move || {
                        if i == 0 {
                            if s.acquire_write() {
                                let before = inside.fetch_add(100, Ordering::SeqCst);
                                assert_eq!(before, 0, "writer entered while others held it");
                                inside.fetch_sub(100, Ordering::SeqCst);
                                s.release_write();
                            }
                        } else if s.acquire_read() {
                            let before = inside.fetch_add(1, Ordering::SeqCst);
                            assert!(before < 100, "reader entered while a writer held it");
                            inside.fetch_sub(1, Ordering::SeqCst);
                            s.release_read();
                        }
                    })
                })
                .collect();
            for t in threads {
                t.join().unwrap();
            }
            assert_eq!(s.load() & (WRITER | READERS), 0);
        });
    }

    #[test]
    fn loom_sealed_never_grants_write() {
        loom::model(|| {
            let s = Arc::new(LeaseState::new(false));
            let s2 = s.clone();
            let sealer = loom::thread::spawn(move || s2.seal().is_ok());
            let wrote = s.acquire_write();
            if wrote {
                s.release_write();
            }
            let sealed = sealer.join().unwrap();
            if sealed {
                assert!(s.is_sealed());
                assert!(!s.acquire_write(), "write granted after seal");
            }
        });
    }

    #[test]
    fn loom_two_writers_never() {
        loom::model(|| {
            let s = Arc::new(LeaseState::new(false));
            let count = Arc::new(AtomicUsize::new(0));
            let ts: Vec<_> = (0..2)
                .map(|_| {
                    let (s, count) = (s.clone(), count.clone());
                    loom::thread::spawn(move || {
                        if s.acquire_write() {
                            assert_eq!(count.fetch_add(1, Ordering::SeqCst), 0);
                            count.fetch_sub(1, Ordering::SeqCst);
                            s.release_write();
                        }
                    })
                })
                .collect();
            for t in ts {
                t.join().unwrap();
            }
        });
    }
}
