//! System calls: heap allocation, memfd and seals (Linux), shm_open
//! (macOS), mmap of files (D-074). Every `unsafe` block here is a call into
//! the C library with arguments checked right before it.

use std::alloc::Layout;
use std::ffi::CString;
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::NonNull;

use fem_ids::SegmentId;

use crate::segment::Memory;
use crate::{ALIGN, HugePages, ShareHandle, ShmError};

// ---------------------------------------------------------------- heap

pub(crate) fn heap(bytes: usize, huge: HugePages) -> Result<Memory, ShmError> {
    if bytes == 0 {
        return Ok(Memory::Empty);
    }
    if huge != HugePages::Off && cfg!(target_os = "linux") {
        if let Some(mem) = huge_heap(bytes, huge) {
            return Ok(mem);
        }
    }
    let layout =
        Layout::from_size_align(bytes, ALIGN).map_err(|_| ShmError::OutOfMemory { bytes })?;
    // SAFETY: `layout` has a non-zero size (checked above) and a valid
    // power-of-two alignment. `alloc_zeroed` returns zero-filled memory
    // (L-17) or null, which is handled.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    let ptr = NonNull::new(ptr).ok_or(ShmError::OutOfMemory { bytes })?;
    Ok(Memory::Heap { ptr, len: bytes })
}

/// Anonymous mapping with huge pages; `None` falls back to the heap.
#[cfg(target_os = "linux")]
fn huge_heap(bytes: usize, huge: HugePages) -> Option<Memory> {
    let prot = libc::PROT_READ | libc::PROT_WRITE;
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
    let try_map = |len: usize, extra: libc::c_int| {
        // SAFETY: an anonymous private mapping of `len > 0` bytes at an
        // address the kernel picks; no file descriptor involved. The result
        // is checked against MAP_FAILED.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, prot, flags | extra, -1, 0) };
        (p != libc::MAP_FAILED).then_some(p)
    };
    if huge == HugePages::Reserved {
        // munmap wants whole huge pages, so whole ones are mapped.
        let whole = bytes.checked_next_multiple_of(huge_page_size());
        if let Some((p, mapped)) = whole.and_then(|n| Some((try_map(n, libc::MAP_HUGETLB)?, n))) {
            return Some(Memory::Mapped {
                ptr: NonNull::new(p.cast())?,
                len: bytes,
                mapped,
                fd: None,
            });
        }
        no_huge_pages(bytes);
    }
    let p = match huge {
        HugePages::Reserved => try_map(bytes, 0)?,
        _ => {
            let p = try_map(bytes, 0)?;
            // SAFETY: `p .. p + bytes` is the mapping just created. madvise
            // only changes paging behaviour; failure is harmless.
            unsafe { libc::madvise(p, bytes, libc::MADV_HUGEPAGE) };
            p
        }
    };
    Some(Memory::Mapped {
        ptr: NonNull::new(p.cast())?,
        len: bytes,
        mapped: bytes,
        fd: None,
    })
}

/// The size of a reserved huge page.
#[cfg(target_os = "linux")]
fn huge_page_size() -> usize {
    static SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| {
        let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let line = text.lines().find_map(|l| l.strip_prefix("Hugepagesize:"));
        let kib = line.and_then(|l| l.trim().strip_suffix("kB")?.trim().parse::<usize>().ok());
        kib.map_or(2 << 20, |k| k << 10)
    })
}

/// Says once per process that reserved huge pages are not to be had.
#[cfg(target_os = "linux")]
fn no_huge_pages(bytes: usize) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            target: "shm.alloc",
            bytes,
            "huge_pages = \"reserved\", but the system has no free reserved huge pages; using normal pages (reserve some with sysctl vm.nr_hugepages)"
        );
    });
}

#[cfg(not(target_os = "linux"))]
fn huge_heap(_: usize, _: HugePages) -> Option<Memory> {
    None
}

// ---------------------------------------------------------------- shared

pub(crate) fn shared(bytes: usize, id: SegmentId, huge: HugePages) -> Result<Memory, ShmError> {
    let fd = create_shared(id)?;
    if bytes > 0 {
        let len = libc::off_t::try_from(bytes).map_err(|_| ShmError::OutOfMemory { bytes })?;
        // SAFETY: `fd` is a valid, open shared-memory descriptor we own.
        if unsafe { libc::ftruncate(fd.as_raw_fd(), len) } != 0 {
            return Err(ShmError::last_os("ftruncate"));
        }
        // A module that shrinks it would crash the kernel, which has it
        // mapped (SIGBUS).
        fix_size(&fd);
    } else {
        return Ok(Memory::EmptyShared { fd });
    }
    match map(&fd, bytes, true) {
        // New shared memory is zero-filled by the OS.
        Ok(ptr) => {
            #[cfg(target_os = "linux")]
            if huge != HugePages::Off {
                // Reserved pages would have to be mapped and unmapped in
                // whole ones by every module too, so shared memory asks for
                // transparent ones in both modes.
                // SAFETY: `ptr .. ptr + bytes` is the mapping just created.
                // madvise only changes paging behaviour; failure is harmless.
                unsafe { libc::madvise(ptr.as_ptr().cast(), bytes, libc::MADV_HUGEPAGE) };
            }
            #[cfg(not(target_os = "linux"))]
            let _ = huge;
            Ok(Memory::Mapped {
                ptr,
                len: bytes,
                mapped: bytes,
                fd: Some(fd),
            })
        }
        Err(e) => Err(match e {
            ShmError::Os {
                errno: libc::ENOMEM,
                ..
            } => ShmError::OutOfMemory { bytes },
            other => other,
        }),
    }
}

#[cfg(target_os = "linux")]
fn create_shared(id: SegmentId) -> Result<OwnedFd, ShmError> {
    let name =
        CString::new(format!("fem-{}-{}", std::process::id(), id.0)).expect("no NUL in name");
    // SAFETY: `name` is a valid NUL-terminated string; flags are constants.
    let fd =
        unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING) };
    if fd < 0 {
        return Err(ShmError::last_os("memfd_create"));
    }
    // SAFETY: `fd` was just returned by memfd_create and is owned by nobody else.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// macOS: shm_open with a fresh name, then shm_unlink at once. Only the
/// descriptor travels to modules (LLD fem-transport, "How a buffer reaches a
/// module"), so nothing is left behind in the system if the kernel crashes.
#[cfg(not(target_os = "linux"))]
fn create_shared(id: SegmentId) -> Result<OwnedFd, ShmError> {
    // Names must be unique in the whole machine, and segment ids are only
    // unique per allocator, so a process-wide counter goes into the name too.
    // macOS limits names to 31 characters; hex keeps them short.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    // A name can still exist from a crashed earlier run whose pid was
    // reused, so on EEXIST try again with the next counter value.
    let mut attempts = 0;
    let (fd, name) = loop {
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let name = CString::new(format!("/fem-{:x}-{:x}-{:x}", std::process::id(), n, id.0))
            .expect("no NUL in name");
        // shm_open accepts only O_RDONLY, O_RDWR, O_CREAT, O_EXCL and O_TRUNC;
        // close-on-exec is set afterwards.
        let flags = libc::O_CREAT | libc::O_EXCL | libc::O_RDWR;
        // SAFETY: `name` is a valid NUL-terminated string; the mode argument
        // is the variadic third argument shm_open expects with O_CREAT.
        let fd = unsafe { libc::shm_open(name.as_ptr(), flags, 0o600 as libc::c_uint) };
        if fd >= 0 {
            break (fd, name);
        }
        let err = ShmError::last_os("shm_open");
        attempts += 1;
        if !matches!(
            err,
            ShmError::Os {
                errno: libc::EEXIST,
                ..
            }
        ) || attempts >= 8
        {
            return Err(err);
        }
    };
    // SAFETY: `fd` was just returned by shm_open and is owned by nobody else.
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: `name` is the valid NUL-terminated name just created; the open
    // descriptor keeps the memory alive after the name is gone.
    unsafe { libc::shm_unlink(name.as_ptr()) };
    set_cloexec(&fd);
    Ok(fd)
}

/// The name a T1 module opens (the descriptor itself normally travels with
/// SCM_RIGHTS, D-081).
#[cfg(target_os = "linux")]
pub(crate) fn share_name(mem: &Memory) -> Option<String> {
    mem.fd()
        .map(|fd| format!("/proc/{}/fd/{}", std::process::id(), fd.as_raw_fd()))
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn share_name(mem: &Memory) -> Option<String> {
    mem.fd().map(|fd| format!("/dev/fd/{}", fd.as_raw_fd()))
}

/// Seals a shared segment for other processes: no new writable mapping, no
/// resize (Linux memfd seals, D-065).
#[cfg(target_os = "linux")]
pub(crate) fn seal(fd: BorrowedFd<'_>) -> Result<(), ShmError> {
    let seals = libc::F_SEAL_FUTURE_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK;
    // SAFETY: `fd` is a valid memfd created with MFD_ALLOW_SEALING.
    if unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_ADD_SEALS, seals) } == 0 {
        return Ok(());
    }
    // Kernels before 5.1 lack F_SEAL_FUTURE_WRITE: at least stop resizing.
    // SAFETY: as above.
    unsafe {
        libc::fcntl(
            fd.as_raw_fd(),
            libc::F_ADD_SEALS,
            libc::F_SEAL_GROW | libc::F_SEAL_SHRINK,
        )
    };
    Err(ShmError::SealUnsupported)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn seal(_fd: BorrowedFd<'_>) -> Result<(), ShmError> {
    Err(ShmError::SealUnsupported)
}

/// Forbids to resize a shared segment, from the start. Does nothing where
/// there are no seals.
fn fix_size(fd: &OwnedFd) {
    #[cfg(target_os = "linux")]
    {
        let seals = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK;
        // SAFETY: `fd` is a valid memfd created with MFD_ALLOW_SEALING;
        // failure leaves it as it was.
        unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_ADD_SEALS, seals) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = fd;
}

/// Maps a shared segment created by another process, from its handle.
pub(crate) fn open_shared(handle: &ShareHandle, writable: bool) -> Result<Memory, ShmError> {
    let name = CString::new(handle.name.as_bytes()).map_err(|_| ShmError::Os {
        op: "open",
        errno: libc::EINVAL,
    })?;
    let flags = if writable {
        libc::O_RDWR
    } else {
        libc::O_RDONLY
    } | libc::O_CLOEXEC;
    let fd = open_by_name(&name, flags)?;
    if handle.len == 0 {
        return Ok(Memory::Empty);
    }
    let ptr = map(&fd, handle.len, writable)?;
    Ok(Memory::Mapped {
        ptr,
        len: handle.len,
        mapped: handle.len,
        fd: Some(fd),
    })
}

#[cfg(target_os = "linux")]
fn open_by_name(name: &CString, flags: libc::c_int) -> Result<OwnedFd, ShmError> {
    // SAFETY: `name` is a valid NUL-terminated path.
    let fd = unsafe { libc::open(name.as_ptr(), flags) };
    if fd < 0 {
        return Err(ShmError::last_os("open"));
    }
    // SAFETY: freshly opened descriptor, owned by nobody else.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

#[cfg(not(target_os = "linux"))]
fn open_by_name(name: &CString, flags: libc::c_int) -> Result<OwnedFd, ShmError> {
    // A `/dev/fd/<n>` handle names an inherited descriptor: duplicate it.
    // Shared segments have no other name on macOS (unlinked at creation).
    let fd = match name
        .to_str()
        .ok()
        .and_then(|s| s.strip_prefix("/dev/fd/"))
        .and_then(|n| n.parse::<libc::c_int>().ok())
    {
        // SAFETY: dup only reads the descriptor number; a closed or invalid
        // number gives -1 (EBADF), which is handled below.
        Some(n) => unsafe { libc::dup(n) },
        // SAFETY: `name` is a valid NUL-terminated name; no O_CREAT, so no mode.
        None => unsafe { libc::shm_open(name.as_ptr(), flags & !libc::O_CLOEXEC) },
    };
    if fd < 0 {
        return Err(ShmError::last_os("shm_open"));
    }
    // SAFETY: freshly opened descriptor, owned by nobody else.
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    set_cloexec(&fd);
    Ok(fd)
}

#[cfg(not(target_os = "linux"))]
fn set_cloexec(fd: &OwnedFd) {
    // SAFETY: `fd` is a valid open descriptor; F_SETFD only changes its flags.
    unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) };
}

// ---------------------------------------------------------------- files

pub(crate) fn map_file(path: &Path, writable: bool) -> Result<Memory, ShmError> {
    let fail = |errno: i32| ShmError::FileMap {
        path: path.display().to_string(),
        errno,
    };
    let cpath = CString::new(path.as_os_str().as_bytes()).map_err(|_| fail(libc::EINVAL))?;
    let flags = if writable {
        libc::O_RDWR
    } else {
        libc::O_RDONLY
    } | libc::O_CLOEXEC;
    // SAFETY: `cpath` is a valid NUL-terminated path.
    let raw = unsafe { libc::open(cpath.as_ptr(), flags) };
    if raw < 0 {
        return Err(fail(errno()));
    }
    // SAFETY: freshly opened descriptor, owned by nobody else.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    let len = std::fs::File::from(
        fd.try_clone()
            .map_err(|e| fail(e.raw_os_error().unwrap_or(0)))?,
    )
    .metadata()
    .map_err(|e| fail(e.raw_os_error().unwrap_or(0)))?
    .len();
    let len = usize::try_from(len).map_err(|_| fail(libc::EFBIG))?;
    if len == 0 {
        return Ok(Memory::Empty);
    }
    let ptr = map(&fd, len, writable).map_err(|e| match e {
        ShmError::Os { errno, .. } => fail(errno),
        other => other,
    })?;
    Ok(Memory::Mapped {
        ptr,
        len,
        mapped: len,
        fd: Some(fd),
    })
}

pub(crate) fn fd_path(fd: BorrowedFd<'_>) -> Option<String> {
    if cfg!(target_os = "linux") {
        Some(format!(
            "/proc/{}/fd/{}",
            std::process::id(),
            fd.as_raw_fd()
        ))
    } else {
        None
    }
}

// ---------------------------------------------------------------- common

/// `mmap(MAP_SHARED)` of `len > 0` bytes of `fd`.
fn map(fd: &OwnedFd, len: usize, writable: bool) -> Result<NonNull<u8>, ShmError> {
    debug_assert!(len > 0);
    let prot = if writable {
        libc::PROT_READ | libc::PROT_WRITE
    } else {
        libc::PROT_READ
    };
    // SAFETY: `fd` is a valid open descriptor of at least `len` bytes (set
    // by ftruncate or measured by fstat); the kernel picks the address;
    // the result is checked against MAP_FAILED. The mapping is page-aligned,
    // so 64-byte aligned.
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            prot,
            libc::MAP_SHARED,
            fd.as_raw_fd(),
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return Err(ShmError::last_os("mmap"));
    }
    NonNull::new(p.cast()).ok_or(ShmError::Os {
        op: "mmap",
        errno: 0,
    })
}

/// Frees memory the same way it was obtained.
pub(crate) fn free(mem: Memory) {
    match mem {
        Memory::Empty => {}
        Memory::Heap { ptr, len } => {
            let layout =
                Layout::from_size_align(len, ALIGN).expect("layout was valid at allocation");
            // SAFETY: `ptr` came from `alloc_zeroed` with exactly this layout
            // and is freed once (Memory is moved out of the segment on drop).
            unsafe { std::alloc::dealloc(ptr.as_ptr(), layout) };
        }
        Memory::Mapped {
            ptr, mapped, fd, ..
        } => {
            // SAFETY: `ptr .. ptr + mapped` is a mapping we created and nobody
            // references any more (the last segment reference is being
            // dropped, and guards hold references).
            let r = unsafe { libc::munmap(ptr.as_ptr().cast(), mapped) };
            debug_assert_eq!(r, 0, "munmap of {mapped} bytes: errno {}", errno());
            drop(fd);
        }
        Memory::EmptyShared { fd } => drop(fd),
    }
}

fn errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}
