//! What a process really holds (D-153): the segments of this crate are only
//! a part of it, the rest is ordinary heap of the kernel, of libraries and
//! of module processes.

/// The memory of one process, in bytes. Pages of mapped files are left out:
/// the system takes them back when it needs them.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    /// Its own.
    pub own: u64,
    /// Shared memory it looks at. Several processes may count the same.
    pub shared: u64,
}

/// The footprint of the process `pid`; `None` when there is no such process,
/// or the system does not say.
#[cfg(target_os = "linux")]
pub fn footprint(pid: u32) -> Option<Footprint> {
    from_status(&std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?)
}

/// Reads the text of `/proc/<pid>/status`.
#[cfg(target_os = "linux")]
fn from_status(text: &str) -> Option<Footprint> {
    let of = |key: &str| {
        let line = text.lines().find_map(|l| l.strip_prefix(key))?;
        let kib = line.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()?;
        Some(kib * 1024)
    };
    Some(Footprint {
        own: of("RssAnon:")?,
        shared: of("RssShmem:")?,
    })
}

/// The footprint of the process `pid`; `None` when there is no such process,
/// or the system does not say. macOS does not tell shared memory apart, so
/// what two processes look at counts twice there.
#[cfg(target_os = "macos")]
pub fn footprint(pid: u32) -> Option<Footprint> {
    let size = std::mem::size_of::<libc::proc_taskinfo>();
    let mut info = std::mem::MaybeUninit::<libc::proc_taskinfo>::zeroed();
    // SAFETY: `info` is writable memory of `size` bytes, which is what
    // PROC_PIDTASKINFO fills; the call keeps no pointer.
    let n = unsafe {
        libc::proc_pidinfo(
            libc::c_int::try_from(pid).ok()?,
            libc::PROC_PIDTASKINFO,
            0,
            info.as_mut_ptr().cast(),
            size as libc::c_int,
        )
    };
    if n != size as libc::c_int {
        return None;
    }
    // SAFETY: the call filled all of it; it holds integers only.
    let info = unsafe { info.assume_init() };
    Some(Footprint {
        own: info.pti_resident_size,
        shared: 0,
    })
}

/// The footprint of the process `pid`, which this system does not say.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn footprint(_pid: u32) -> Option<Footprint> {
    None
}

/// Bytes free for this user on the disk with `dir`; `None` when the system
/// does not say.
pub fn free_space(dir: &std::path::Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: statvfs is plain numbers, for which zeros are valid.
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: a string that ends in 0 and a place for the answer.
    let ok = unsafe { libc::statvfs(path.as_ptr(), &mut s) } == 0;
    // The types of the fields differ between systems.
    #[allow(clippy::unnecessary_cast)]
    ok.then(|| (s.f_bavail as u64).saturating_mul(s.f_frsize as u64))
}

/// Hands freed heap back to the system, where the C library keeps it.
pub fn trim_heap() {
    // SAFETY: malloc_trim takes a number and may be called at any time, from
    // any thread.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_os = "linux")]
    fn status_text_is_read() {
        let text = "Name:\tfem\nVmRSS:\t    900 kB\nRssAnon:\t     512 kB\nRssFile:\t     380 kB\nRssShmem:\t       8 kB\n";
        let want = Footprint {
            own: 512 * 1024,
            shared: 8 * 1024,
        };
        assert_eq!(from_status(text), Some(want));
        // A process that has ended but was not waited for has no such lines.
        assert_eq!(from_status("Name:\tfem\nState:\tZ (zombie)\n"), None);
    }

    // OS-backed, not under Miri: it asks the system what this process holds.
    #[test]
    #[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
    fn memory_in_use_is_in_the_footprint() {
        const MIB: usize = 1 << 20;
        let me = std::process::id();
        let before = footprint(me).unwrap().own;
        let v = vec![1u8; 200 * MIB];
        std::hint::black_box(&v);
        let with = footprint(me).unwrap().own;
        assert!(with > before + 150 * MIB as u64, "{before} {with}");
        drop(v);
        trim_heap();
        assert!(footprint(me).unwrap().own < with);
        assert_eq!(footprint(u32::MAX - 1), None);
    }
}
