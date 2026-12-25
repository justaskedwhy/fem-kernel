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
    let text = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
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
    #[cfg(any(target_os = "linux", target_os = "macos"))]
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
