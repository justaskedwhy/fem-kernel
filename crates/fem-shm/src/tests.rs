use super::*;
use crate::registry::LeaseMode;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use fem_ids::{LeaseId, SegmentId};

/// A release hook that records every call.
#[derive(Default)]
struct Recorder(Mutex<Vec<(SegmentId, usize, BackingKind)>>);

impl ReleaseHook for Recorder {
    fn released(&self, id: SegmentId, bytes: usize, backing: BackingKind) {
        self.0.lock().unwrap().push((id, bytes, backing));
    }
}

fn heap(alloc: &Allocator, bytes: usize) -> Segment {
    alloc
        .alloc(SegmentSpec {
            bytes,
            backing: Backing::Heap,
        })
        .unwrap()
}

#[test]
fn heap_segments_are_zeroed_and_aligned() {
    let alloc = Allocator::new(Arc::new(NoopHook));
    for bytes in [1, 63, 64, 1000, 1 << 20] {
        let seg = heap(&alloc, bytes);
        assert_eq!(seg.len(), bytes);
        let r = seg.try_read().unwrap();
        assert!(r.bytes().iter().all(|b| *b == 0));
        assert_eq!(r.bytes().as_ptr() as usize % ALIGN, 0);
    }
}

#[test]
fn single_writer_or_many_readers() {
    let alloc = Allocator::new(Arc::new(NoopHook));
    let seg = heap(&alloc, 64);
    let r1 = seg.try_read().unwrap();
    let r2 = seg.try_read().unwrap();
    assert!(seg.try_write().is_none(), "no writer while readers exist");
    drop((r1, r2));
    let mut w = seg.try_write().unwrap();
    assert!(seg.try_write().is_none(), "never two writers");
    assert!(seg.try_read().is_none(), "no reader while a writer exists");
    w.as_mut_slice::<u64>().unwrap()[3] = 7;
    drop(w);
    assert_eq!(seg.try_read().unwrap().as_slice::<u64>().unwrap()[3], 7);
}

#[test]
fn seal_forbids_writes_forever() {
    let alloc = Allocator::new(Arc::new(NoopHook));
    let seg = heap(&alloc, 16);
    let w = seg.try_write().unwrap();
    assert_eq!(seg.seal(), Err(ShmError::Busy), "cannot seal while writing");
    assert_eq!(ShmError::Busy.code().as_str(), "shm.busy");
    drop(w);
    seg.seal().unwrap();
    assert!(seg.is_sealed());
    assert!(seg.try_write().is_none());
    assert!(seg.try_read().is_some(), "readers are fine");
    seg.seal().unwrap(); // sealing twice is fine
    assert!(seg.clone().try_write().is_none());
}

#[test]
fn views_check_length_window_and_alignment() {
    let alloc = Allocator::new(Arc::new(NoopHook));
    let seg = heap(&alloc, 20);
    let r = seg.try_read().unwrap();
    let e = r.as_slice::<f64>().unwrap_err();
    assert_eq!(e, ShmError::BadView { len: 20, elem: 8 });
    assert_eq!(e.code().as_str(), "shm.bad_view");
    assert_eq!(r.as_slice::<u32>().unwrap().len(), 5);
    assert_eq!(r.window::<u32>(4, 4).unwrap().len(), 4);
    assert!(r.window::<u32>(4, 5).is_err(), "outside the segment");
    assert!(r.window::<u32>(2, 1).is_err(), "misaligned");
    assert!(r.window::<u8>(21, 0).is_err());
    assert_eq!(r.window::<u8>(20, 0).unwrap().len(), 0);
    assert!(
        r.window::<u64>(0, usize::MAX).is_err(),
        "overflow is caught"
    );
}

#[test]
fn release_hook_fires_exactly_once_with_the_right_bytes() {
    let rec = Arc::new(Recorder::default());
    let alloc = Allocator::new(rec.clone());
    let seg = heap(&alloc, 4096);
    let id = seg.id();
    let copies: Vec<Segment> = (0..5).map(|_| seg.clone()).collect();
    assert_eq!(seg.ref_count(), 6);
    drop(copies);
    let guard = seg.try_read().unwrap();
    drop(seg);
    assert!(
        rec.0.lock().unwrap().is_empty(),
        "a guard keeps the memory alive"
    );
    // The last reference is a guard dropped on another thread.
    std::thread::spawn(move || drop(guard)).join().unwrap();
    assert_eq!(*rec.0.lock().unwrap(), vec![(id, 4096, BackingKind::Heap)]);
}

#[test]
fn many_threads_many_segments_hook_counts_match() {
    let rec = Arc::new(Recorder::default());
    let alloc = Arc::new(Allocator::new(rec.clone()));
    let total = Arc::new(AtomicUsize::new(0));
    let threads: Vec<_> = (0..8)
        .map(|t| {
            let (alloc, total) = (alloc.clone(), total.clone());
            std::thread::spawn(move || {
                for i in 0..50 {
                    let bytes = 64 * (t * 50 + i + 1);
                    let seg = alloc
                        .alloc(SegmentSpec {
                            bytes,
                            backing: Backing::Heap,
                        })
                        .unwrap();
                    total.fetch_add(bytes, Ordering::Relaxed);
                    let r = seg.try_read().unwrap();
                    drop(seg);
                    drop(r);
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    let log = rec.0.lock().unwrap();
    assert_eq!(log.len(), 400);
    assert_eq!(
        log.iter().map(|e| e.1).sum::<usize>(),
        total.load(Ordering::Relaxed)
    );
    let mut ids: Vec<_> = log.iter().map(|e| e.0).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 400, "each segment released once");
}

#[test]
fn registry_lists_held_leases() {
    let alloc = Allocator::new(Arc::new(NoopHook));
    let seg = heap(&alloc, 8);
    let r = seg.try_read_as(LeaseId(9)).unwrap();
    let r2 = seg.try_read().unwrap();
    let leases = alloc.leases();
    assert_eq!(leases.len(), 2);
    assert!(
        leases
            .iter()
            .any(|l| l.holder == Some(LeaseId(9)) && l.mode == LeaseMode::Read)
    );
    drop((r, r2));
    let w = seg.try_write_as(LeaseId(10)).unwrap();
    assert_eq!(alloc.leases()[0].mode, LeaseMode::Write);
    drop(w);
    assert!(alloc.leases().is_empty());
}

#[test]
fn zero_length_segments() {
    let alloc = Allocator::new(Arc::new(NoopHook));
    let seg = heap(&alloc, 0);
    assert!(seg.is_empty());
    assert_eq!(
        seg.try_read().unwrap().as_slice::<f64>().unwrap(),
        &[] as &[f64]
    );
    assert_eq!(
        seg.try_write().unwrap().as_mut_slice::<u8>().unwrap().len(),
        0
    );
}

#[test]
fn heap_segments_are_not_shareable() {
    let alloc = Allocator::new(Arc::new(NoopHook));
    let seg = heap(&alloc, 8);
    assert!(seg.share_handle().is_none());
    assert!(seg.share_fd().is_none());
}

// ------------------------------------------------- OS-backed (not under Miri)

#[cfg(not(miri))]
mod os_backed {
    use super::*;

    fn shared(alloc: &Allocator, bytes: usize) -> Segment {
        alloc
            .alloc(SegmentSpec {
                bytes,
                backing: Backing::Shared,
            })
            .unwrap()
    }

    #[test]
    fn shared_segment_is_zeroed_shareable_and_released() {
        let rec = Arc::new(Recorder::default());
        let alloc = Allocator::new(rec.clone());
        let seg = shared(&alloc, 4096);
        assert_eq!(seg.backing(), BackingKind::Shared);
        assert!(seg.try_read().unwrap().bytes().iter().all(|b| *b == 0));
        let h = seg.share_handle().unwrap();
        assert_eq!(h.len, 4096);
        assert!(!h.sealed);
        assert!(seg.share_fd().is_some());
        let id = seg.id();
        drop(seg);
        assert_eq!(
            *rec.0.lock().unwrap(),
            vec![(id, 4096, BackingKind::Shared)]
        );
    }

    #[test]
    fn another_mapping_sees_the_same_bytes() {
        let alloc = Allocator::new(Arc::new(NoopHook));
        let seg = shared(&alloc, 8 * 16);
        seg.try_write()
            .unwrap()
            .as_mut_slice::<f64>()
            .unwrap()
            .iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x = i as f64);
        let other = alloc
            .open_shared(&seg.share_handle().unwrap(), false)
            .unwrap();
        assert_eq!(
            other.try_read().unwrap().as_slice::<f64>().unwrap()[15],
            15.0
        );
        assert!(
            other.try_write().is_none(),
            "a read-only mapping never grants a write guard"
        );
    }

    #[test]
    fn sealing_a_shared_segment() {
        let alloc = Allocator::new(Arc::new(NoopHook));
        let seg = shared(&alloc, 64);
        let r = seg.seal();
        if cfg!(target_os = "linux") {
            r.unwrap();
            assert!(seg.is_os_sealed());
            // Another process can no longer map it writable.
            let e = alloc
                .open_shared(&seg.share_handle().unwrap(), true)
                .unwrap_err();
            assert!(matches!(e, ShmError::Os { .. }), "{e:?}");
            assert!(seg.share_handle().unwrap().sealed);
        } else {
            assert_eq!(r, Err(ShmError::SealUnsupported));
            assert_eq!(
                ShmError::SealUnsupported.code().as_str(),
                "shm.seal_unsupported"
            );
            assert!(
                seg.is_sealed(),
                "sealed for the kernel even without OS seals"
            );
        }
        assert!(seg.try_write().is_none());
    }

    #[test]
    fn zero_length_shared() {
        let alloc = Allocator::new(Arc::new(NoopHook));
        let seg = shared(&alloc, 0);
        assert!(seg.is_empty());
        assert_eq!(seg.try_read().unwrap().bytes().len(), 0);
    }

    #[test]
    fn map_files_read_only_and_writable() {
        let dir = std::env::temp_dir().join(format!("fem-shm-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("data.bin");
        let values: Vec<f64> = (0..32).map(|i| i as f64 * 0.5).collect();
        std::fs::write(&path, bytemuck::cast_slice::<f64, u8>(&values)).unwrap();

        let alloc = Allocator::new(Arc::new(NoopHook));
        let ro = alloc.map_file(&path, false).unwrap();
        assert_eq!(ro.backing(), BackingKind::File);
        assert!(
            ro.is_sealed() && ro.try_write().is_none(),
            "read-only maps are sealed"
        );
        assert_eq!(
            ro.try_read().unwrap().as_slice::<f64>().unwrap(),
            &values[..]
        );

        let rw = alloc
            .alloc(SegmentSpec {
                bytes: 0,
                backing: Backing::File {
                    path: path.clone(),
                    writable: true,
                },
            })
            .unwrap();
        rw.try_write().unwrap().as_mut_slice::<f64>().unwrap()[0] = 42.0;
        drop(rw);
        let back = std::fs::read(&path).unwrap();
        assert_eq!(bytemuck::cast_slice::<u8, f64>(&back)[0], 42.0);

        std::fs::write(dir.join("empty.bin"), b"").unwrap();
        assert!(
            alloc
                .map_file(&dir.join("empty.bin"), false)
                .unwrap()
                .is_empty()
        );
        let e = alloc.map_file(&dir.join("missing.bin"), false).unwrap_err();
        assert!(
            matches!(&e, ShmError::FileMap { errno, .. } if *errno == libc::ENOENT),
            "{e:?}"
        );
        assert_eq!(e.code().as_str(), "shm.file_map");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn huge_pages_fall_back_quietly() {
        for mode in [HugePages::Transparent, HugePages::Reserved] {
            let alloc = Allocator::new(Arc::new(NoopHook)).with_huge_pages(mode, 1 << 20);
            let seg = heap(&alloc, 4 << 20);
            let mut w = seg.try_write().unwrap();
            let s = w.as_mut_slice::<u64>().unwrap();
            assert!(s.iter().all(|x| *x == 0));
            s[12345] = 1;
            assert_eq!(s.as_ptr() as usize % ALIGN, 0);
        }
    }

    #[test]
    fn shared_segments_may_have_huge_pages() {
        for mode in [HugePages::Transparent, HugePages::Reserved] {
            let alloc = Allocator::new(Arc::new(NoopHook)).with_huge_pages(mode, 1 << 20);
            // Not a multiple of any page.
            let seg = alloc
                .alloc(SegmentSpec {
                    bytes: (4 << 20) + 8,
                    backing: Backing::Shared,
                })
                .unwrap();
            {
                let mut w = seg.try_write().unwrap();
                let s = w.as_mut_slice::<u64>().unwrap();
                assert!(s.iter().all(|x| *x == 0));
                *s.last_mut().unwrap() = 7;
            }
            let other = alloc
                .open_shared(&seg.share_handle().unwrap(), false)
                .unwrap();
            let r = other.try_read().unwrap();
            assert_eq!(r.as_slice::<u64>().unwrap().last(), Some(&7));
        }
    }

    /// The child side of `child_process_maps_the_segment`; does nothing when
    /// run on its own.
    #[test]
    #[ignore = "run by child_process_maps_the_segment"]
    fn child_entry() {
        let Ok(name) = std::env::var("FEM_SHM_CHILD_NAME") else {
            return;
        };
        let len: usize = std::env::var("FEM_SHM_CHILD_LEN").unwrap().parse().unwrap();
        let alloc = Allocator::new(Arc::new(NoopHook));
        let handle = ShareHandle {
            name,
            len,
            sealed: true,
        };
        let seg = alloc.open_shared(&handle, false).unwrap();
        let sum: f64 = seg
            .try_read()
            .unwrap()
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .sum();
        let writable = alloc.open_shared(&handle, true).is_ok();
        println!("CHILD sum={sum} writable={writable}");
    }

    #[test]
    fn child_process_maps_the_segment() {
        let alloc = Allocator::new(Arc::new(NoopHook));
        let seg = shared(&alloc, 8 * 100);
        seg.try_write()
            .unwrap()
            .as_mut_slice::<f64>()
            .unwrap()
            .iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x = i as f64);
        let sealed_by_os = seg.seal().is_ok();
        let h = seg.share_handle().unwrap();
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        if !cfg!(target_os = "linux") {
            // macOS: the shm_open name was unlinked at creation, so the
            // child gets the descriptor itself (a module gets it over
            // SCM_RIGHTS) and opens it as `/dev/fd/<n>`.
            assert!(h.name.starts_with("/dev/fd/"), "{}", h.name);
            let raw = std::os::fd::AsRawFd::as_raw_fd(&seg.share_fd().unwrap());
            // SAFETY: runs in the forked child before exec; fcntl is
            // async-signal-safe and only clears close-on-exec on `raw`.
            unsafe {
                std::os::unix::process::CommandExt::pre_exec(&mut cmd, move || {
                    libc::fcntl(raw, libc::F_SETFD, 0);
                    Ok(())
                });
            }
        }
        let out = cmd
            .args([
                "--exact",
                "tests::os_backed::child_entry",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("FEM_SHM_CHILD_NAME", &h.name)
            .env("FEM_SHM_CHILD_LEN", h.len.to_string())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{stdout}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(stdout.contains("CHILD sum=4950 "), "{stdout}");
        if sealed_by_os {
            assert!(
                stdout.contains("writable=false"),
                "a sealed segment cannot be mapped writable: {stdout}"
            );
        }
    }

    /// A module that shrinks the memory it was given would crash the kernel,
    /// which has it mapped.
    #[test]
    #[cfg(target_os = "linux")]
    fn a_shared_segment_cannot_be_resized() {
        use std::os::fd::AsRawFd;
        let alloc = Allocator::new(Arc::new(NoopHook));
        let spec = SegmentSpec {
            bytes: 100_000,
            backing: Backing::Shared,
        };
        let seg = alloc.alloc(spec).unwrap();
        let fd = seg.share_fd().unwrap().as_raw_fd();
        for len in [0, 1 << 20] {
            // SAFETY: a valid descriptor and a length.
            assert_ne!(unsafe { libc::ftruncate(fd, len) }, 0, "{len}");
        }
        assert!(seg.try_read().unwrap().bytes().iter().all(|b| *b == 0));
    }
}
