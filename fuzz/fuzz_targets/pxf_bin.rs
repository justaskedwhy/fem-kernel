#![no_main]
//! `bin::map` must never panic on a corrupted or truncated bin file.
use std::sync::Arc;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let dir = std::env::temp_dir().join(format!("pxf-fuzz-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("input.pxfb");
    if std::fs::write(&path, data).is_ok() {
        let alloc = fem_shm::Allocator::new(Arc::new(fem_shm::NoopHook));
        let _ = fem_pxf::bin::map(&path, &alloc);
    }
});
