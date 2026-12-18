#![no_main]
//! Decoding any shm header must never panic.
use std::collections::HashMap;
use std::sync::Arc;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(header) = serde_json::from_slice::<serde_json::Value>(data) else {
        return;
    };
    let alloc = fem_shm::Allocator::new(Arc::new(fem_shm::NoopHook));
    let seg = alloc
        .alloc(fem_shm::SegmentSpec { bytes: 4096, backing: fem_shm::Backing::Heap })
        .expect("4 KiB");
    let mut table = HashMap::new();
    table.insert("fem-1".to_string(), seg);
    let _ = fem_pxf::shm::decode(&header, &table);
});
