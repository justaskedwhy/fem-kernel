//! An array larger than 4 GiB through every encoding (LLD fem-pxf, Tests):
//! catches byte offsets or lengths kept in 32 bits anywhere in the builder,
//! the content hash, the shm references, the bin format and HDF5.
//!
//! The memory is zero-filled on demand by the OS, so only the pages written
//! here are touched; the encodings still stream all 4 GiB. Needs about
//! 9 GiB of free disk in the temp folder; set `FEM_SKIP_LARGE_TESTS=1` to
//! skip it on a small machine.

use std::sync::Arc;

use fem_pxf::{DType, PxfBuilder, bin, hdf5, hdf5::H5Options, types};
use fem_shm::{Allocator, NoopHook};

/// 4 GiB of f64 plus a few more entries, so the last values sit past 2^32 bytes.
const N: usize = (1usize << 29) + 1000;

/// Positions written with marker values: around the 2 GiB and 4 GiB byte
/// boundaries, where i32 and u32 offsets wrap, and the very end.
fn markers() -> Vec<usize> {
    let g2 = (1usize << 31) / 8;
    let g4 = (1usize << 32) / 8;
    vec![0, g2 - 1, g2, g4 - 1, g4, g4 + 1, N - 1]
}

fn check(obj: &fem_pxf::PxfObject, what: &str) {
    let a = obj.array("values").unwrap();
    assert_eq!(a.shape(), &[N], "{what}: shape");
    assert_eq!(a.meta().nbytes(), N * 8, "{what}: byte length");
    let r = a.read().unwrap();
    let v = r.as_slice::<f64>().unwrap();
    for i in markers() {
        assert_eq!(v[i], i as f64 + 0.5, "{what}: value at {i}");
    }
    assert_eq!(v[12345], 0.0, "{what}: untouched value");
}

#[test]
fn array_above_4_gib_round_trips() {
    if std::env::var_os("FEM_SKIP_LARGE_TESTS").is_some() {
        eprintln!("skipped: FEM_SKIP_LARGE_TESTS is set");
        return;
    }
    let alloc = Allocator::new(Arc::new(NoopHook));
    let mut b = PxfBuilder::of::<types::Vector>(&alloc, serde_json::json!({}));
    let s = b
        .array("values", DType::F64, &[N], Some("m".parse().unwrap()))
        .unwrap();
    b.fill(s, |w: &mut [f64]| {
        for i in markers() {
            w[i] = i as f64 + 0.5;
        }
    })
    .unwrap();
    let obj = b.finish().unwrap();
    check(&obj, "built");
    let hash = obj.content_hash();

    // shm: the reference carries the offset; decoding resolves it again.
    let header = fem_pxf::shm::encode_header(&obj).unwrap();
    let resolver: std::collections::HashMap<String, fem_shm::Segment> =
        fem_pxf::shm::segments(&obj)
            .into_iter()
            .map(|s| (fem_pxf::shm::segment_name(&s), s))
            .collect();
    let back = fem_pxf::shm::decode(&header, &resolver).unwrap();
    check(&back, "shm");
    assert_eq!(back.content_hash(), hash, "shm hash");

    let dir = tempfile::tempdir().unwrap();
    // bin: one flat file with a u64 header length and u64 offsets.
    let path = dir.path().join("big.pxfb");
    bin::write(&obj, &path).unwrap();
    assert!(std::fs::metadata(&path).unwrap().len() > 1 << 32);
    let mapped = bin::map(&path, &alloc).unwrap();
    check(&mapped, "bin");
    assert_eq!(mapped.content_hash(), hash, "bin hash");
    drop(mapped);
    std::fs::remove_file(&path).unwrap();

    // HDF5: chunked dataset of more than 2^32 bytes.
    let path = dir.path().join("big.h5");
    hdf5::write(&obj, &path, &H5Options::default()).unwrap();
    let read = hdf5::read(&path, &alloc).unwrap();
    check(&read, "hdf5");
    assert_eq!(read.content_hash(), hash, "hdf5 hash");
}
