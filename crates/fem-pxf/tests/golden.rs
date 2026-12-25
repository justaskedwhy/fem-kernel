//! The objects in `schemas/examples/pxf`, which the SDKs read too: `<name>.json`
//! says what is in one, `<name>.h5` is the object as this kernel writes it.
//! `refused/` holds objects that must not pass, with their code.
//!
//! `FEM_BLESS=1` writes the files of new objects and the codes and hashes.
//! A changed hash means that caches and lock files of the past are worth
//! nothing: that needs a new version of the kernel API.

#![cfg(feature = "hdf5")]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fem_pxf::codec::hdf5::{self, H5Options};
use fem_pxf::{DType, PxfBuilder, PxfObject};
use fem_shm::{Allocator, NoopHook};
use serde_json::Value;

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/examples/pxf")
}

fn bless() -> bool {
    std::env::var_os("FEM_BLESS").is_some()
}

fn files(dir: &Path) -> Vec<(PathBuf, Value)> {
    let mut all: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    all.sort();
    assert!(all.len() > 4, "{}", dir.display());
    let read = |p: PathBuf| {
        let v = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        (p, v)
    };
    all.into_iter().map(read).collect()
}

fn numbers(v: &Value) -> impl Iterator<Item = f64> + '_ {
    let flat = v.as_array().unwrap().iter().flat_map(|x| match x {
        Value::Array(pair) => pair.clone(),
        x => vec![x.clone()],
    });
    flat.map(|x| x.as_f64().unwrap())
}

fn bytes(dtype: DType, v: &Value) -> Vec<u8> {
    let ints = || v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap());
    match dtype {
        DType::F64 | DType::C128 => numbers(v).flat_map(f64::to_ne_bytes).collect(),
        DType::F32 => numbers(v).flat_map(|x| (x as f32).to_ne_bytes()).collect(),
        DType::I64 => ints().flat_map(i64::to_ne_bytes).collect(),
        DType::I32 => ints().flat_map(|x| (x as i32).to_ne_bytes()).collect(),
        other => panic!("{other:?} has no sample"),
    }
}

/// The object that a sample describes.
fn build(alloc: &Allocator, v: &Value) -> fem_pxf::Result<PxfObject> {
    let schema = format!("{}/1.0", v["type"].as_str().unwrap());
    let mut b = PxfBuilder::new(alloc, &schema, v["meta"].clone());
    let mut slots = Vec::new();
    for (path, a) in v["arrays"].as_object().unwrap() {
        let dtype = DType::parse(a["dtype"].as_str().unwrap()).unwrap();
        let shape = a["shape"].as_array().unwrap().iter();
        let shape: Vec<usize> = shape.map(|n| n.as_u64().unwrap() as usize).collect();
        let unit = a["unit"].as_str().map(|u| u.parse().unwrap());
        let slot = b.array(path, dtype, &shape, unit)?;
        slots.push((slot, bytes(dtype, &a["values"])));
    }
    for (slot, data) in slots {
        b.fill_bytes(slot, &data)?;
    }
    b.finish()
}

/// Puts `key = value` in front of the arrays of a sample.
fn note(path: &Path, key: &str, value: &str) {
    let text = std::fs::read_to_string(path).unwrap();
    let line = format!("  \"{key}\": ");
    let mut lines: Vec<&str> = text.lines().filter(|l| !l.starts_with(&line)).collect();
    let own = format!("{line}\"{value}\",");
    let at = lines.iter().position(|l| l.starts_with("  \"arrays\""));
    lines.insert(at.unwrap(), &own);
    std::fs::write(path, lines.join("\n") + "\n").unwrap();
}

fn same(a: &PxfObject, b: &PxfObject, what: &str) {
    assert_eq!(a.header().schema, b.header().schema, "{what}");
    assert_eq!(a.meta(), b.meta(), "{what}");
    assert_eq!(a.arrays().len(), b.arrays().len(), "{what}");
    for ((p, x), (q, y)) in a.arrays().iter().zip(b.arrays()) {
        assert_eq!((p, x.meta()), (q, y.meta()), "{what}");
        assert_eq!(
            x.read().unwrap().bytes(),
            y.read().unwrap().bytes(),
            "{what}: {p:?}"
        );
    }
}

#[test]
fn every_sample_is_the_object_in_its_file() {
    let alloc = Allocator::new(Arc::new(NoopHook));
    for (path, v) in files(&folder()) {
        let what = path.display().to_string();
        let o = build(&alloc, &v).unwrap_or_else(|e| panic!("{what}: {e}"));
        let file = path.with_extension("h5");
        let hash = o.content_hash().to_hex();
        if bless() {
            if v["hash"] != hash.as_str() || !file.exists() {
                hdf5::write(&o, &file, &H5Options::default()).unwrap();
                note(&path, "hash", &hash);
            }
            continue;
        }
        assert_eq!(v["hash"], hash.as_str(), "{what}: the content hash");
        let kept = hdf5::read(&file, &alloc).unwrap_or_else(|e| panic!("{what}: {e}"));
        same(&o, &kept, &what);
        assert_eq!(o.content_hash(), kept.content_hash(), "{what}");

        // The other encoding holds the same.
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("o.bin");
        fem_pxf::codec::bin::write(&o, &bin).unwrap();
        same(&o, &fem_pxf::codec::bin::map(&bin, &alloc).unwrap(), &what);
    }
}

#[test]
fn refused_samples_have_their_code() {
    let alloc = Allocator::new(Arc::new(NoopHook));
    for (path, v) in files(&folder().join("refused")) {
        let what = path.display().to_string();
        let e = build(&alloc, &v).expect_err(&what);
        if bless() {
            note(&path, "code", e.code().as_str());
            continue;
        }
        assert_eq!(v["code"], e.code().as_str(), "{what}: {e}");
    }
}
