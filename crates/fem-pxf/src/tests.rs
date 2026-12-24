//! Unit tests: building, checks, the three encodings and the content hash.

use std::collections::HashMap;
use std::sync::Arc;

use fem_ids::codes;
use fem_shm::{Allocator, NoopHook};
use proptest::prelude::*;
use serde_json::json;

use crate::{DType, PxfBuilder, PxfError, PxfObject, bin, shm, spec_for, types};

fn alloc() -> Allocator {
    Allocator::new(Arc::new(NoopHook))
}

fn unit(s: &str) -> Option<fem_units::Unit> {
    Some(s.parse().unwrap())
}

fn mesh_meta() -> serde_json::Value {
    json!({"dim": 2, "gdim": 2, "node_ordering": "pxf-1",
           "cell_blocks": [{"cell_type": "quad4", "order": 1}],
           "facet_blocks": [{"cell_type": "line2"}],
           "tag_names": {"1": "left"}})
}

/// Two quads side by side: 6 points.
fn two_quads(a: &Allocator, conn: &[i32]) -> crate::Result<PxfObject> {
    let mut b = PxfBuilder::of::<types::Mesh>(a, mesh_meta()).producer("test@1");
    let p = b.array("points", DType::F64, &[6, 3], unit("m"))?;
    let c = b.array("blocks/0/connectivity", DType::I32, &[2, 4], None)?;
    let t = b.array("blocks/0/cell_tags", DType::I32, &[2], unit("1"))?;
    let f = b.array("facets/0/connectivity", DType::I32, &[1, 2], None)?;
    let ft = b.array("facets/0/tags", DType::I32, &[1], None)?;
    #[rustfmt::skip]
    let pts = [0., 0., 0.,  1., 0., 0.,  2., 0., 0.,  0., 1., 0.,  1., 1., 0.,  2., 1., 0.];
    b.fill_from(p, &pts)?;
    b.fill_from(c, conn)?;
    b.fill_from(t, &[0, 0])?;
    b.fill_from(f, &[0, 3])?;
    b.fill_from(ft, &[1])?;
    b.finish()
}

const CONN: [i32; 8] = [0, 1, 3, 4, 1, 2, 4, 5];

#[test]
fn every_embedded_schema_loads() {
    for s in crate::known_schemas() {
        assert!(spec_for(s).is_some(), "{s}");
    }
    assert!(
        spec_for("Mesh/1.4").is_some(),
        "newer minor reads leniently"
    );
    assert!(spec_for("Mesh/2.0").is_none());
}

#[test]
fn build_and_view() {
    let a = alloc();
    let m = two_quads(&a, &CONN).unwrap();
    let pts = m.array("points").unwrap().read().unwrap();
    let v = pts.view::<f64, 2>().unwrap();
    assert_eq!(v.shape(), &[6, 3]);
    assert_eq!(v[[5, 0]], 2.0);
    assert!(pts.view::<f64, 1>().is_err());
    assert!(pts.as_slice::<i32>().is_err());
    assert!(m.array("points").unwrap().segment().is_sealed());
    assert_eq!(m.array("points").unwrap().offset() % 64, 0);
    m.check::<types::Mesh>().unwrap();
    assert!(m.check::<types::Field>().is_err());
}

#[test]
fn index_out_of_range() {
    let a = alloc();
    let mut conn = CONN;
    conn[5] = 6;
    let e = two_quads(&a, &conn).unwrap_err();
    assert_eq!(e.code(), codes::PXF_INDEX_RANGE);
    assert!(matches!(
        e,
        PxfError::IndexRange {
            position: 5,
            value: 6,
            bound: 6,
            ..
        }
    ));
}

#[test]
fn missing_required_array_and_unit() {
    let a = alloc();
    let b = PxfBuilder::of::<types::Mesh>(&a, mesh_meta());
    assert_eq!(b.finish().unwrap_err().code(), codes::PXF_MISSING_ARRAY);

    let mut b = PxfBuilder::of::<types::Mesh>(&a, mesh_meta());
    b.array("points", DType::F64, &[1, 3], None).unwrap();
    assert_eq!(b.finish().unwrap_err().code(), codes::PXF_UNIT_MISSING);

    // A per-instance array needs its siblings: tags without connectivity
    // is fine, but cell_tags must agree with connectivity rows.
    let mut b = PxfBuilder::of::<types::Mesh>(&a, mesh_meta());
    b.array("points", DType::F64, &[4, 3], unit("m")).unwrap();
    b.array("blocks/0/connectivity", DType::I32, &[1, 4], None)
        .unwrap();
    b.array("blocks/0/cell_tags", DType::I32, &[2], None)
        .unwrap();
    let e = b.finish().unwrap_err();
    assert_eq!(e.code(), codes::PXF_SHAPE);
    assert!(e.to_string().contains("blocks/0/connectivity"), "{e}");
}

#[test]
fn wrong_dtype_rank_fixed_size_and_unknown_array() {
    let a = alloc();
    let mut b = PxfBuilder::of::<types::Mesh>(&a, mesh_meta());
    b.array("points", DType::F32, &[1, 3], unit("m")).unwrap();
    assert_eq!(b.finish().unwrap_err().code(), codes::PXF_DTYPE);

    let mut b = PxfBuilder::of::<types::Mesh>(&a, mesh_meta());
    b.array("points", DType::F64, &[1, 2], unit("m")).unwrap();
    assert_eq!(b.finish().unwrap_err().code(), codes::PXF_SHAPE);

    let mut b = PxfBuilder::of::<types::Mesh>(&a, mesh_meta());
    b.array("points", DType::F64, &[1, 3], unit("m")).unwrap();
    b.array("extra", DType::F64, &[1], unit("m")).unwrap();
    assert_eq!(b.finish().unwrap_err().code(), codes::PXF_SCHEMA);

    let mut b = PxfBuilder::of::<types::Mesh>(&a, json!({"dim": 9}));
    b.array("points", DType::F64, &[1, 3], unit("m")).unwrap();
    assert_eq!(b.finish().unwrap_err().code(), codes::PXF_SCHEMA);

    let mut b = PxfBuilder::of::<types::Mesh>(&a, mesh_meta());
    assert!(b.array("Bad/Path", DType::F64, &[1], None).is_err());
}

#[test]
fn csr_offsets_and_meta_symbols() {
    let a = alloc();
    let make = |indptr: &[i64], indices: &[i32], ncols: u64| {
        let mut b = PxfBuilder::of::<types::CsrMatrix>(&a, json!({"shape": [2, ncols]}));
        let p = b
            .array("indptr", DType::I64, &[indptr.len()], None)
            .unwrap();
        let i = b
            .array("indices", DType::I32, &[indices.len()], None)
            .unwrap();
        let d = b
            .array("data", DType::F64, &[indices.len()], unit("Pa"))
            .unwrap();
        b.fill_from(p, indptr).unwrap();
        b.fill_from(i, indices).unwrap();
        b.fill_from(d, &vec![1.0; indices.len()]).unwrap();
        b.finish()
    };
    make(&[0, 1, 3], &[0, 0, 1], 2).unwrap();
    assert_eq!(
        make(&[0, 2, 1], &[0, 0, 1], 2).unwrap_err().code(),
        codes::PXF_SHAPE
    );
    assert_eq!(
        make(&[0, 1, 2], &[0, 0, 1], 2).unwrap_err().code(),
        codes::PXF_SHAPE
    );
    assert_eq!(
        make(&[0, 1, 3], &[0, 0, 2], 2).unwrap_err().code(),
        codes::PXF_INDEX_RANGE
    );
    // n from meta must match indptr length.
    assert_eq!(
        make(&[0, 3], &[0, 0, 1], 2).unwrap_err().code(),
        codes::PXF_SHAPE
    );
    // More columns than an i32 index can address (D-076).
    assert_eq!(
        make(&[0, 1, 3], &[0, 0, 1], 1 << 32).unwrap_err().code(),
        codes::PXF_INDEX_OVERFLOW
    );
}

#[test]
fn rest_axes_for_value_shapes() {
    let a = alloc();
    let mut b = PxfBuilder::of::<types::Vector>(&a, json!({}));
    b.array("values", DType::F64, &[4, 3], unit("m")).unwrap();
    b.finish().unwrap();
    let mut b = PxfBuilder::of::<types::Vector>(&a, json!({}));
    b.array("values", DType::F64, &[], unit("m")).unwrap();
    assert_eq!(b.finish().unwrap_err().code(), codes::PXF_SHAPE);
}

#[test]
fn shm_round_trip_keeps_hash() {
    let a = alloc();
    let mut b = PxfBuilder::of::<types::Mesh>(&a, mesh_meta()).shared();
    let p = b.array("points", DType::F64, &[2, 3], unit("mm")).unwrap();
    b.fill_from(p, &[1., 2., 3., 4., 5., 6.]).unwrap();
    let m = b.finish().unwrap();
    let hdr = shm::encode_header(&m).unwrap();
    let r = hdr["arrays"]["points"]["ref"].as_str().unwrap();
    assert!(r.starts_with("shm://fem-"), "{r}");
    assert_eq!(hdr["arrays"]["points"]["nbytes"], 48);
    let table: HashMap<String, fem_shm::Segment> = shm::segments(&m)
        .into_iter()
        .map(|s| (shm::segment_name(&s), s))
        .collect();
    let m2 = shm::decode(&hdr, &table).unwrap();
    assert_eq!(m.content_hash(), m2.content_hash());

    let empty: HashMap<String, fem_shm::Segment> = HashMap::new();
    assert_eq!(
        shm::decode(&hdr, &empty).unwrap_err().code(),
        codes::PXF_BAD_REF
    );
    let mut bad = hdr.clone();
    bad["arrays"]["points"]["ref"] = json!(format!("{}1", r));
    assert_eq!(
        shm::decode(&bad, &table).unwrap_err().code(),
        codes::PXF_BAD_REF
    );
    let mut bad = hdr.clone();
    bad["arrays"]["points"]["device"] = json!("cuda:0");
    assert_eq!(
        shm::decode(&bad, &table).unwrap_err().code(),
        codes::PXF_SCHEMA
    );
    let mut bad = hdr.clone();
    bad["pxf_version"] = json!("2.0");
    assert_eq!(
        shm::decode(&bad, &table).unwrap_err().code(),
        codes::PXF_VERSION
    );
}

#[test]
fn bin_round_trip_and_corruption() {
    let a = alloc();
    let m = two_quads(&a, &CONN).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mesh.pxfb");
    bin::write(&m, &path).unwrap();
    let m2 = bin::map(&path, &a).unwrap();
    assert_eq!(m.content_hash(), m2.content_hash());
    assert_eq!(m2.header().producer.as_deref(), Some("test@1"));
    for arr in m2.arrays().values() {
        assert_eq!(arr.offset() % 64, 0);
        assert_eq!(arr.segment().backing(), fem_shm::BackingKind::File);
    }

    let bytes = std::fs::read(&path).unwrap();
    let flip = dir.path().join("flip.pxfb");
    let mut b2 = bytes.clone();
    let mid = b2.len() / 2;
    b2[mid] ^= 1;
    std::fs::write(&flip, &b2).unwrap();
    assert_eq!(
        bin::map(&flip, &a).unwrap_err().code(),
        codes::PXF_BIN_CORRUPT
    );
    // The header alone does not read the values.
    let mut b3 = bytes.clone();
    b3[bytes.len() - 40] ^= 1;
    std::fs::write(&flip, &b3).unwrap();
    assert!(bin::map(&flip, &a).is_err());
    for p in [&path, &flip] {
        let (h, arrays) = bin::head(p).unwrap();
        assert_eq!(&h, m.header());
        assert_eq!(arrays.len(), m.arrays().len());
        assert_eq!(&arrays["points"], m.array("points").unwrap().meta());
    }
    let short = dir.path().join("short.pxfb");
    std::fs::write(&short, &bytes[..bytes.len() - 40]).unwrap();
    assert_eq!(
        bin::map(&short, &a).unwrap_err().code(),
        codes::PXF_BIN_CORRUPT
    );
    std::fs::write(&short, b"PXFB").unwrap();
    assert_eq!(
        bin::map(&short, &a).unwrap_err().code(),
        codes::PXF_BIN_CORRUPT
    );
    assert_eq!(
        bin::head(&short).unwrap_err().code(),
        codes::PXF_BIN_CORRUPT
    );
}

#[cfg(feature = "hdf5")]
#[test]
fn hdf5_round_trip_keeps_hash() {
    use crate::hdf5::{H5Options, read, write};
    let a = alloc();
    let m = two_quads(&a, &CONN).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mesh.h5");
    write(&m, &path, &H5Options::default()).unwrap();
    let m2 = read(&path, &a).unwrap();
    assert_eq!(m.content_hash(), m2.content_hash());

    // shm -> HDF5 -> bin -> back, with compression and complex numbers.
    let mut b = PxfBuilder::of::<types::EigenResult>(&a, json!({"nev": 3}));
    let v = b.array("values", DType::C128, &[3], unit("s^-2")).unwrap();
    b.fill_from(v, &[[1.0f64, 0.5], [2.0, -1.0], [0.0, 3.0]])
        .unwrap();
    let f = b.finish().unwrap();
    let opts = H5Options {
        compression: Some(4),
        chunk_min: 1,
        ..H5Options::default()
    };
    write(&f, &path, &opts).unwrap();
    let f2 = read(&path, &a).unwrap();
    let (h, arrays) = crate::hdf5::head(&path, None).unwrap();
    assert_eq!(&h, f.header());
    assert_eq!(&arrays["values"], f.array("values").unwrap().meta());
    let bp = dir.path().join("f.pxfb");
    bin::write(&f2, &bp).unwrap();
    let f3 = bin::map(&bp, &a).unwrap();
    assert_eq!(f.content_hash(), f3.content_hash());
    assert_eq!(
        f3.array("values").unwrap().to_vec::<[f64; 2]>().unwrap()[1],
        [2.0, -1.0]
    );

    std::fs::write(&path, b"not hdf5").unwrap();
    assert_eq!(read(&path, &a).unwrap_err().code(), codes::PXF_HDF5);
}

#[test]
fn hash_depends_on_content() {
    let a = alloc();
    let m1 = two_quads(&a, &CONN).unwrap();
    let m2 = two_quads(&a, &CONN).unwrap();
    assert_eq!(m1.content_hash(), m2.content_hash());
    let mut c = CONN;
    c.swap(0, 1);
    let m3 = two_quads(&a, &c).unwrap();
    assert_ne!(m1.content_hash(), m3.content_hash());
}

#[test]
fn builder_misuse() {
    let a = alloc();
    let mut b = PxfBuilder::of::<types::Vector>(&a, json!({}));
    let s = b.array("values", DType::F64, &[2], unit("m")).unwrap();
    assert!(
        b.array("values", DType::F64, &[2], unit("m")).is_err(),
        "reserved twice"
    );
    assert_eq!(
        b.fill_from(s, &[1.0f64]).unwrap_err().code(),
        codes::PXF_SHAPE
    );
    assert_eq!(
        b.fill_from(s, &[1i32, 2]).unwrap_err().code(),
        codes::PXF_DTYPE
    );
    b.fill_from(s, &[1.0f64, 2.0]).unwrap();
    assert!(
        b.array("late", DType::F64, &[2], None).is_err(),
        "after first fill"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Connectivity is accepted exactly when every entry is below N.
    #[test]
    fn index_bounds(n in 1usize..20, conn in proptest::collection::vec(-2i32..25, 4..=4)) {
        let a = alloc();
        let mut b = PxfBuilder::of::<types::Mesh>(&a, mesh_meta());
        let p = b.array("points", DType::F64, &[n, 3], unit("m")).unwrap();
        let c = b.array("blocks/0/connectivity", DType::I32, &[1, 4], None).unwrap();
        b.fill_from(p, &vec![0.0; n * 3]).unwrap();
        b.fill_from(c, &conn).unwrap();
        let ok = conn.iter().all(|&v| v >= 0 && (v as usize) < n);
        prop_assert_eq!(b.finish().is_ok(), ok);
    }

    /// Two arrays sharing a symbol are accepted exactly when they agree.
    #[test]
    fn shape_symbols(c1 in 0usize..6, c2 in 0usize..6) {
        let a = alloc();
        let mut b = PxfBuilder::of::<types::Mesh>(&a, mesh_meta());
        b.array("points", DType::F64, &[1, 3], unit("m")).unwrap();
        b.array("blocks/0/connectivity", DType::I32, &[c1, 3], None).unwrap();
        b.array("blocks/0/cell_tags", DType::I32, &[c2], None).unwrap();
        b.array("blocks/1/cell_tags", DType::I32, &[c1 + 1], None).unwrap();
        prop_assert_eq!(b.finish().is_ok(), c1 == c2);
    }
}
