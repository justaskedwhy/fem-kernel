//! The HDF5 encoding (spec, encoding A): T0 file exchange, user-facing
//! output and saved runs.
//!
//! ```text
//! /                               attrs: pxf_version, producer
//! /objects/<name>/                attrs: type, schema, meta (JSON string)
//! /objects/<name>/points          dataset (N, 3) float64, attr unit
//! /objects/<name>/blocks/0/connectivity   dataset (C, k) int32
//! ```
//!
//! Complex arrays are stored as real datasets with a trailing axis of 2
//! (re, im) and an attribute `pxf_dtype = "c64" | "c128"` (D-118).

use std::collections::BTreeMap;
use std::path::Path;

use ::hdf5 as h5;
use fem_shm::Allocator;
use fem_units::Unit;
use h5::types::{FloatSize, IntSize, TypeDescriptor, VarLenUnicode};

use crate::{ArrayMeta, DType, Header, PxfBuilder, PxfError, PxfObject, Result};

/// The version of the HDF5 library in use.
pub fn library_version() -> String {
    let (a, b, c) = h5::library_version();
    format!("{a}.{b}.{c}")
}

/// How to write a file.
#[derive(Clone, Debug)]
pub struct H5Options {
    /// Group name under `/objects/`. Default: the type name in lower case.
    pub name: Option<String>,
    /// gzip level 1-9 for arrays at least [`H5Options::chunk_min`] bytes;
    /// `None` = no compression.
    pub compression: Option<u8>,
    /// Arrays at least this big are chunked (needed for compression).
    pub chunk_min: usize,
}

impl Default for H5Options {
    fn default() -> Self {
        H5Options {
            name: None,
            compression: None,
            chunk_min: 1 << 20,
        }
    }
}

fn h5err(e: h5::Error) -> PxfError {
    PxfError::Hdf5(e.to_string())
}

fn vstr(s: &str) -> Result<VarLenUnicode> {
    s.parse::<VarLenUnicode>()
        .map_err(|e| PxfError::Hdf5(e.to_string()))
}

fn put_attr(loc: &h5::Location, name: &str, value: &str) -> Result<()> {
    let v = vstr(value)?;
    loc.new_attr::<VarLenUnicode>()
        .shape(())
        .create(name)
        .and_then(|a| a.write_scalar(&v))
        .map_err(h5err)
}

fn get_attr(loc: &h5::Location, name: &str) -> Result<Option<String>> {
    if !loc.attr_names().map_err(h5err)?.iter().any(|n| n == name) {
        return Ok(None);
    }
    let v: VarLenUnicode = loc
        .attr(name)
        .and_then(|a| a.read_scalar())
        .map_err(h5err)?;
    Ok(Some(v.as_str().to_string()))
}

/// Opens a file without HDF5's file lock. The lock belongs to the open file,
/// which a module process started at that moment inherits: it would keep the
/// file locked after we closed it. A run has one writer, so the lock guards
/// nothing. (Needs HDF5 1.10.7 or newer.)
fn open(path: &Path, mode: h5::file::OpenMode) -> h5::Result<h5::File> {
    h5::FileBuilder::new()
        .with_fapl(|p| p.file_locking(false))
        .open_as(path, mode)
}

/// Writes one object to a new file (replacing any file at `path`).
pub fn write(obj: &PxfObject, path: &Path, opts: &H5Options) -> Result<()> {
    let file = open(path, h5::file::OpenMode::Create).map_err(h5err)?;
    put_attr(&file, "pxf_version", &obj.header().pxf_version)?;
    if let Some(p) = &obj.header().producer {
        put_attr(&file, "producer", p)?;
    }
    let objects = file.create_group("objects").map_err(h5err)?;
    write_group(&objects, obj, opts)?;
    file.close().map_err(h5err)?;
    Ok(())
}

/// Adds one object to a file, creating the file when it does not exist
/// (fem-plan's `results.h5`: one group per output). A group of the same
/// name must not exist yet.
pub fn append(obj: &PxfObject, path: &Path, opts: &H5Options) -> Result<()> {
    append_all(&[(obj, opts.clone())], path)
}

/// Marks a file with a text attribute on its root group, replacing an
/// older one of that name.
pub fn mark(path: &Path, name: &str, value: &str) -> Result<()> {
    let file = open(path, h5::file::OpenMode::Append).map_err(h5err)?;
    if file.attr_names().map_err(h5err)?.iter().any(|n| n == name) {
        file.delete_attr(name).map_err(h5err)?;
    }
    put_attr(&file, name, value)?;
    file.close().map_err(h5err)
}

/// The text attribute `name` of a file's root group.
pub fn marked(path: &Path, name: &str) -> Result<Option<String>> {
    let file = open(path, h5::file::OpenMode::Read).map_err(h5err)?;
    get_attr(&file, name)
}

/// Adds several objects in one open of the file (each with its own
/// options, e.g. its group name), creating the file when needed. Every
/// HDF5 handle is dropped before the file closes, so it closes at once.
pub fn append_all(items: &[(&PxfObject, H5Options)], path: &Path) -> Result<()> {
    let fresh = !path.exists();
    let file = if fresh {
        open(path, h5::file::OpenMode::Create)
    } else {
        open(path, h5::file::OpenMode::Append)
    }
    .map_err(h5err)?;
    if let (true, Some((first, _))) = (fresh, items.first()) {
        put_attr(&file, "pxf_version", &first.header().pxf_version)?;
        if let Some(p) = &first.header().producer {
            put_attr(&file, "producer", p)?;
        }
    }
    {
        let objects = if file.link_exists("objects") {
            file.group("objects")
        } else {
            file.create_group("objects")
        }
        .map_err(h5err)?;
        for (obj, opts) in items {
            write_group(&objects, obj, opts)?;
        }
    }
    file.close().map_err(h5err)?;
    Ok(())
}

/// Names of the objects in a file, in the file's order.
pub fn names(path: &Path) -> Result<Vec<String>> {
    let file = open(path, h5::file::OpenMode::Read).map_err(h5err)?;
    let g = file.group("objects").map_err(h5err)?;
    g.member_names().map_err(h5err)
}

fn write_group(objects: &h5::Group, obj: &PxfObject, opts: &H5Options) -> Result<()> {
    let name = opts
        .name
        .clone()
        .unwrap_or_else(|| obj.object_type().to_lowercase());
    let group = objects.create_group(&name).map_err(h5err)?;
    put_attr(&group, "type", &obj.header().object_type)?;
    put_attr(&group, "schema", &obj.header().schema)?;
    put_attr(&group, "meta", &obj.header().meta.to_string())?;
    for (p, a) in obj.arrays() {
        let mut parts: Vec<&str> = p.as_str().split('/').collect();
        let leaf = parts.pop().expect("paths are not empty");
        let mut g = group.clone();
        for part in parts {
            g = if g.link_exists(part) {
                g.group(part)
            } else {
                g.create_group(part)
            }
            .map_err(h5err)?;
        }
        let r = a.read()?;
        let mut shape: Vec<usize> = a.shape().to_vec();
        if matches!(a.dtype(), DType::C64 | DType::C128) {
            shape.push(2);
        }
        let mut b = g.new_dataset_builder();
        if a.meta().nbytes() >= opts.chunk_min && !a.is_empty() {
            let mut chunk = shape.clone();
            // Chunk along the first axis, about 1 MiB per chunk.
            let row: usize = shape[1..].iter().product::<usize>().max(1) * a.dtype().size();
            chunk[0] = ((1usize << 20) / row).clamp(1, shape[0]);
            b = b.chunk(chunk);
            if let Some(level) = opts.compression {
                b = b.deflate(level);
            }
        }
        macro_rules! put {
            ($t:ty) => {{
                let ds = b
                    .empty::<$t>()
                    .shape(shape.clone())
                    .create(leaf)
                    .map_err(h5err)?;
                ds.write_raw(bytemuck::cast_slice::<u8, $t>(r.bytes()))
                    .map_err(h5err)?;
                ds
            }};
        }
        let ds = match a.dtype() {
            DType::F64 | DType::C128 => put!(f64),
            DType::F32 | DType::C64 => put!(f32),
            DType::I64 => put!(i64),
            DType::I32 => put!(i32),
            DType::U32 => put!(u32),
            DType::U8 => put!(u8),
        };
        if matches!(a.dtype(), DType::C64 | DType::C128) {
            put_attr(&ds, "pxf_dtype", a.dtype().name())?;
        }
        if let Some(u) = a.unit() {
            put_attr(&ds, "unit", &u.canonical())?;
        }
    }
    Ok(())
}

/// Reads the only object in a file (or the first by name).
pub fn read(path: &Path, alloc: &Allocator) -> Result<PxfObject> {
    read_named(path, None, alloc)
}

/// Reads the object `/objects/<name>`, or the first one if `name` is `None`.
pub fn read_named(path: &Path, name: Option<&str>, alloc: &Allocator) -> Result<PxfObject> {
    let file = open(path, h5::file::OpenMode::Read).map_err(h5err)?;
    let (name, group) = object_in(path, &file, name)?;
    let header = header_of(&file, &group, &name)?;
    let schema = header.schema.as_str();
    let mut builder = PxfBuilder::new(alloc, schema, header.meta);
    if let Some(p) = header.producer {
        builder = builder.producer(p);
    }
    let mut datasets = Vec::new();
    collect(&group, "", &mut datasets)?;
    let mut slots = Vec::new();
    for (path, ds) in &datasets {
        let ArrayMeta { dtype, shape, unit } = meta_of(path, ds)?;
        slots.push((builder.array(path, dtype, &shape, unit)?, dtype));
    }
    for ((slot, dtype), (path, ds)) in slots.into_iter().zip(&datasets) {
        let mut res = Ok(0);
        macro_rules! get {
            ($t:ty) => {
                builder.fill(slot, |w: &mut [$t]| res = ds.read_into_raw::<$t>(w))?
            };
        }
        match dtype {
            DType::F64 => get!(f64),
            DType::F32 => get!(f32),
            DType::I64 => get!(i64),
            DType::I32 => get!(i32),
            DType::U32 => get!(u32),
            DType::U8 => get!(u8),
            DType::C128 => builder.fill(slot, |w: &mut [[f64; 2]]| {
                res = ds.read_into_raw::<f64>(bytemuck::cast_slice_mut(w))
            })?,
            DType::C64 => builder.fill(slot, |w: &mut [[f32; 2]]| {
                res = ds.read_into_raw::<f32>(bytemuck::cast_slice_mut(w))
            })?,
        }
        res.map_err(|e| PxfError::Hdf5(format!("{path}: {e}")))?;
    }
    builder.finish()
}

/// The header and the arrays of the object [`read_named`] reads, without
/// their values.
pub fn head(path: &Path, name: Option<&str>) -> Result<(Header, BTreeMap<String, ArrayMeta>)> {
    let file = open(path, h5::file::OpenMode::Read).map_err(h5err)?;
    let (name, group) = object_in(path, &file, name)?;
    let mut datasets = Vec::new();
    collect(&group, "", &mut datasets)?;
    let arrays = datasets
        .iter()
        .map(|(p, ds)| Ok((p.clone(), meta_of(p, ds)?)));
    let arrays = arrays.collect::<Result<_>>()?;
    Ok((header_of(&file, &group, &name)?, arrays))
}

/// The object `/objects/<name>`, or the first one, with its name.
fn object_in(path: &Path, file: &h5::File, name: Option<&str>) -> Result<(String, h5::Group)> {
    let objects = file
        .group("objects")
        .map_err(|_| PxfError::Hdf5(format!("{}: no /objects group", path.display())))?;
    let name = match name {
        Some(n) => n.to_string(),
        None => objects
            .member_names()
            .map_err(h5err)?
            .into_iter()
            .next()
            .ok_or_else(|| PxfError::Hdf5(format!("{}: /objects is empty", path.display())))?,
    };
    let group = objects.group(&name).map_err(h5err)?;
    Ok((name, group))
}

fn header_of(file: &h5::File, group: &h5::Group, name: &str) -> Result<Header> {
    let need = |k: &str| -> Result<String> {
        get_attr(group, k)?
            .ok_or_else(|| PxfError::Hdf5(format!("/objects/{name} has no `{k}` attribute")))
    };
    let schema = need("schema")?;
    let meta: serde_json::Value = serde_json::from_str(&need("meta")?)
        .map_err(|e| PxfError::Hdf5(format!("meta is not JSON: {e}")))?;
    let mut h = Header::new(&schema, meta);
    h.producer = get_attr(file, "producer")?;
    if let Some(v) = get_attr(file, "pxf_version")?.filter(|v| v.split('.').next() != Some("1")) {
        return Err(PxfError::Version {
            found: v,
            supported: "1.x",
        });
    }
    Ok(h)
}

/// Type, shape and unit of a dataset.
fn meta_of(path: &str, ds: &h5::Dataset) -> Result<ArrayMeta> {
    let dtype = match get_attr(ds, "pxf_dtype")? {
        Some(d) => DType::parse(&d)
            .ok_or_else(|| PxfError::Hdf5(format!("{path}: unknown pxf_dtype {d}")))?,
        None => dtype_of(ds, path)?,
    };
    let mut shape = ds.shape();
    if matches!(dtype, DType::C64 | DType::C128) && shape.pop() != Some(2) {
        return Err(PxfError::Hdf5(format!(
            "{path}: complex data needs a last axis of 2"
        )));
    }
    let unit = match get_attr(ds, "unit")? {
        Some(u) => Some(
            Unit::parse(&u)
                .map_err(|e| PxfError::schema("PXF", format!("array `{path}`: unit `{u}`: {e}")))?,
        ),
        None => None,
    };
    Ok(ArrayMeta {
        dtype,
        shape: shape.into(),
        unit,
    })
}

/// Type, shape and unit of any dataset in a file, by its path.
pub fn head_dataset(path: &Path, name: &str) -> Result<ArrayMeta> {
    let file = open(path, h5::file::OpenMode::Read).map_err(h5err)?;
    meta_of(name, &dataset_in(&file, name)?)
}

fn dataset_in(file: &h5::File, name: &str) -> Result<h5::Dataset> {
    file.dataset(name)
        .map_err(|_| PxfError::Hdf5(format!("there is no dataset {name}")))
}

/// The numbers of any dataset in a file, by its path.
pub fn read_dataset(path: &Path, name: &str) -> Result<Vec<f64>> {
    let file = open(path, h5::file::OpenMode::Read).map_err(h5err)?;
    let ds = dataset_in(&file, name)?;
    macro_rules! get {
        ($t:ty) => {
            ds.read_raw::<$t>()
                .map_err(h5err)?
                .into_iter()
                .map(|x| x as f64)
                .collect()
        };
    }
    Ok(match dtype_of(&ds, name)? {
        DType::F64 => ds.read_raw::<f64>().map_err(h5err)?,
        DType::F32 => get!(f32),
        DType::I64 => get!(i64),
        DType::I32 => get!(i32),
        DType::U32 => get!(u32),
        _ => get!(u8),
    })
}

fn collect(g: &h5::Group, prefix: &str, out: &mut Vec<(String, h5::Dataset)>) -> Result<()> {
    let mut names = g.member_names().map_err(h5err)?;
    names.sort();
    for n in names {
        let path = if prefix.is_empty() {
            n.clone()
        } else {
            format!("{prefix}/{n}")
        };
        match g.dataset(&n) {
            Ok(ds) => out.push((path, ds)),
            Err(_) => collect(&g.group(&n).map_err(h5err)?, &path, out)?,
        }
    }
    Ok(())
}

fn dtype_of(ds: &h5::Dataset, path: &str) -> Result<DType> {
    let d = ds.dtype().and_then(|t| t.to_descriptor()).map_err(h5err)?;
    Ok(match d {
        TypeDescriptor::Float(FloatSize::U8) => DType::F64,
        TypeDescriptor::Float(FloatSize::U4) => DType::F32,
        TypeDescriptor::Integer(IntSize::U8) => DType::I64,
        TypeDescriptor::Integer(IntSize::U4) => DType::I32,
        TypeDescriptor::Unsigned(IntSize::U4) => DType::U32,
        TypeDescriptor::Unsigned(IntSize::U1) => DType::U8,
        other => {
            return Err(PxfError::Hdf5(format!(
                "{path}: element type {other:?} is not a PXF dtype"
            )));
        }
    })
}
