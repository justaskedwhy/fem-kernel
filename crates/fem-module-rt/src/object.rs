//! PXF objects on the module's side: read-only views of the inputs and
//! builders for the outputs. Headers are the ones of the shm encoding.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use crate::abi::HostCalls;
use crate::{Res, codes, fail};

/// Array element types a reference module reads or writes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DType {
    /// 64-bit float.
    F64,
    /// 32-bit integer (indices, D-076).
    I32,
    /// 64-bit integer (offsets, D-076).
    I64,
    /// Bytes.
    U8,
    /// Complex pairs of f64 (eigen results only, D-117).
    C128,
}

impl DType {
    /// Name in a header.
    pub fn name(self) -> &'static str {
        match self {
            DType::F64 => "f64",
            DType::I32 => "i32",
            DType::I64 => "i64",
            DType::U8 => "u8",
            DType::C128 => "c128",
        }
    }
}

struct Array<'a> {
    dtype: String,
    shape: Vec<usize>,
    unit: Option<String>,
    bytes: &'a [u8],
}

/// A read-only PXF object.
pub struct Obj<'a> {
    object_type: String,
    meta: Value,
    arrays: BTreeMap<String, Array<'a>>,
}

impl std::fmt::Debug for Obj<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Obj")
            .field("type", &self.object_type)
            .field("arrays", &self.arrays.keys())
            .finish()
    }
}

fn bad(msg: String) -> crate::ErrorObject {
    fail(codes::TRANSPORT_BAD_MESSAGE, msg)
}

impl<'a> Obj<'a> {
    /// Reads a header whose arrays live in the segments `find` knows.
    pub(crate) fn decode(header: &Value, find: &dyn Fn(&str) -> Option<&'a [u8]>) -> Res<Obj<'a>> {
        let mut arrays = BTreeMap::new();
        for (path, a) in header["arrays"].as_object().into_iter().flatten() {
            let r = a["ref"].as_str().unwrap_or_default();
            let (seg, off) = r
                .strip_prefix("shm://")
                .and_then(|r| r.rsplit_once('/'))
                .and_then(|(s, o)| Some((s, o.parse::<usize>().ok()?)))
                .ok_or_else(|| bad(format!("array {path}: cannot read ref {r:?}")))?;
            let shape: Vec<usize> = a["shape"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|v| v.as_u64().unwrap_or(0) as usize)
                .collect();
            let n = a["nbytes"].as_u64().unwrap_or(0) as usize;
            let bytes = if n == 0 {
                &[][..]
            } else {
                find(seg)
                    .and_then(|b| b.get(off..off.checked_add(n)?))
                    .ok_or_else(|| bad(format!("array {path}: {r} is not a buffer of this call")))?
            };
            arrays.insert(
                path.clone(),
                Array {
                    dtype: a["dtype"].as_str().unwrap_or_default().into(),
                    shape,
                    unit: a["unit"].as_str().map(str::to_string),
                    bytes,
                },
            );
        }
        Ok(Obj {
            object_type: header["type"].as_str().unwrap_or_default().into(),
            meta: header["meta"].clone(),
            arrays,
        })
    }

    /// PXF type name.
    pub fn object_type(&self) -> &str {
        &self.object_type
    }

    /// Metadata.
    pub fn meta(&self) -> &Value {
        &self.meta
    }

    /// True if the object has the array.
    pub fn has(&self, path: &str) -> bool {
        self.arrays.contains_key(path)
    }

    /// Paths of every array.
    pub fn paths(&self) -> impl Iterator<Item = &str> {
        self.arrays.keys().map(String::as_str)
    }

    /// Unit of an array.
    pub fn unit(&self, path: &str) -> Option<&str> {
        self.arrays.get(path)?.unit.as_deref()
    }

    /// Shape of an array.
    pub fn shape(&self, path: &str) -> Res<&[usize]> {
        self.get(path).map(|a| a.shape.as_slice())
    }

    fn get(&self, path: &str) -> Res<&Array<'a>> {
        self.arrays
            .get(path)
            .ok_or_else(|| bad(format!("{} has no array `{path}`", self.object_type)))
    }

    fn typed<T: bytemuck::Pod>(&self, path: &str, dtype: DType) -> Res<&'a [T]> {
        let a = self.get(path)?;
        if a.dtype != dtype.name() {
            return Err(bad(format!(
                "{} array `{path}` is {}, expected {}",
                self.object_type,
                a.dtype,
                dtype.name()
            )));
        }
        if a.bytes.is_empty() {
            return Ok(&[]);
        }
        bytemuck::try_cast_slice(a.bytes).map_err(|e| bad(format!("array `{path}`: {e}")))
    }

    /// An f64 array.
    pub fn f64(&self, path: &str) -> Res<&'a [f64]> {
        self.typed(path, DType::F64)
    }

    /// An i32 array.
    pub fn i32(&self, path: &str) -> Res<&'a [i32]> {
        self.typed(path, DType::I32)
    }

    /// An i64 array.
    pub fn i64(&self, path: &str) -> Res<&'a [i64]> {
        self.typed(path, DType::I64)
    }

    /// A complex array (eigen results only).
    pub fn c128(&self, path: &str) -> Res<&'a [[f64; 2]]> {
        self.typed(path, DType::C128)
    }
}

enum Data {
    F64(Vec<f64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    C128(Vec<[f64; 2]>),
}

impl Data {
    fn bytes(&self) -> &[u8] {
        match self {
            Data::F64(v) => bytemuck::cast_slice(v),
            Data::I32(v) => bytemuck::cast_slice(v),
            Data::I64(v) => bytemuck::cast_slice(v),
            Data::C128(v) => bytemuck::cast_slice(v),
        }
    }

    fn dtype(&self) -> DType {
        match self {
            Data::F64(_) => DType::F64,
            Data::I32(_) => DType::I32,
            Data::I64(_) => DType::I64,
            Data::C128(_) => DType::C128,
        }
    }
}

struct OutArray {
    path: String,
    shape: Vec<usize>,
    unit: Option<String>,
    data: Data,
}

/// A PXF object a module makes.
pub struct Out {
    object_type: String,
    meta: Value,
    arrays: Vec<OutArray>,
}

impl std::fmt::Debug for Out {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Out")
            .field("type", &self.object_type)
            .field("meta", &self.meta)
            .finish()
    }
}

impl Out {
    /// An object of a PXF type, version 1.0.
    pub fn new(object_type: &str, meta: Value) -> Out {
        Out {
            object_type: object_type.into(),
            meta,
            arrays: Vec::new(),
        }
    }

    /// A `Vector` without unit.
    pub fn vector(values: Vec<f64>) -> Out {
        let n = values.len();
        Out::new("Vector", json!({})).f64("values", &[n], Some("1"), values)
    }

    /// PXF type name.
    pub fn object_type(&self) -> &str {
        &self.object_type
    }

    fn add(mut self, path: &str, shape: &[usize], unit: Option<&str>, data: Data) -> Out {
        debug_assert_eq!(
            shape.iter().product::<usize>()
                * match data.dtype() {
                    DType::F64 | DType::I64 => 8,
                    DType::I32 => 4,
                    DType::U8 => 1,
                    DType::C128 => 16,
                },
            data.bytes().len(),
            "array {path}: shape does not fit the data"
        );
        self.arrays.push(OutArray {
            path: path.into(),
            shape: shape.into(),
            unit: unit.map(str::to_string),
            data,
        });
        self
    }

    /// Adds an f64 array.
    pub fn f64(self, path: &str, shape: &[usize], unit: Option<&str>, v: Vec<f64>) -> Out {
        self.add(path, shape, unit, Data::F64(v))
    }

    /// Adds an i32 array.
    pub fn i32(self, path: &str, shape: &[usize], v: Vec<i32>) -> Out {
        self.add(path, shape, None, Data::I32(v))
    }

    /// Adds an i64 array.
    pub fn i64(self, path: &str, shape: &[usize], v: Vec<i64>) -> Out {
        self.add(path, shape, None, Data::I64(v))
    }

    /// Adds a complex array.
    pub fn c128(self, path: &str, shape: &[usize], unit: Option<&str>, v: Vec<[f64; 2]>) -> Out {
        self.add(path, shape, unit, Data::C128(v))
    }

    /// Copies the arrays into one kernel buffer and gives the header.
    pub(crate) fn write(self, host: &dyn HostCalls) -> Res<Value> {
        let mut total = 0usize;
        let offsets: Vec<usize> = self
            .arrays
            .iter()
            .map(|a| {
                let at = total.next_multiple_of(64);
                total = at + a.data.bytes().len();
                at
            })
            .collect();
        let name = if total == 0 {
            String::new()
        } else {
            host.alloc(total, &mut |buf| {
                for (a, &at) in self.arrays.iter().zip(&offsets) {
                    let b = a.data.bytes();
                    buf[at..at + b.len()].copy_from_slice(b);
                }
            })?
        };
        let mut arrays = Map::new();
        for (a, at) in self.arrays.iter().zip(offsets) {
            let mut m = json!({
                "dtype": a.data.dtype().name(),
                "shape": a.shape,
                "nbytes": a.data.bytes().len(),
                "ref": format!("shm://{name}/{at}"),
            });
            if let Some(u) = &a.unit {
                m["unit"] = json!(u);
            }
            arrays.insert(a.path.clone(), m);
        }
        Ok(json!({
            "pxf_version": "1.0",
            "type": self.object_type,
            "schema": format!("{}/1.0", self.object_type),
            "meta": self.meta,
            "arrays": arrays,
        }))
    }
}

/// The nodes of each cell, whatever way the map stores them.
#[derive(Debug)]
pub struct CellNodes<'a> {
    all: &'a [i32],
    offsets: Option<&'a [i64]>,
    width: usize,
}

impl<'a> CellNodes<'a> {
    /// Reads a `DofMap`.
    pub fn read(o: &Obj<'a>) -> Res<CellNodes<'a>> {
        if o.has("cell_nodes") {
            return Ok(CellNodes {
                all: o.i32("cell_nodes")?,
                offsets: None,
                width: o.shape("cell_nodes")?[1],
            });
        }
        Ok(CellNodes {
            all: o.i32("nodes")?,
            offsets: Some(o.i64("offsets")?),
            width: 0,
        })
    }

    /// Those of cell `c`, over all blocks.
    pub fn cell(&self, c: usize) -> &'a [i32] {
        match self.offsets {
            Some(o) => &self.all[o[c] as usize..o[c + 1] as usize],
            None => &self.all[c * self.width..(c + 1) * self.width],
        }
    }

    /// Those of all cells together; one that cells share counts for each.
    pub fn count(&self) -> usize {
        self.all.len()
    }
}
