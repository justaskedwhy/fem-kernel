//! Header, arrays and finished objects.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::OnceLock;

use fem_ids::Hash256;
use fem_shm::{ReadGuard, Segment};
use fem_units::Unit;
use ndarray::{ArrayView, ArrayViewD, Dim, Dimension, IxDyn};
use serde_json::{Value, json};
use smallvec::SmallVec;

use crate::{DType, Element, PxfError, Result};

/// The PXF format version this kernel writes.
pub const PXF_VERSION: &str = "1.0";

/// Dimensions of one array, e.g. `[10201, 3]` for points.
pub type Shape = SmallVec<[usize; 4]>;

/// A checked array path: parts of `a-z`, `0-9` and `_`, joined by `/`
/// (`points`, `blocks/0/connectivity`).
#[derive(Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ArrayPath(String);

impl ArrayPath {
    /// Checks and wraps a path.
    pub fn new(path: &str) -> Result<ArrayPath> {
        let ok = !path.is_empty()
            && path.split('/').all(|part| {
                !part.is_empty()
                    && part
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
            });
        if ok {
            Ok(ArrayPath(path.to_string()))
        } else {
            Err(PxfError::schema(
                "PXF",
                format!("array path `{path}` must be parts of a-z, 0-9 and _ joined by /"),
            ))
        }
    }

    /// The path as text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ArrayPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl fmt::Debug for ArrayPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0, f)
    }
}

impl std::borrow::Borrow<str> for ArrayPath {
    fn borrow(&self) -> &str {
        &self.0
    }
}

/// What an array holds: element type, shape and unit.
#[derive(Clone, Debug, PartialEq)]
pub struct ArrayMeta {
    /// Element type.
    pub dtype: DType,
    /// Shape, row-major.
    pub shape: Shape,
    /// Unit (D-015); `None` for indices and tags.
    pub unit: Option<Unit>,
}

impl ArrayMeta {
    /// Number of elements.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// True when the array has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Size in bytes.
    pub fn nbytes(&self) -> usize {
        self.len() * self.dtype.size()
    }

    /// The meta as it appears in a header (without the reference).
    pub(crate) fn to_json(&self) -> serde_json::Map<String, Value> {
        let mut m = serde_json::Map::new();
        m.insert("dtype".into(), json!(self.dtype.name()));
        m.insert("shape".into(), json!(self.shape.as_slice()));
        if let Some(u) = self.unit {
            m.insert("unit".into(), json!(u.canonical()));
        }
        m
    }
}

/// One array: a window into a [`Segment`]. Cloning is cheap (it clones the
/// segment handle, not the bytes).
#[derive(Clone)]
pub struct PxfArray {
    meta: ArrayMeta,
    seg: Segment,
    offset: usize,
}

impl fmt::Debug for PxfArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PxfArray")
            .field("meta", &self.meta)
            .field("segment", &self.seg.id())
            .field("offset", &self.offset)
            .finish()
    }
}

impl PxfArray {
    /// Wraps a window of a segment. Checks that the window fits and that
    /// the offset is a multiple of 64.
    pub fn new(meta: ArrayMeta, seg: Segment, offset: usize) -> Result<PxfArray> {
        let fits = offset
            .checked_add(meta.nbytes())
            .is_some_and(|end| end <= seg.len());
        if offset % fem_shm::ALIGN != 0 || !fits {
            return Err(PxfError::BadRef {
                reference: format!("segment {} offset {offset}", seg.id()),
                message: format!(
                    "{} bytes at offset {offset} do not fit a {}-byte segment at a 64-byte boundary",
                    meta.nbytes(),
                    seg.len()
                ),
            });
        }
        Ok(PxfArray { meta, seg, offset })
    }

    /// A finished, sealed array holding a copy of `data`, in its own
    /// segment from `alloc` (shared memory when `shared`, so a T1 module
    /// can map it). For kernel tables that are not part of a PXF object
    /// (topology, dof maps) but must live in budgeted, shareable memory.
    pub fn from_slice<T: Element>(
        alloc: &fem_shm::Allocator,
        shared: bool,
        shape: &[usize],
        unit: Option<Unit>,
        data: &[T],
    ) -> Result<PxfArray> {
        let meta = ArrayMeta {
            dtype: T::DTYPE,
            shape: Shape::from_slice(shape),
            unit,
        };
        if meta.len() != data.len() {
            return Err(PxfError::Shape {
                path: String::new(),
                message: format!("{} values for shape {shape:?}", data.len()),
            });
        }
        let seg = alloc.alloc(fem_shm::SegmentSpec {
            bytes: meta.nbytes(),
            backing: if shared {
                fem_shm::Backing::Shared
            } else {
                fem_shm::Backing::Heap
            },
        })?;
        {
            let mut w = seg.try_write().ok_or_else(|| PxfError::BadRef {
                reference: format!("segment {}", seg.id()),
                message: "a new segment is busy".into(),
            })?;
            w.window_mut::<T>(0, data.len())?.copy_from_slice(data);
        }
        seal(&seg)?;
        PxfArray::new(meta, seg, 0)
    }

    /// The same bytes seen with another shape of the same length (no copy).
    pub fn reshaped(&self, shape: &[usize]) -> Result<PxfArray> {
        let meta = ArrayMeta {
            dtype: self.meta.dtype,
            shape: Shape::from_slice(shape),
            unit: self.meta.unit,
        };
        if meta.len() != self.meta.len() {
            return Err(PxfError::Shape {
                path: String::new(),
                message: format!("{:?} cannot hold {} values", shape, self.meta.len()),
            });
        }
        PxfArray::new(meta, self.seg.clone(), self.offset)
    }

    /// Element type, shape and unit.
    pub fn meta(&self) -> &ArrayMeta {
        &self.meta
    }

    /// Element type.
    pub fn dtype(&self) -> DType {
        self.meta.dtype
    }

    /// Shape.
    pub fn shape(&self) -> &[usize] {
        &self.meta.shape
    }

    /// Unit.
    pub fn unit(&self) -> Option<Unit> {
        self.meta.unit
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.meta.len()
    }

    /// True when the array has no elements.
    pub fn is_empty(&self) -> bool {
        self.meta.is_empty()
    }

    /// The segment that holds the bytes.
    pub fn segment(&self) -> &Segment {
        &self.seg
    }

    /// Byte offset in the segment (a multiple of 64).
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Takes a read lease and returns a handle to the numbers. Fails only
    /// while a writer holds the segment (never for a finished object, whose
    /// segments are sealed).
    pub fn read(&self) -> Result<ArrayRead> {
        let guard = self.seg.try_read().ok_or_else(|| PxfError::BadRef {
            reference: format!("segment {}", self.seg.id()),
            message: "a writer holds the segment".into(),
        })?;
        Ok(ArrayRead {
            guard,
            offset: self.offset,
            meta: self.meta.clone(),
        })
    }

    /// Copies the numbers out. For tests and small arrays.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        Ok(self.read()?.as_slice::<T>()?.to_vec())
    }
}

/// A read lease on one array. The slices and views it hands out cannot
/// outlive it.
#[derive(Debug)]
pub struct ArrayRead {
    guard: ReadGuard,
    offset: usize,
    meta: ArrayMeta,
}

impl ArrayRead {
    /// The raw bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.guard.bytes()[self.offset..self.offset + self.meta.nbytes()]
    }

    /// The numbers as a flat slice. Fails if `T` is not the array's dtype.
    pub fn as_slice<T: Element>(&self) -> Result<&[T]> {
        if T::DTYPE != self.meta.dtype {
            return Err(PxfError::Dtype {
                path: String::new(),
                expected: T::DTYPE,
                found: self.meta.dtype,
            });
        }
        Ok(self.guard.window::<T>(self.offset, self.meta.len())?)
    }

    /// An n-dimensional view of any rank.
    pub fn view_dyn<T: Element>(&self) -> Result<ArrayViewD<'_, T>> {
        let s = self.as_slice::<T>()?;
        ArrayView::from_shape(IxDyn(&self.meta.shape), s).map_err(|e| PxfError::Shape {
            path: String::new(),
            message: e.to_string(),
        })
    }

    /// A view of fixed rank `N`, e.g. `view::<f64, 2>()` gives an
    /// `ArrayView2<f64>`. Fails if the rank or dtype is wrong.
    pub fn view<T: Element, const N: usize>(&self) -> Result<ArrayView<'_, T, Dim<[usize; N]>>>
    where
        Dim<[usize; N]>: Dimension,
    {
        let rank = self.meta.shape.len();
        self.view_dyn::<T>()?
            .into_dimensionality::<Dim<[usize; N]>>()
            .map_err(|_| PxfError::Shape {
                path: String::new(),
                message: format!("array has rank {rank}, viewed as rank {N}"),
            })
    }

    /// Element type, shape and unit.
    pub fn meta(&self) -> &ArrayMeta {
        &self.meta
    }
}

/// The JSON header of an object.
#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    /// `"1.0"`.
    pub pxf_version: String,
    /// `"Mesh"`, `"CsrMatrix"`, ...
    pub object_type: String,
    /// `"Mesh/1.0"`.
    pub schema: String,
    /// Checked against the schema.
    pub meta: Value,
    /// `"org.example.quadtree_mesher@0.3.1"`.
    pub producer: Option<String>,
}

impl Header {
    /// A header for a schema id such as `Mesh/1.0`.
    pub fn new(schema: &str, meta: Value) -> Header {
        Header {
            pxf_version: PXF_VERSION.into(),
            object_type: schema.split('/').next().unwrap_or(schema).to_string(),
            schema: schema.to_string(),
            meta,
            producer: None,
        }
    }
}

/// A finished object: header plus arrays. Immutable once built (D-045).
#[derive(Debug)]
pub struct PxfObject {
    header: Header,
    arrays: BTreeMap<ArrayPath, PxfArray>,
    hash: OnceLock<Hash256>,
}

impl PxfObject {
    /// Builds an object from a header and arrays someone else made (a
    /// decoder, or a crate reusing arrays of another object), and runs every
    /// check of its schema. Segments are sealed first: a finished object
    /// never changes (D-065).
    pub fn assemble(header: Header, arrays: BTreeMap<ArrayPath, PxfArray>) -> Result<PxfObject> {
        for a in arrays.values() {
            seal(a.segment())?;
        }
        let obj = PxfObject {
            header,
            arrays,
            hash: OnceLock::new(),
        };
        crate::check::check(&obj)?;
        Ok(obj)
    }

    /// The header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// The header's meta.
    pub fn meta(&self) -> &Value {
        &self.header.meta
    }

    /// The object type, e.g. `Mesh`.
    pub fn object_type(&self) -> &str {
        &self.header.object_type
    }

    /// One array by path.
    pub fn array(&self, path: &str) -> Result<&PxfArray> {
        self.arrays.get(path).ok_or_else(|| PxfError::MissingArray {
            schema: self.header.schema.clone(),
            path: path.to_string(),
        })
    }

    /// One array by path, if present.
    pub fn get(&self, path: &str) -> Option<&PxfArray> {
        self.arrays.get(path)
    }

    /// Every array, in path order.
    pub fn arrays(&self) -> &BTreeMap<ArrayPath, PxfArray> {
        &self.arrays
    }

    /// Bytes held by the arrays.
    pub fn nbytes(&self) -> usize {
        self.arrays.values().map(|a| a.meta.nbytes()).sum()
    }

    /// BLAKE3 of the canonical header and the array bytes in path order
    /// (D-067). The same in every encoding. Computed on first ask.
    pub fn content_hash(&self) -> Hash256 {
        *self.hash.get_or_init(|| crate::hash::content_hash(self))
    }

    /// Re-runs the checks of a specific type on this object.
    pub fn check<T: crate::PxfType>(&self) -> Result<()> {
        if crate::spec_for(&self.header.schema).map(|s| s.type_name.as_str()) != Some(T::TYPE) {
            return Err(PxfError::schema(
                T::SCHEMA,
                format!("object is a {}, expected {}", self.header.schema, T::SCHEMA),
            ));
        }
        crate::check::check(self)
    }

    /// The header as canonical JSON without references: what the content
    /// hash covers.
    pub(crate) fn canonical_header(&self) -> Value {
        let arrays: serde_json::Map<String, Value> = self
            .arrays
            .iter()
            .map(|(p, a)| (p.0.clone(), Value::Object(a.meta.to_json())))
            .collect();
        let mut h = json!({
            "pxf_version": self.header.pxf_version,
            "type": self.header.object_type,
            "schema": self.header.schema,
            "meta": self.header.meta,
            "arrays": arrays,
        });
        if let Some(p) = &self.header.producer {
            h["producer"] = json!(p);
        }
        h
    }
}

pub(crate) fn seal(seg: &Segment) -> Result<()> {
    match seg.seal() {
        Ok(()) | Err(fem_shm::ShmError::SealUnsupported) => Ok(()),
        Err(e) => Err(e.into()),
    }
}
