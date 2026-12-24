//! PxfBuilder: reserve arrays, fill them, freeze the object.

use std::collections::BTreeMap;

use fem_shm::{ALIGN, Allocator, Backing, Segment, SegmentSpec};
use fem_units::Unit;
use serde_json::Value;

use crate::object::{ArrayMeta, ArrayPath, Header, PxfArray, PxfObject, Shape};
use crate::{DType, Element, PxfError, PxfType, Result};

/// Arrays at least this big get a segment of their own (D-075); smaller
/// ones are packed together into one segment per object.
pub const LARGE_ARRAY: usize = 64 << 20;

/// A reserved array, returned by [`PxfBuilder::array`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Slot(usize);

#[derive(Debug)]
struct SlotDef {
    path: ArrayPath,
    meta: ArrayMeta,
    seg: usize,
    offset: usize,
}

/// Builds one object: reserve every array first, then fill them, then
/// [`PxfBuilder::finish`], which checks the schema and seals the memory.
///
/// ```
/// use std::sync::Arc;
/// use fem_pxf::{DType, PxfBuilder, types};
/// use fem_shm::{Allocator, NoopHook};
/// use serde_json::json;
///
/// let alloc = Allocator::new(Arc::new(NoopHook));
/// let meta = json!({"location": "node", "name": "T"});
/// let mut b = PxfBuilder::of::<types::Field>(&alloc, meta);
/// let v = b.array("values", DType::F64, &[3], Some("K".parse().unwrap())).unwrap();
/// b.fill_from(v, &[1.0f64, 2.0, 3.0]).unwrap();
/// let field = b.finish().unwrap();
/// assert_eq!(field.array("values").unwrap().to_vec::<f64>().unwrap(), [1.0, 2.0, 3.0]);
/// ```
#[derive(Debug)]
pub struct PxfBuilder<'a> {
    alloc: &'a Allocator,
    backing: Backing,
    header: Header,
    slots: Vec<SlotDef>,
    segs: Option<Vec<Segment>>,
}

impl<'a> PxfBuilder<'a> {
    /// A builder for the object type `T`.
    pub fn of<T: PxfType>(alloc: &'a Allocator, meta: Value) -> PxfBuilder<'a> {
        PxfBuilder::new(alloc, T::SCHEMA, meta)
    }

    /// A builder for a schema id such as `Mesh/1.0`.
    pub fn new(alloc: &'a Allocator, schema: &str, meta: Value) -> PxfBuilder<'a> {
        PxfBuilder {
            alloc,
            backing: alloc.backing(),
            header: Header::new(schema, meta),
            slots: Vec::new(),
            segs: None,
        }
    }

    /// Puts the arrays in shared memory a T1 module can map (D-074).
    /// Default: what the
    /// allocator says ([`Allocator::placed`]), else private heap.
    pub fn shared(mut self) -> Self {
        self.backing = Backing::Shared;
        self
    }

    /// Records who made the object.
    pub fn producer(mut self, producer: impl Into<String>) -> Self {
        self.header.producer = Some(producer.into());
        self
    }

    /// Reserves one array. All arrays must be reserved before the first
    /// fill, because the first fill lays out the memory.
    pub fn array(
        &mut self,
        path: &str,
        dtype: DType,
        shape: &[usize],
        unit: Option<Unit>,
    ) -> Result<Slot> {
        if self.segs.is_some() {
            return Err(PxfError::schema(
                &self.header.schema,
                format!("array `{path}` reserved after the first fill"),
            ));
        }
        let path = ArrayPath::new(path)?;
        if self.slots.iter().any(|s| s.path == path) {
            return Err(PxfError::schema(
                &self.header.schema,
                format!("array `{path}` reserved twice"),
            ));
        }
        let meta = ArrayMeta {
            dtype,
            shape: Shape::from_slice(shape),
            unit,
        };
        shape
            .iter()
            .try_fold(dtype.size(), |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| PxfError::Shape {
                path: path.to_string(),
                message: "size overflows".into(),
            })?;
        self.slots.push(SlotDef {
            path,
            meta,
            seg: 0,
            offset: 0,
        });
        Ok(Slot(self.slots.len() - 1))
    }

    /// Lays out the arrays: small ones packed into segment 0 at 64-byte
    /// offsets, large ones in their own segments.
    fn layout(&mut self) -> Result<()> {
        if self.segs.is_some() {
            return Ok(());
        }
        let mut sizes = vec![0usize];
        for s in &mut self.slots {
            let n = s.meta.nbytes();
            if n >= LARGE_ARRAY {
                s.seg = sizes.len();
                s.offset = 0;
                sizes.push(n);
            } else {
                s.seg = 0;
                s.offset = sizes[0];
                sizes[0] += n.div_ceil(ALIGN) * ALIGN;
            }
        }
        let mut segs = Vec::with_capacity(sizes.len());
        for bytes in sizes {
            segs.push(self.alloc.alloc(SegmentSpec {
                bytes,
                backing: self.backing.clone(),
            })?);
        }
        self.segs = Some(segs);
        Ok(())
    }

    /// Fills one array through a closure that gets the whole slice.
    pub fn fill<T: Element>(&mut self, slot: Slot, f: impl FnOnce(&mut [T])) -> Result<()> {
        self.layout()?;
        let s = &self.slots[slot.0];
        if s.meta.dtype != T::DTYPE {
            return Err(PxfError::Dtype {
                path: s.path.to_string(),
                expected: s.meta.dtype,
                found: T::DTYPE,
            });
        }
        let seg = &self.segs.as_ref().expect("laid out")[s.seg];
        let mut w = seg.try_write().ok_or_else(|| PxfError::BadRef {
            reference: s.path.to_string(),
            message: "segment is busy".into(),
        })?;
        f(w.window_mut::<T>(s.offset, s.meta.len())?);
        Ok(())
    }

    /// Fills one array from raw little-endian bytes (copying another
    /// array, whatever its dtype).
    pub fn fill_bytes(&mut self, slot: Slot, data: &[u8]) -> Result<()> {
        self.layout()?;
        let s = &self.slots[slot.0];
        if data.len() != s.meta.nbytes() {
            return Err(PxfError::Shape {
                path: s.path.to_string(),
                message: format!("{} bytes given for {}", data.len(), s.meta.nbytes()),
            });
        }
        let seg = &self.segs.as_ref().expect("laid out")[s.seg];
        let mut w = seg.try_write().ok_or_else(|| PxfError::BadRef {
            reference: s.path.to_string(),
            message: "segment is busy".into(),
        })?;
        w.window_mut::<u8>(s.offset, data.len())?
            .copy_from_slice(data);
        Ok(())
    }

    /// Fills one array by copying a slice of the same length.
    pub fn fill_from<T: Element>(&mut self, slot: Slot, data: &[T]) -> Result<()> {
        let want = self.slots[slot.0].meta.len();
        if data.len() != want {
            return Err(PxfError::Shape {
                path: self.slots[slot.0].path.to_string(),
                message: format!("{} values given for {want} entries", data.len()),
            });
        }
        self.fill(slot, |w: &mut [T]| w.copy_from_slice(data))
    }

    /// Checks the object against its schema, seals its memory and returns
    /// it. Unfilled arrays are zero.
    pub fn finish(mut self) -> Result<PxfObject> {
        self.layout()?;
        let segs = self.segs.take().expect("laid out");
        let mut arrays = BTreeMap::new();
        for s in self.slots {
            let a = PxfArray::new(s.meta, segs[s.seg].clone(), s.offset)?;
            arrays.insert(s.path, a);
        }
        PxfObject::assemble(self.header, arrays)
    }
}
