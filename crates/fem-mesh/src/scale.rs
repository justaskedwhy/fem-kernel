//! A mesh in another unit of length (D-159).

use fem_pxf::{PxfBuilder, PxfObject};
use fem_shm::Allocator;
use fem_units::Unit;

use crate::error::{MeshError, Result};

/// The mesh with its points in `to`, by the exact factor between the two
/// units; `None` when they are in it already, or in no unit of the same
/// dimension.
pub fn in_unit(obj: &PxfObject, to: Unit, alloc: &Allocator) -> Result<Option<PxfObject>> {
    let Some(from) = obj.array("points")?.unit() else {
        return Ok(None);
    };
    if from == to || from.dim != to.dim {
        return Ok(None);
    }
    let by = from.scale.div(to.scale).map_err(|_| MeshError::Units {
        found: format!(
            "`{}`, which has no exact factor to `{}`",
            from.canonical(),
            to.canonical()
        ),
    })?;
    let mut b = PxfBuilder::new(alloc, &obj.header().schema, obj.meta().clone());
    if let Some(p) = &obj.header().producer {
        b = b.producer(p.clone());
    }
    let mut slots = Vec::new();
    for (p, a) in obj.arrays() {
        let points = p.as_str() == "points";
        let unit = if points { Some(to) } else { a.unit() };
        slots.push((b.array(p.as_str(), a.dtype(), a.shape(), unit)?, points, a));
    }
    for (slot, points, a) in slots {
        let r = a.read()?;
        if !points {
            b.fill_bytes(slot, r.bytes())?;
            continue;
        }
        let old = r.as_slice::<f64>()?;
        b.fill(slot, |w: &mut [f64]| {
            w.iter_mut().zip(old).for_each(|(w, x)| *w = by.apply(*x));
        })?;
    }
    Ok(Some(b.finish()?))
}
