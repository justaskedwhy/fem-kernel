//! Polygons as reference cells (D-021, D-042): `polygon3` to `polygon32`
//! are regular, with their vertices on the unit circle, counter-clockwise
//! from (1, 0). Edge `i` goes from vertex `i` to the next one.
//!
//! A mesh stores polygons as rings of any length. A block whose rings all
//! have the same length is a block of one of these reference cells, so
//! everything the kernel does with cells works on it; [`sorted`] cuts other
//! blocks into such ones.

use std::collections::BTreeMap;

use fem_pxf::{ArrayPath, PxfArray, PxfObject};
use fem_shm::Allocator;
use smallvec::SmallVec;

use crate::{MeshError, RefCell, Result};

/// The most vertices of a polygon with a reference cell: a cell keeps one
/// bit per edge for its orientation.
pub const MAX_SIDES: usize = 32;

/// The vertices of the regular polygon with `n` sides.
pub fn vertices(n: usize) -> Vec<[f64; 3]> {
    let angle = |i: usize| 2.0 * std::f64::consts::PI * i as f64 / n as f64;
    (0..n)
        .map(|i| [angle(i).cos(), angle(i).sin(), 0.0])
        .collect()
}

/// The number of sides in a name such as `polygon5`.
pub fn sides(name: &str) -> Option<usize> {
    let n = name.strip_prefix("polygon")?.parse().ok()?;
    (3..=MAX_SIDES).contains(&n).then_some(n)
}

/// How far `x` lies outside the regular polygon with `n` sides, 0 inside.
pub fn outside(n: usize, x: &[f64; 3]) -> f64 {
    let apothem = (std::f64::consts::PI / n as f64).cos();
    let over = |i| {
        let a = 2.0 * std::f64::consts::PI * (i as f64 + 0.5) / n as f64;
        x[0] * a.cos() + x[1] * a.sin() - apothem
    };
    (0..n).map(over).fold(0.0, f64::max)
}

/// The reference cell with `n` sides.
pub(crate) fn refcell(n: usize) -> RefCell {
    let ring = |i: usize| SmallVec::from_slice(&[i as u8, ((i + 1) % n) as u8]);
    // Lists of four are in tensor order everywhere.
    let all = match n {
        4 => SmallVec::from_slice(&[0, 1, 3, 2]),
        _ => (0..n as u8).collect(),
    };
    RefCell::of_vertices(
        format!("polygon{n}"),
        2,
        vertices(n),
        [(0..n).map(ring).collect(), vec![all], vec![]],
    )
}

/// The number of sides that all rings have, when there is a cell for it.
pub(crate) fn common(offsets: &[i64]) -> Option<usize> {
    let mut len = offsets.windows(2).map(|w| w[1] - w[0]);
    let n = usize::try_from(len.next()?).ok()?;
    ((3..=MAX_SIDES).contains(&n) && len.all(|l| l == n as i64)).then_some(n)
}

/// The mesh with its cells in another order, and where each came from.
#[derive(Debug)]
pub struct Sorted {
    /// The new mesh.
    pub mesh: PxfObject,
    /// The number each new cell had before.
    pub from: Vec<usize>,
}

/// Cuts every block with polygons of several lengths into one block for
/// each, cells otherwise in the order they had. `None` when there is none.
pub fn sorted(o: &PxfObject, alloc: &Allocator) -> Result<Option<Sorted>> {
    let blocks = o.meta()["cell_blocks"].as_array().cloned();
    let blocks = blocks.unwrap_or_default();
    let mut meta = o.meta().clone();
    let mut list = Vec::new();
    // Per new block: the old one, and its cells there.
    let mut parts: Vec<(usize, Option<Vec<usize>>)> = Vec::new();
    let mut from = Vec::new();
    let mut first = 0;
    for (b, m) in blocks.iter().enumerate() {
        if m["cell_type"] != "polygon" {
            let rows = |n: &str| o.get(&format!("blocks/{b}/{n}")).map(|a| a.shape()[0]);
            let ends = || rows("offsets").map(|n| n.saturating_sub(1));
            let n = rows("connectivity").or_else(ends).unwrap_or(0);
            from.extend(first..first + n);
            first += n;
            parts.push((b, None));
            list.push(m.clone());
            continue;
        }
        let off: Vec<i64> = o.array(&format!("blocks/{b}/offsets"))?.to_vec()?;
        let n = off.len().saturating_sub(1);
        let end = o.array(&format!("blocks/{b}/vertices"))?.len() as i64;
        if off.first() != Some(&0)
            || off.last() != Some(&end)
            || off.windows(2).any(|w| w[0] > w[1])
        {
            let m = format!("block {b}: offsets must rise from 0 to the number of vertices, {end}");
            return Err(MeshError::Array(m));
        }
        let mut by: BTreeMap<i64, Vec<usize>> = Default::default();
        for c in 0..n {
            by.entry(off[c + 1] - off[c]).or_default().push(c);
        }
        if by.len() < 2 {
            by = [(0, (0..n).collect())].into();
        }
        for cells in by.into_values() {
            from.extend(cells.iter().map(|c| first + c));
            parts.push((b, Some(cells)));
            list.push(m.clone());
        }
        first += n;
    }
    if parts.len() == blocks.len() {
        return Ok(None);
    }
    meta["cell_blocks"] = list.into();
    let mut arrays = BTreeMap::new();
    for (path, a) in o.arrays() {
        let p = path.as_str();
        if p == "partition" {
            let old: Vec<i32> = a.to_vec()?;
            let new: Vec<i32> = from.iter().map(|&c| old[c]).collect();
            let a = PxfArray::from_slice(alloc, false, a.shape(), None, &new)?;
            arrays.insert(path.clone(), a);
        } else if !p.starts_with("blocks/") {
            arrays.insert(path.clone(), a.clone());
        }
    }
    for (k, (b, cells)) in parts.iter().enumerate() {
        let own = format!("blocks/{b}/");
        let at = |n: &str| ArrayPath::new(&format!("blocks/{k}/{n}"));
        let Some(cells) = cells else {
            for (path, a) in o.arrays() {
                if let Some(n) = path.as_str().strip_prefix(&own) {
                    arrays.insert(at(n)?, a.clone());
                }
            }
            continue;
        };
        let off: Vec<i64> = o.array(&format!("{own}offsets"))?.to_vec()?;
        let ring: Vec<i32> = o.array(&format!("{own}vertices"))?.to_vec()?;
        let of = |c: &usize| &ring[off[*c] as usize..off[*c + 1] as usize];
        let new: Vec<i32> = cells.iter().flat_map(of).copied().collect();
        let mut ends = vec![0i64];
        for c in cells {
            ends.push(ends[ends.len() - 1] + of(c).len() as i64);
        }
        let a = PxfArray::from_slice(alloc, false, &[ends.len()], None, &ends)?;
        arrays.insert(at("offsets")?, a);
        let a = PxfArray::from_slice(alloc, false, &[new.len()], None, &new)?;
        arrays.insert(at("vertices")?, a);
        if let Some(t) = o.get(&format!("{own}cell_tags")) {
            let old: Vec<i32> = t.to_vec()?;
            let new: Vec<i32> = cells.iter().map(|&c| old[c]).collect();
            let a = PxfArray::from_slice(alloc, false, &[new.len()], None, &new)?;
            arrays.insert(at("cell_tags")?, a);
        }
    }
    let mut header = o.header().clone();
    header.meta = meta;
    let mesh = PxfObject::assemble(header, arrays)?;
    Ok(Some(Sorted { mesh, from }))
}
