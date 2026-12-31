//! Transfer between spaces on different meshes through a parent map
//! (D-043 evaluate-based fallback, D-097 CellMap).
//!
//! A refine or coarsen step of a mesh_transform module returns a CellMap:
//! for `refine`, the parent (old) cell of every new cell; for `coarsen`,
//! the new cell that each old cell merged into. To move a field, each
//! functional point of the new space is mapped back into the old cells
//! that may contain it (the parent, or the merged children), located there
//! by Newton's method on the old geometry map, and the old field is
//! evaluated at that reference point.

use fem_pxf::PxfObject;

use crate::element::BasisTable;
use crate::error::{Result, SpaceError};
use crate::geometry::GeomTable;
use crate::space::FunctionSpace;

/// What a mesh step did.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CellMapKind {
    /// New cells inside old ones: `parent[new] = old`.
    Refine,
    /// Old cells merged: `parent[old] = new`.
    Coarsen,
}

/// The parent map of a refine or coarsen step (`CellMap/1.0`, D-097).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellMap {
    /// Refine or coarsen.
    pub kind: CellMapKind,
    /// See [`CellMapKind`].
    pub parent: Vec<i32>,
}

fn bad(msg: String) -> SpaceError {
    SpaceError::CellMap(msg)
}

impl CellMap {
    /// Reads a `CellMap/1.0` object.
    pub fn from_pxf(obj: &PxfObject) -> Result<CellMap> {
        let kind = match obj.meta()["kind"].as_str() {
            Some("refine") => CellMapKind::Refine,
            Some("coarsen") => CellMapKind::Coarsen,
            k => return Err(bad(format!("CellMap kind {k:?}, want refine or coarsen"))),
        };
        let parent = obj.array("parent")?.read()?.as_slice::<i32>()?.to_vec();
        Ok(CellMap { kind, parent })
    }

    /// The map after the new cells got other numbers: cell `i` had the
    /// number `from[i]`.
    pub fn reordered(self, from: &[usize]) -> CellMap {
        let parent = match self.kind {
            CellMapKind::Refine => from.iter().map(|&c| self.parent[c]).collect(),
            CellMapKind::Coarsen => {
                let mut to = vec![0; from.len()];
                for (new, &old) in from.iter().enumerate() {
                    to[old] = new as i32;
                }
                self.parent.iter().map(|&c| to[c as usize]).collect()
            }
        };
        CellMap { parent, ..self }
    }
}

/// How far `xi` lies outside a built-in reference cell (0 inside);
/// `None` for cells the kernel does not know.
fn outside(cell: &str, xi: &[f64; 3]) -> Option<f64> {
    let neg = |v: f64| (-v).max(0.0);
    let over = |v: f64| (v - 1.0).max(0.0);
    let [x, y, z] = *xi;
    Some(match cell {
        "line" => neg(x) + over(x),
        "tri" => neg(x) + neg(y) + over(x + y),
        "quad" => neg(x) + over(x) + neg(y) + over(y),
        "tet" => neg(x) + neg(y) + neg(z) + over(x + y + z),
        "hex" => neg(x) + over(x) + neg(y) + over(y) + neg(z) + over(z),
        "wedge" => neg(x) + neg(y) + over(x + y) + neg(z) + over(z),
        "pyramid" => neg(z) + over(z) + neg(x) + neg(y) + over(x + z) + over(y + z),
        _ => fem_mesh::polygon::outside(fem_mesh::polygon::sides(cell)?, xi),
    })
}

/// Points whose basis values are asked for in one call: enough that a module
/// is not called for each, few enough that the table stays small.
const AT_ONCE: usize = 4096;

/// Where a point is in a cell.
struct Place {
    /// In the reference cell.
    xi: [f64; 3],
    /// How far it is from the cell, which a cell with less dimensions than
    /// the space can miss at its side: relative to the size of the cell.
    off: f64,
    /// What round-off leaves of such lengths.
    round: f64,
}

/// The place of `x` in old cell `cell` of block `block` by Newton's method;
/// `None` if it does not converge.
fn locate(
    sp: &FunctionSpace,
    block: u16,
    cell: i32,
    start: [f64; 3],
    x: &[f64],
    tab: &mut GeomTable,
) -> Result<Option<Place>> {
    let gdim = x.len();
    let mut xi = start;
    let far = x.iter().map(|v| v.abs()).fold(0.0, f64::max);
    for _ in 0..30 {
        sp.geometry().eval(block, &[cell], &[xi], tab)?;
        let dim = tab.dim;
        let r: Vec<f64> = (0..gdim).map(|i| x[i] - tab.x[i]).collect();
        let mut step = [0.0f64; 3];
        for (a, s) in step.iter_mut().enumerate().take(dim) {
            *s = (0..gdim).map(|i| tab.jinv[a * gdim + i] * r[i]).sum();
        }
        for a in 0..dim {
            xi[a] += step[a];
        }
        if !xi.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }
        // Far from the origin the coordinates of a small cell have few digits
        // for the place in it.
        let inverse = tab.jinv.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let round = 64.0 * f64::EPSILON * far * inverse;
        if step.iter().all(|s| s.abs() < 1e-12 + round) {
            let off = r.iter().map(|v| v * v).sum::<f64>().sqrt() * inverse;
            return Ok(Some(Place { xi, off, round }));
        }
    }
    Ok(None)
}

impl FunctionSpace {
    /// Moves `values` from `from`, on the mesh before a refine or coarsen
    /// step, into this space on the mesh after it (D-043, D-097): the
    /// builder's own transfer first, else evaluation of the old field at
    /// this space's functional points located through `map`.
    pub fn transfer_mapped(
        &self,
        ctx: &fem_runtime::TaskCtx,
        from: &FunctionSpace,
        values: &[f64],
        map: &CellMap,
    ) -> Result<Vec<f64>> {
        self.transfer_near(ctx, from, values, map, 0.0)
    }

    /// The same for a mesh whose boundary moved a little, to a circle for
    /// example: a point that lies up to `reach` times the size of a cell
    /// outside of it takes the field of the cell, continued.
    pub fn transfer_near(
        &self,
        _ctx: &fem_runtime::TaskCtx,
        from: &FunctionSpace,
        values: &[f64],
        map: &CellMap,
        reach: f64,
    ) -> Result<Vec<f64>> {
        if let Some(r) = self.builder_transfer(from, values, map) {
            return r;
        }
        if from.extraction().is_some() || self.extraction().is_some() {
            return Err(SpaceError::NoFunctionals(
                "evaluate-based transfer does not handle extraction; the function_space module must"
                    .into(),
            ));
        }
        let (dt, ds) = (self.dofmap(), from.dofmap());
        let bs = dt.block_size();
        if ds.block_size() != bs {
            return Err(SpaceError::Units(format!(
                "transfer between block sizes {} and {bs}",
                ds.block_size()
            )));
        }
        if values.len() != ds.num_dofs() {
            return Err(bad(format!(
                "{} values for a space of {} dofs",
                values.len(),
                ds.num_dofs()
            )));
        }
        let (new_cells, old_cells) = (self.mesh().num_cells(), from.mesh().num_cells());
        // Old cells that may hold the points of each new cell.
        let mut cand: Vec<Vec<i32>> = vec![Vec::new(); new_cells];
        let (len, range) = match map.kind {
            CellMapKind::Refine => (new_cells, old_cells),
            CellMapKind::Coarsen => (old_cells, new_cells),
        };
        if map.parent.len() != len {
            return Err(bad(format!(
                "{:?} map has {} entries, want {len}",
                map.kind,
                map.parent.len()
            )));
        }
        for (c, &p) in map.parent.iter().enumerate() {
            if p < 0 || p as usize >= range {
                return Err(bad(format!("entry {c} is {p}, outside 0..{range}")));
            }
            match map.kind {
                CellMapKind::Refine => cand[c].push(p),
                CellMapKind::Coarsen => cand[p as usize].push(c as i32),
            }
        }
        let old_starts = from.mesh().block_starts();
        let old_block = |o: usize| old_starts.partition_point(|s| *s <= o) - 1;
        let names: Vec<String> = from
            .mesh()
            .blocks()
            .iter()
            .map(|b| {
                b.refcell()
                    .map(|r| r.shape().to_string())
                    .unwrap_or_default()
            })
            .collect();
        let centre = |b: usize| -> [f64; 3] {
            let r = from.mesh().blocks()[b].refcell().expect("fixed block");
            let n = r.vertices.len() as f64;
            let mut c = [0.0; 3];
            for v in &r.vertices {
                for a in 0..3 {
                    c[a] += v[a] / n;
                }
            }
            c
        };
        let gdim = self.geometry().gdim() as usize;
        let starts = self.mesh().block_starts();
        let mut v = vec![0.0; dt.num_dofs()];
        let (mut gt, mut lt) = (GeomTable::default(), GeomTable::default());
        // The points found in each block of old cells: node, cell, place.
        let mut found: Vec<Vec<(i32, usize, [f64; 3])>> = vec![Vec::new(); names.len()];
        let mut tab = BasisTable::default();
        let mut take = |ob: usize, found: &mut Vec<(i32, usize, [f64; 3])>, v: &mut [f64]| {
            let at: Vec<[f64; 3]> = found.iter().map(|f| f.2).collect();
            from.elements()[ob].tabulate_once(&at, 0, &mut tab)?;
            for (q, (nd, o, _)) in found.drain(..).enumerate() {
                let src = ds.cell(o);
                for k in 0..bs {
                    let of =
                        |(j, &sn): (usize, &i32)| tab.value(q, j) * values[sn as usize * bs + k];
                    v[nd as usize * bs + k] = src.iter().enumerate().map(of).sum();
                }
            }
            Ok::<(), SpaceError>(())
        };
        let mut done = vec![false; dt.num_dofs() / bs.max(1)];
        for (b, el) in self.elements().iter().enumerate() {
            let pts = &el
                .functionals()
                .ok_or_else(|| {
                    SpaceError::NoFunctionals("target element has no functionals".into())
                })?
                .points;
            for (c, cand_c) in cand.iter().enumerate().take(starts[b + 1]).skip(starts[b]) {
                self.geometry()
                    .eval(b as u16, &[(c - starts[b]) as i32], pts, &mut gt)?;
                for (i, &nd) in dt.cell(c).iter().enumerate() {
                    if std::mem::replace(&mut done[nd as usize], true) {
                        continue;
                    }
                    let x = &gt.x[i * gdim..(i + 1) * gdim];
                    // The old cell that holds x best (inside, or least outside).
                    let mut best: Option<(f64, usize, Place)> = None;
                    for &o in cand_c {
                        let o = o as usize;
                        let ob = old_block(o);
                        if from.mesh().blocks()[ob].refcell().is_none() {
                            return Err(bad(
                                "transfer into polyhedral cells needs the function_space module"
                                    .into(),
                            ));
                        }
                        let ol = (o - old_starts[ob]) as i32;
                        if let Some(p) = locate(from, ob as u16, ol, centre(ob), x, &mut lt)? {
                            let d = outside(&names[ob], &p.xi).unwrap_or(0.0) + p.off;
                            if best.as_ref().is_none_or(|(bd, ..)| d < *bd) {
                                best = Some((d, o, p));
                            }
                        }
                    }
                    let near = |d: f64, p: &Place| d <= reach.max(1e-8 + 8.0 * p.round);
                    match best {
                        Some((d, o, p)) if near(d, &p) => {
                            let ob = old_block(o);
                            found[ob].push((nd, o, p.xi));
                            if found[ob].len() >= AT_ONCE {
                                take(ob, &mut found[ob], &mut v)?;
                            }
                        }
                        best => {
                            return Err(bad(format!(
                                "point {x:?} of new cell {c} lies in none of the old cells {cand_c:?}{}",
                                best.map(|(d, ..)| format!(
                                    " (closest is {d:.2e} times the size of the cell outside)"
                                ))
                                .unwrap_or_default()
                            )));
                        }
                    }
                }
            }
        }
        for (ob, found) in found.iter_mut().enumerate().filter(|f| !f.1.is_empty()) {
            take(ob, found, &mut v)?;
        }
        Ok(v)
    }
}
