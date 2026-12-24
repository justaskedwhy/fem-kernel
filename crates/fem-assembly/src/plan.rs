//! Assembly plans (LLD 12): cells or facets cut into blocks of work that
//! share reference points, coloured so that no two blocks of one colour
//! touch the same row.

use std::collections::BTreeMap;

use fem_form::MeasureKind;
use fem_mesh::{Csr, Topology, TopologyNeeds};
use fem_runtime::TaskCtx;
use fem_space::{Constraints, FunctionSpace};
use smallvec::SmallVec;

use crate::csr::Pattern;
use crate::fold::ConstraintMap;
use crate::{AssemblyError, Block, Result};

/// Default cells (or facets) per block of work.
pub const DEFAULT_BLOCK: usize = 256;

/// Cells (or facets) a kernel with `dofs` rows gets at once, so that the
/// local matrices of 32 threads take no more than an eighth of the memory
/// budget; at most a whole block of `block` (0 = [`DEFAULT_BLOCK`]).
pub fn batch_for(budget: u64, dofs: usize, block: usize) -> usize {
    let block = if block == 0 { DEFAULT_BLOCK } else { block };
    let each = (dofs * dofs * 8).max(1) as u64;
    let n = budget / 8 / 32 / each;
    usize::try_from(n).map_or(block, |n| n.clamp(1, block))
}

/// The '-' side of a block of interior facets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinusSide {
    /// Cell block of the '-' cells.
    pub block: u16,
    /// Global ids of the '-' cells.
    pub cells: Vec<i32>,
    /// Local facet number in the '-' cell.
    pub facet: u8,
    /// For each vertex of the facet in the '+' cell's order: its position
    /// in the '-' cell's list of the facet's vertices.
    pub corr: SmallVec<[u8; 4]>,
}

/// One block of work: cells (or facets) that share reference points.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Work {
    /// Cells, boundary facets or interior facets.
    pub measure: MeasureKind,
    /// Cell block ('+' side for facets).
    pub block: u16,
    /// Global cell ids ('+' side for facets).
    pub cells: Vec<i32>,
    /// Local facet number (facets only).
    pub facet: u8,
    /// The '-' side (interior facets only).
    pub minus: Option<MinusSide>,
}

impl Work {
    /// The same work, `n` cells (or facets) at a time.
    pub(crate) fn pieces(&self, n: usize) -> impl Iterator<Item = Work> + '_ {
        let n = n.max(1);
        self.cells.chunks(n).enumerate().map(move |(k, cells)| {
            let minus = self.minus.as_ref().map(|m| MinusSide {
                cells: m.cells[k * n..][..cells.len()].to_vec(),
                ..m.clone()
            });
            Work {
                cells: cells.to_vec(),
                minus,
                ..self.clone()
            }
        })
    }
}

/// Cells or facets of one measure, cut into blocks and coloured (LLD 12
/// `AssemblyPlan`). Built once per (space, measure, tags, constraints) and
/// reused every step.
#[derive(Clone, Debug)]
pub struct AssemblyPlan {
    /// The measure.
    pub measure: MeasureKind,
    /// Blocks of work, in a fixed order.
    pub work: Vec<Work>,
    /// Indices into `work` per colour; colours run in order.
    pub colours: Vec<Vec<u32>>,
    /// Cells (or facets) a kernel gets at once. A block with more is done
    /// in pieces, one after the other, so that a small budget changes
    /// neither the colours nor the order of any sum.
    pub at_once: usize,
    /// Bytes of scratch one block needs at most (an estimate for the
    /// memory budget; fem-plan reserves it).
    pub scratch: usize,
}

impl AssemblyPlan {
    /// Plans `measure` over the cells (or facets) of `space` carrying one
    /// of `tags` (all when empty), `block` items per work block (0 =
    /// [`DEFAULT_BLOCK`]). The colouring counts every row a block writes,
    /// masters of constrained dofs included.
    pub fn new(
        ctx: &TaskCtx,
        space: &FunctionSpace,
        measure: MeasureKind,
        tags: &[i32],
        constraints: Option<&Constraints>,
        block: usize,
    ) -> Result<AssemblyPlan> {
        let block = if block == 0 { DEFAULT_BLOCK } else { block };
        let topo = space.topology();
        let mesh = topo.mesh();
        let starts = mesh.block_starts();
        let cell_block = topo.cell_blocks()?;
        let work = match measure {
            MeasureKind::Dx => {
                let mut work = Vec::new();
                for (b, cb) in mesh.blocks().iter().enumerate() {
                    let n = cb.len();
                    let t: Option<Vec<i32>> = match cb.tags() {
                        Some(a) if !tags.is_empty() => Some(a.to_vec()?),
                        _ => None,
                    };
                    if !tags.is_empty() && t.is_none() {
                        continue;
                    }
                    let cells: Vec<i32> = (0..n)
                        .filter(|&i| t.as_ref().is_none_or(|t| tags.contains(&t[i])))
                        .map(|i| (starts[b] + i) as i32)
                        .collect();
                    for chunk in cells.chunks(block) {
                        work.push(Work {
                            measure,
                            block: b as u16,
                            cells: chunk.to_vec(),
                            facet: 0,
                            minus: None,
                        });
                    }
                }
                work
            }
            MeasureKind::Ds | MeasureKind::DS => {
                facet_work(ctx, topo, cell_block, measure, tags, block)?
            }
        };
        let cmap = ConstraintMap::new(constraints, space.num_dofs())?;
        let colours = colour(
            &work,
            |w, rows| {
                work_rows(space, w, &cmap, rows);
            },
            space.num_dofs(),
        );
        let max_cells = work.iter().map(|w| w.cells.len()).max().unwrap_or(0);
        let max_dofs = space
            .elements()
            .iter()
            .map(|e| e.ndofs() * e.block_size())
            .max()
            .unwrap_or(0)
            * if measure == MeasureKind::DS { 2 } else { 1 };
        Ok(AssemblyPlan {
            measure,
            work,
            colours,
            at_once: usize::MAX,
            scratch: max_cells * max_dofs * max_dofs * 8,
        })
    }

    /// The same plan with at most `n` cells per kernel call.
    pub fn batched(mut self, n: usize) -> AssemblyPlan {
        let largest = self.work.iter().map(|w| w.cells.len()).max().unwrap_or(0);
        if n < largest {
            self.scratch = self.scratch / largest * n;
            self.at_once = n;
        }
        self
    }

    /// Items (cells or facets) in the plan.
    pub fn len(&self) -> usize {
        self.work.iter().map(|w| w.cells.len()).sum()
    }

    /// True when the plan covers nothing.
    pub fn is_empty(&self) -> bool {
        self.work.is_empty()
    }
}

/// The topology a plan over facets asks for (D-077); with `tagged`, over
/// the facets of a tag. A plan over cells needs none.
pub fn facet_needs(dim: u8, tagged: bool) -> TopologyNeeds {
    let mut n = TopologyNeeds::default();
    if dim > 0 {
        n.pairs.extend([(dim, dim - 1), (dim - 1, dim), (dim, 0)]);
        n.facet_map = tagged;
    }
    n
}

fn facet_work(
    ctx: &TaskCtx,
    topo: &Topology,
    cell_block: &[u16],
    measure: MeasureKind,
    tags: &[i32],
    block: usize,
) -> Result<Vec<Work>> {
    let t = topo.dim();
    if t == 0 {
        return Err(AssemblyError::SpaceMismatch(
            "facet integrals on a mesh of points".into(),
        ));
    }
    let fd = t - 1;
    let down = topo.connectivity(ctx, t, fd)?;
    let up = topo.connectivity(ctx, fd, t)?;
    // Facet entities to visit, in a fixed order.
    let entities: Vec<usize> = if tags.is_empty() {
        (0..up.len())
            .filter(|&e| {
                let n = up.row(e).len();
                if measure == MeasureKind::Ds {
                    n == 1
                } else {
                    n == 2
                }
            })
            .collect()
    } else {
        let fm = topo.facet_map(ctx)?;
        let mut es = Vec::new();
        for (fb, list) in topo.mesh().facets().iter().zip(&fm.blocks) {
            let Some(ft) = &fb.tags else { continue };
            let ft: Vec<i32> = ft.to_vec()?;
            for (i, &(cell, lf)) in list.iter().enumerate() {
                if tags.contains(&ft[i]) {
                    es.push(down.row(cell as usize)[lf as usize] as usize);
                }
            }
        }
        es.sort_unstable();
        es.dedup();
        es.retain(|&e| {
            let n = up.row(e).len();
            if measure == MeasureKind::Ds {
                n == 1
            } else {
                n == 2
            }
        });
        es
    };
    let local = |cell: i32, e: usize, down: &Csr| -> u8 {
        down.row(cell as usize)
            .iter()
            .position(|&x| x as usize == e)
            .expect("facet in its cell") as u8
    };
    // Group by everything that fixes the reference points.
    type Key = (u16, u8, u16, u8, SmallVec<[u8; 4]>);
    let mut groups: BTreeMap<Key, (Vec<i32>, Vec<i32>)> = BTreeMap::new();
    let verts = topo.connectivity(ctx, t, 0)?;
    for e in entities {
        let cs = up.row(e);
        let (cp, lp) = (cs[0], local(cs[0], e, &down));
        let bp = cell_block[cp as usize];
        if measure == MeasureKind::Ds {
            groups
                .entry((bp, lp, 0, 0, SmallVec::new()))
                .or_default()
                .0
                .push(cp);
            continue;
        }
        let cm = cs[1];
        let lm = local(cm, e, &down);
        let bm = cell_block[cm as usize];
        let rp = refcell_of(topo, bp)?;
        let rm = refcell_of(topo, bm)?;
        let vp = verts.row(cp as usize);
        let vm = verts.row(cm as usize);
        let fp = facet_vertices(rp, lp);
        let fm = facet_vertices(rm, lm);
        let mut corr = SmallVec::new();
        for &k in &fp {
            let g = vp[k as usize];
            let pos = fm
                .iter()
                .position(|&j| vm[j as usize] == g)
                .ok_or_else(|| {
                    AssemblyError::SpaceMismatch(format!(
                        "cells {cp} and {cm} do not share facet {e}"
                    ))
                })?;
            corr.push(pos as u8);
        }
        let g = groups.entry((bp, lp, bm, lm, corr)).or_default();
        g.0.push(cp);
        g.1.push(cm);
    }
    let mut work = Vec::new();
    for ((bp, lp, bm, lm, corr), (plus, minus)) in groups {
        for (k, chunk) in plus.chunks(block).enumerate() {
            work.push(Work {
                measure,
                block: bp,
                cells: chunk.to_vec(),
                facet: lp,
                minus: (measure == MeasureKind::DS).then(|| MinusSide {
                    block: bm,
                    cells: minus[k * block..k * block + chunk.len()].to_vec(),
                    facet: lm,
                    corr: corr.clone(),
                }),
            });
        }
    }
    Ok(work)
}

/// Local vertices of local facet `f` of `rc` (the vertex itself in 1D).
pub(crate) fn facet_vertices(rc: &fem_mesh::RefCell, f: u8) -> SmallVec<[u8; 8]> {
    if rc.dim <= 1 {
        SmallVec::from_slice(&[f])
    } else {
        rc.sub_entities(rc.dim - 1)[f as usize].clone()
    }
}

pub(crate) fn refcell_of(
    topo: &Topology,
    block: u16,
) -> Result<&std::sync::Arc<fem_mesh::RefCell>> {
    topo.mesh().blocks()[block as usize]
        .refcell()
        .ok_or_else(|| {
            AssemblyError::SpaceMismatch("facet integrals on polytopal cells need a module".into())
        })
}

/// The rows a work block writes (test dofs, folded to masters).
fn work_rows(space: &FunctionSpace, w: &Work, cmap: &ConstraintMap, rows: &mut Vec<i32>) {
    let mut push = |cells: &[i32]| {
        for &c in cells {
            for d in space.dofmap().cell_dofs(c as usize) {
                cmap.expand_rows(d, rows);
            }
        }
    };
    push(&w.cells);
    if let Some(m) = &w.minus {
        push(&m.cells);
    }
}

/// Greedy colouring in work order: the lowest colour none of whose blocks
/// share a row. Independent of the thread count (D-054).
fn colour(work: &[Work], rows_of: impl Fn(&Work, &mut Vec<i32>), n: usize) -> Vec<Vec<u32>> {
    // used[r]: colours that already write row r, as 64-bit words.
    let mut used: Vec<SmallVec<[u64; 1]>> = vec![SmallVec::new(); n];
    let mut colours: Vec<Vec<u32>> = Vec::new();
    let mut rows = Vec::new();
    for (i, w) in work.iter().enumerate() {
        rows.clear();
        rows_of(w, &mut rows);
        rows.sort_unstable();
        rows.dedup();
        let mut taken: SmallVec<[u64; 2]> = SmallVec::new();
        for &r in &rows {
            for (k, word) in used[r as usize].iter().enumerate() {
                if taken.len() <= k {
                    taken.resize(k + 1, 0);
                }
                taken[k] |= word;
            }
        }
        let mut c = 0;
        while taken
            .get(c / 64)
            .is_some_and(|word| word & (1 << (c % 64)) != 0)
        {
            c += 1;
        }
        for &r in &rows {
            let u = &mut used[r as usize];
            if u.len() <= c / 64 {
                u.resize(c / 64 + 1, 0);
            }
            u[c / 64] |= 1 << (c % 64);
        }
        if colours.len() <= c {
            colours.resize(c + 1, Vec::new());
        }
        colours[c].push(i as u32);
    }
    colours
}

/// The sparsity of an `nr` x `nc` system over `blocks`, constraints folded in
/// (D-090); built serially in work order, so deterministic.
pub(crate) fn sparsity(
    nr: usize,
    nc: usize,
    blocks: &[Block<'_>],
    constraints: Option<&Constraints>,
) -> Result<Pattern> {
    if constraints.is_some_and(|c| !c.is_empty()) && nr != nc {
        return Err(AssemblyError::SpaceMismatch(format!(
            "constraints on a {nr} x {nc} (non-square) system"
        )));
    }
    let cmap = ConstraintMap::new(constraints, nr)?;
    let mut lists: Vec<Vec<i32>> = vec![Vec::new(); nr];
    let (mut rows, mut cols) = (Vec::new(), Vec::new());
    for b in blocks {
        for w in &b.plan.work {
            let sides: Vec<&[i32]> = match &w.minus {
                Some(m) => vec![&w.cells, &m.cells],
                None => vec![&w.cells],
            };
            for k in 0..w.cells.len() {
                rows.clear();
                cols.clear();
                for s in &sides {
                    for d in b.test.dofmap().cell_dofs(s[k] as usize) {
                        cmap.expand_rows(d + b.place.row, &mut rows);
                    }
                    for d in b.trial.dofmap().cell_dofs(s[k] as usize) {
                        cmap.expand_rows(d + b.place.col, &mut cols);
                    }
                }
                rows.sort_unstable();
                rows.dedup();
                cols.sort_unstable();
                cols.dedup();
                for &r in &rows {
                    lists[r as usize].extend_from_slice(&cols);
                }
            }
        }
    }
    for d in cmap.constrained() {
        lists[d as usize].push(d);
    }
    let mut indptr = Vec::with_capacity(nr + 1);
    indptr.push(0i64);
    let mut indices = Vec::new();
    for l in &mut lists {
        l.sort_unstable();
        l.dedup();
        indices.extend_from_slice(l);
        indptr.push(indices.len() as i64);
    }
    let mut h = blake3::Hasher::new();
    h.update(&(nr as u64).to_le_bytes());
    h.update(&(nc as u64).to_le_bytes());
    h.update(bytemuck::cast_slice(&indptr));
    h.update(bytemuck::cast_slice(&indices));
    Ok(Pattern {
        rows: nr,
        cols: nc,
        indptr,
        indices,
        key: fem_ids::Hash256(*h.finalize().as_bytes()),
    })
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_BLOCK, batch_for};

    #[test]
    fn blocks_shrink_only_when_memory_is_short() {
        assert_eq!(batch_for(8 << 30, 24, 0), DEFAULT_BLOCK);
        assert_eq!(batch_for(8 << 30, 8, 65_536), 65_536);
        // 32 blocks of 28 cells with 24 x 24 numbers: an eighth of 32 MiB.
        assert_eq!(batch_for(32 << 20, 24, 0), 28);
        assert_eq!(batch_for(1 << 10, 24, 0), 1);
    }
}
