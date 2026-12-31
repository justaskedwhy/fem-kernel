//! Derived connectivity: computed on request, then cached and immutable.
//!
//! How edges and faces get their numbers (LLD): every edge is keyed by its
//! two global vertex numbers, low first, every face by its sorted vertex
//! list. The keys are sorted and duplicates merged; the position in the
//! sorted list is the entity number. The sort runs in parallel through
//! fem-runtime, but the result is a sorted set, so the numbering is the
//! same for any thread count (D-054).
//!
//! Vertices are numbered by sorting the point indices that are cell
//! vertices (high-order nodes are points but not vertices).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use fem_ids::warnings;
use fem_pxf::{ArrayRead, DType, PxfArray};
use fem_runtime::TaskCtx;
use fem_shm::{Allocator, NoopHook};
use smallvec::SmallVec;

use crate::mesh::{CellBlock, Mesh};
use crate::orient::{Orientations, face_code};
use crate::{MeshError, Result};

/// Compressed rows: `targets[offsets[i]..offsets[i + 1]]` is row `i`
/// (i64 offsets, i32 targets, D-076).
///
/// Both arrays live in fem-shm Segments as sealed [`PxfArray`]s, from the
/// topology's allocator, so the budget counts them and fem-host can hand
/// them to a module (shared memory when the topology was built with
/// `shared`). A `Csr` keeps one read lease on each array for its lifetime
/// (the arrays are sealed, so the lease never blocks anyone) and hands out
/// plain slices.
#[derive(Debug)]
pub struct Csr {
    offsets: PxfArray,
    targets: PxfArray,
    ro: ArrayRead,
    rt: ArrayRead,
}

impl Csr {
    /// Wraps two finished arrays: `(R+1,)` i64 offsets and i32 targets.
    pub fn from_arrays(offsets: PxfArray, targets: PxfArray) -> Result<Csr> {
        let bad = |m: String| MeshError::Check(format!("CSR table: {m}"));
        if offsets.dtype() != DType::I64 || targets.dtype() != DType::I32 {
            return Err(bad("offsets must be i64 and targets i32".into()));
        }
        let (ro, rt) = (offsets.read()?, targets.read()?);
        {
            let o = ro.as_slice::<i64>()?;
            if o.is_empty()
                || o[0] != 0
                || o.windows(2).any(|w| w[1] < w[0])
                || *o.last().expect("not empty") as usize != targets.len()
            {
                return Err(bad(format!(
                    "{} offsets do not rise from 0 to {} targets",
                    o.len(),
                    targets.len()
                )));
            }
        }
        Ok(Csr {
            offsets,
            targets,
            ro,
            rt,
        })
    }

    /// Copies rows held in vectors into segments from `alloc`.
    pub fn from_vecs(
        alloc: &Allocator,
        shared: bool,
        offsets: &[i64],
        targets: &[i32],
    ) -> Result<Csr> {
        Csr::from_arrays(
            PxfArray::from_slice(alloc, shared, &[offsets.len()], None, offsets)?,
            PxfArray::from_slice(alloc, shared, &[targets.len()], None, targets)?,
        )
    }

    /// Row `i`.
    pub fn row(&self, i: usize) -> &[i32] {
        let o = self.offsets();
        &self.targets()[o[i] as usize..o[i + 1] as usize]
    }

    /// The `rows + 1` offsets.
    pub fn offsets(&self) -> &[i64] {
        self.ro.as_slice::<i64>().expect("checked to be i64")
    }

    /// The flat targets.
    pub fn targets(&self) -> &[i32] {
        self.rt.as_slice::<i32>().expect("checked to be i32")
    }

    /// The two arrays, to share with a module or put in a PXF object.
    pub fn arrays(&self) -> (&PxfArray, &PxfArray) {
        (&self.offsets, &self.targets)
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// True with no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes held, for memory reservations (D-077).
    pub fn nbytes(&self) -> usize {
        self.offsets.len() * 8 + self.targets.len() * 4
    }

    /// The transpose: row `j` lists every `i` whose row holds `j`, in
    /// increasing order.
    pub fn transpose(&self, ncols: usize, alloc: &Allocator, shared: bool) -> Result<Csr> {
        CsrVec::transpose_of(self.offsets(), self.targets(), ncols).into_csr(alloc, shared)
    }
}

impl PartialEq for Csr {
    fn eq(&self, other: &Csr) -> bool {
        self.offsets() == other.offsets() && self.targets() == other.targets()
    }
}

/// A CSR table being built, in plain vectors (scratch, never kept).
#[derive(Debug, Default)]
pub(crate) struct CsrVec {
    offsets: Vec<i64>,
    targets: Vec<i32>,
}

impl CsrVec {
    fn from_rows(rows: impl Iterator<Item = impl AsRef<[i32]>>) -> CsrVec {
        let mut c = CsrVec {
            offsets: vec![0],
            targets: Vec::new(),
        };
        for r in rows {
            c.targets.extend_from_slice(r.as_ref());
            c.offsets.push(c.targets.len() as i64);
        }
        c
    }

    fn transpose_of(offsets: &[i64], targets: &[i32], ncols: usize) -> CsrVec {
        let mut counts = vec![0i64; ncols + 1];
        for &t in targets {
            counts[t as usize + 1] += 1;
        }
        for i in 0..ncols {
            counts[i + 1] += counts[i];
        }
        let mut fill = counts.clone();
        let mut out = vec![0i32; targets.len()];
        for i in 0..offsets.len().saturating_sub(1) {
            for &t in &targets[offsets[i] as usize..offsets[i + 1] as usize] {
                out[fill[t as usize] as usize] = i as i32;
                fill[t as usize] += 1;
            }
        }
        CsrVec {
            offsets: counts,
            targets: out,
        }
    }

    fn into_csr(self, alloc: &Allocator, shared: bool) -> Result<Csr> {
        Csr::from_vecs(alloc, shared, &self.offsets, &self.targets)
    }
}

type Key = SmallVec<[i32; 4]>;

/// Entities of one dimension: their keys and the cell-to-entity map.
#[derive(Debug)]
struct Entities {
    keys: Vec<Key>,
    cells: Arc<Csr>,
}

/// Where each tagged facet sits: `(cell, local facet)` per facet, per
/// facet block (D-020).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FacetMap {
    /// One list per facet block.
    pub blocks: Vec<Vec<(i32, u8)>>,
}

/// A coarse edge split in two by a hanging vertex (D-078). The function
/// space turns these into constraints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HangingEdge {
    /// The coarse edge.
    pub parent: i32,
    /// The two fine edges.
    pub children: [i32; 2],
    /// The hanging vertex.
    pub vertex: i32,
}

/// A coarse face split 2:1 into four fine faces (D-078): a quad by its
/// edge midpoints and its centre, a triangle by its edge midpoints. The
/// function space turns these into constraints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HangingFace {
    /// The coarse face.
    pub parent: i32,
    /// The four fine faces.
    pub children: Vec<i32>,
    /// The hanging vertices: the edge midpoints, then (quads) the centre.
    pub vertices: Vec<i32>,
}

/// The tables a run needs, declared before it starts (D-077).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TopologyNeeds {
    /// `(from, to)` for [`Topology::connectivity`].
    pub pairs: BTreeSet<(u8, u8)>,
    /// [`Topology::orientations`].
    pub orientations: bool,
    /// [`Topology::facet_map`].
    pub facet_map: bool,
}

impl TopologyNeeds {
    /// Only these connectivities.
    pub fn of(pairs: impl IntoIterator<Item = (u8, u8)>) -> TopologyNeeds {
        TopologyNeeds {
            pairs: pairs.into_iter().collect(),
            ..TopologyNeeds::default()
        }
    }

    /// What either of the two needs.
    pub fn merge(&mut self, other: TopologyNeeds) {
        self.pairs.extend(other.pairs);
        self.orientations |= other.orientations;
        self.facet_map |= other.facet_map;
    }

    /// At most this many bytes of tables, to reserve before they are built.
    /// How many entities are shared is known only afterwards, so an entity
    /// counts once per cell it is on where its number matters. The keys
    /// ([`Topology::plain_bytes`]) are left out: this way they would count
    /// several times over.
    pub fn bytes(&self, mesh: &Mesh) -> Result<u64> {
        let t = mesh.dim;
        // Per dimension: entities of every cell, and the most vertices one
        // has.
        let (mut on_cells, mut corners) = ([0u64; 4], [1u64; 4]);
        let blocks = mesh.blocks();
        mesh.for_each_cell(|b, c, v| {
            on_cells[0] += v.len() as u64;
            let fixed = matches!(blocks[b], CellBlock::Fixed { .. });
            if fixed && c > 0 {
                return;
            }
            let n = if fixed { blocks[b].len() as u64 } else { 1 };
            for d in 1..t {
                let local = local_entities(mesh, b, c, v.len(), d);
                on_cells[d as usize] += n * local.len() as u64;
                let most = local.iter().map(|e| e.len() as u64).max().unwrap_or(0);
                corners[d as usize] = corners[d as usize].max(most);
            }
        })?;
        let cells = mesh.num_cells() as u64;
        let table = |rows: u64, entries: u64| (rows + 1) * 8 + entries * 4;
        let from_cells = |d: u8| table(cells, on_cells[d as usize]);
        // Tables other tables are made from are kept as well.
        let mut pairs = self.pairs.clone();
        for &(a, b) in &self.pairs {
            pairs.extend([a, b].iter().filter(|d| **d < t).map(|d| (t, *d)));
            if a > b && a < t && b > 0 {
                pairs.insert((a, t));
            } else if a < b && b < t {
                pairs.insert((b, a));
            }
        }
        if self.facet_map && t > 0 {
            pairs.extend([(t, t - 1), (t - 1, t)]);
        }
        pairs.insert((t, 0));
        let mut sum = 0;
        for (a, b) in pairs {
            let (na, nb) = (on_cells[a as usize % 4], on_cells[b as usize % 4]);
            sum += match (a, b) {
                (a, b) if a == t => from_cells(b),
                (_, b) if b == t => table(na, na),
                // A face has as many edges as corners.
                (a, b) if a > b => table(na, na * corners[a as usize]),
                (_, b) => table(na, nb * corners[b as usize]),
            };
        }
        if self.orientations {
            let faces = if t == 3 { on_cells[2] } else { 0 };
            sum += cells * 4 + faces * 2;
        }
        Ok(sum)
    }
}

/// Derived connectivity of one mesh (LLD `Topology`).
#[derive(Debug)]
pub struct Topology {
    mesh: Arc<Mesh>,
    alloc: Arc<Allocator>,
    shared: bool,
    tdim: u8,
    base: OnceLock<Arc<Base>>,
    entities: [OnceLock<Arc<Entities>>; 3],
    conn: [[OnceLock<Arc<Csr>>; 4]; 4],
    orient: OnceLock<Arc<Orientations>>,
    facet_map: OnceLock<Arc<FacetMap>>,
    hanging: OnceLock<Arc<Vec<HangingEdge>>>,
    hanging_faces: OnceLock<Arc<Vec<HangingFace>>>,
    declared_done: AtomicBool,
    undeclared: Mutex<Vec<String>>,
}

#[derive(Debug)]
struct Base {
    vertex_points: Vec<i32>,
    point_vertex: Vec<i32>,
    cell_vertices: Arc<Csr>,
    cell_block: Vec<u16>,
    /// Global number of the first cell of each block.
    block_start: Vec<usize>,
}

impl Base {
    /// Block and number inside the block of global cell `c`.
    fn local(&self, c: usize) -> (usize, usize) {
        let b = self.cell_block[c] as usize;
        (b, c - self.block_start[b])
    }
}

/// Local sub-entities of one cell (`cell` counted inside its block), as
/// local vertex lists.
pub(crate) fn local_entities(
    mesh: &Mesh,
    block: usize,
    cell: usize,
    nverts: usize,
    d: u8,
) -> Vec<SmallVec<[u8; 8]>> {
    match &mesh.blocks()[block] {
        CellBlock::Fixed { refcell, .. } => refcell.sub_entities(d).to_vec(),
        CellBlock::Poly {
            faces: Some(pf), ..
        } => pf.local(cell, d).to_vec(),
        CellBlock::Poly { .. } => match d {
            1 => (0..nverts)
                .map(|i| SmallVec::from_slice(&[i as u8, ((i + 1) % nverts) as u8]))
                .collect(),
            2 => vec![(0..nverts as u8).collect()],
            _ => vec![],
        },
    }
}

impl Topology {
    /// Topology of a mesh, its tables in private heap memory outside any
    /// budget (tools and tests). Nothing is computed until asked for.
    pub fn new(mesh: Arc<Mesh>) -> Topology {
        Topology::with_allocator(mesh, Allocator::new(Arc::new(NoopHook)), false)
    }

    /// Topology whose tables come from `alloc` (fem-store's, so the budget
    /// sees them), in shared memory when `shared` so fem-host can pass them
    /// to T1 modules (D-121).
    pub fn with_allocator(
        mesh: Arc<Mesh>,
        alloc: impl Into<Arc<Allocator>>,
        shared: bool,
    ) -> Topology {
        Topology {
            tdim: mesh.dim,
            alloc: alloc.into(),
            shared,
            mesh,
            base: OnceLock::new(),
            entities: Default::default(),
            conn: Default::default(),
            orient: OnceLock::new(),
            facet_map: OnceLock::new(),
            hanging: OnceLock::new(),
            hanging_faces: OnceLock::new(),
            declared_done: AtomicBool::new(false),
            undeclared: Mutex::new(Vec::new()),
        }
    }

    /// The mesh.
    pub fn mesh(&self) -> &Arc<Mesh> {
        &self.mesh
    }

    /// The allocator the tables come from, and whether they are shared.
    pub fn allocator(&self) -> (&Allocator, bool) {
        (&self.alloc, self.shared)
    }

    /// Topological dimension.
    pub fn dim(&self) -> u8 {
        self.tdim
    }

    /// Builds what the plan declared (D-077), then marks the topology so
    /// that anything built later logs `mesh.topology_jit`.
    pub fn build_declared(&self, ctx: &TaskCtx, needs: &TopologyNeeds) -> Result<()> {
        for &(f, t) in &needs.pairs {
            self.connectivity(ctx, f, t)?;
        }
        if needs.orientations {
            self.orientations(ctx)?;
        }
        if needs.facet_map {
            self.facet_map(ctx)?;
        }
        self.declared_done.store(true, Ordering::Release);
        Ok(())
    }

    /// What was built during the run because nothing had declared it.
    pub fn undeclared(&self) -> Vec<String> {
        let list = self.undeclared.lock();
        list.unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn jit(&self, what: &str) {
        if self.declared_done.load(Ordering::Acquire) {
            let list = self.undeclared.lock();
            let mut list = list.unwrap_or_else(|e| e.into_inner());
            list.push(what.to_string());
            tracing::warn!(
                target: "mesh.topology_jit",
                code = %warnings::MESH_TOPOLOGY_JIT,
                "topology {what} was not declared; built during the run"
            );
        }
    }

    fn base(&self) -> Result<&Arc<Base>> {
        if let Some(b) = self.base.get() {
            return Ok(b);
        }
        let mesh = &self.mesh;
        let mut rows: Vec<i32> = Vec::new();
        let mut offsets = vec![0i64];
        let mut cell_block = Vec::with_capacity(mesh.num_cells());
        mesh.for_each_cell(|b, _, v| {
            rows.extend_from_slice(v);
            offsets.push(rows.len() as i64);
            cell_block.push(b as u16);
        })?;
        let mut used: Vec<i32> = rows.clone();
        used.sort_unstable();
        used.dedup();
        let mut point_vertex = vec![-1i32; mesh.num_points()];
        for (v, &p) in used.iter().enumerate() {
            point_vertex[p as usize] = v as i32;
        }
        for t in &mut rows {
            *t = point_vertex[*t as usize];
        }
        let base = Arc::new(Base {
            vertex_points: used,
            point_vertex,
            cell_vertices: Arc::new(Csr::from_vecs(&self.alloc, self.shared, &offsets, &rows)?),
            cell_block,
            block_start: mesh.block_starts(),
        });
        Ok(self.base.get_or_init(|| base))
    }

    /// Number of entities of dimension `d` (vertices for 0, cells for the
    /// mesh dimension). Builds that dimension's entities if needed.
    pub fn count(&self, ctx: &TaskCtx, d: u8) -> Result<usize> {
        Ok(match d {
            0 => self.base()?.vertex_points.len(),
            d if d == self.tdim => self.mesh.num_cells(),
            d if d < self.tdim => self.entities(ctx, d)?.keys.len(),
            _ => 0,
        })
    }

    /// Point index of every vertex.
    pub fn vertex_points(&self) -> Result<&[i32]> {
        Ok(&self.base()?.vertex_points)
    }

    /// Vertex number of a point, or `None` for a high-order node.
    pub fn point_vertex(&self, point: i32) -> Result<Option<i32>> {
        Ok(self
            .base()?
            .point_vertex
            .get(point as usize)
            .copied()
            .filter(|&v| v >= 0))
    }

    /// The block of every cell (global cell order).
    pub fn cell_blocks(&self) -> Result<&[u16]> {
        Ok(&self.base()?.cell_block)
    }

    fn entities(&self, ctx: &TaskCtx, d: u8) -> Result<&Arc<Entities>> {
        let slot = &self.entities[d as usize - 1];
        if let Some(e) = slot.get() {
            return Ok(e);
        }
        self.jit(&format!("entities of dimension {d}"));
        let base = self.base()?.clone();
        let mesh = &self.mesh;
        let ncells = mesh.num_cells();
        let keys_of = |c: usize| -> Vec<Key> {
            let v = base.cell_vertices.row(c);
            let (b, lc) = base.local(c);
            local_entities(mesh, b, lc, v.len(), d)
                .iter()
                .map(|l| {
                    let mut k: Key = l.iter().map(|&i| v[i as usize]).collect();
                    k.sort_unstable();
                    k
                })
                .collect()
        };
        let keys = ctx.par_reduce(
            ncells,
            |r| {
                let mut ks: Vec<Key> = r.flat_map(keys_of).collect();
                ks.sort_unstable();
                ks.dedup();
                ks
            },
            merge_sorted,
        );
        let ids: Vec<Vec<i32>> = ctx.par_reduce(
            ncells,
            |r| {
                r.map(|c| {
                    keys_of(c)
                        .iter()
                        .map(|k| keys.binary_search(k).expect("key was collected") as i32)
                        .collect::<Vec<i32>>()
                })
                .collect::<Vec<_>>()
            },
            |mut a, b| {
                a.extend(b);
                a
            },
        );
        let e = Arc::new(Entities {
            keys,
            cells: Arc::new(CsrVec::from_rows(ids.iter()).into_csr(&self.alloc, self.shared)?),
        });
        Ok(slot.get_or_init(|| e))
    }

    /// Connectivity from entities of dimension `from` to those of dimension
    /// `to` (D-077: built in parallel the first time, then cached).
    ///
    /// Rows from cells keep the cell's local order; rows from an entity to
    /// vertices are sorted; transposed rows are in increasing order.
    pub fn connectivity(&self, ctx: &TaskCtx, from: u8, to: u8) -> Result<Arc<Csr>> {
        let t = self.tdim;
        if from > t || to > t || from == to {
            return Err(MeshError::Check(format!(
                "connectivity ({from}, {to}) does not exist for a {t}D mesh"
            )));
        }
        let slot = &self.conn[from as usize][to as usize];
        if let Some(c) = slot.get() {
            return Ok(c.clone());
        }
        let csr = if from == t && to == 0 {
            self.base()?.cell_vertices.clone()
        } else if from == t {
            self.entities(ctx, to)?.cells.clone()
        } else if to == 0 {
            self.jit(&format!("({from}, 0)"));
            Arc::new(
                CsrVec::from_rows(self.entities(ctx, from)?.keys.iter())
                    .into_csr(&self.alloc, self.shared)?,
            )
        } else if from < to {
            self.jit(&format!("({from}, {to})"));
            let n = self.count(ctx, from)?;
            let up = self
                .connectivity(ctx, to, from)?
                .transpose(n, &self.alloc, self.shared)?;
            // Plates and bars in space may branch.
            if from + 1 == t && to == t && t == self.mesh.gdim {
                if let Some(f) = (0..n).find(|&f| up.row(f).len() > 2) {
                    let points = &self.base()?.vertex_points;
                    let v: Vec<i32> = match from {
                        0 => vec![f as i32],
                        _ => self.entities(ctx, from)?.keys[f].to_vec(),
                    };
                    return Err(MeshError::SharedFacet {
                        cells: up.row(f).to_vec(),
                        points: v.iter().map(|&v| points[v as usize]).collect(),
                    });
                }
            }
            Arc::new(up)
        } else {
            self.jit(&format!("({from}, {to})"));
            Arc::new(
                self.down(ctx, from, to)?
                    .into_csr(&self.alloc, self.shared)?,
            )
        };
        Ok(slot.get_or_init(|| csr).clone())
    }

    /// (from, to) for t > from > to > 0: through the first cell of each
    /// `from` entity.
    fn down(&self, ctx: &TaskCtx, from: u8, to: u8) -> Result<CsrVec> {
        let base = self.base()?.clone();
        let up = self.connectivity(ctx, from, self.tdim)?;
        let c_from = self.connectivity(ctx, self.tdim, from)?;
        let c_to = self.connectivity(ctx, self.tdim, to)?;
        let n = up.len();
        let rows: Vec<Vec<i32>> = (0..n)
            .map(|e| {
                let c = up.row(e)[0] as usize;
                let (b, lc) = base.local(c);
                let nv = base.cell_vertices.row(c).len();
                let local = c_from
                    .row(c)
                    .iter()
                    .position(|&x| x as usize == e)
                    .expect("entity in its cell");
                let fl = &local_entities(&self.mesh, b, lc, nv, from)[local];
                local_entities(&self.mesh, b, lc, nv, to)
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l.iter().all(|v| fl.contains(v)))
                    .map(|(i, _)| c_to.row(c)[i])
                    .collect()
            })
            .collect();
        Ok(CsrVec::from_rows(rows.iter()))
    }

    /// Per-cell edge flips and face permutation codes (D-024).
    pub fn orientations(&self, _ctx: &TaskCtx) -> Result<Arc<Orientations>> {
        if let Some(o) = self.orient.get() {
            return Ok(o.clone());
        }
        self.jit("orientations");
        let base = self.base()?;
        let n = base.cell_vertices.len();
        let mut edge_flips = vec![0u32; n];
        let max_faces = self
            .mesh
            .blocks()
            .iter()
            .map(|b| match (b.refcell(), b.poly_faces()) {
                (Some(r), _) if r.dim == 3 => r.count(2),
                (_, Some(pf)) => pf.max_faces(),
                _ => 0,
            })
            .max()
            .unwrap_or(0);
        let mut face_perms = vec![0u8; n * max_faces];
        let has_poly = self
            .mesh
            .blocks()
            .iter()
            .any(|b| matches!(b, CellBlock::Poly { .. }));
        let (mut poly_off, mut poly_flips) = (vec![0i64], Vec::<u8>::new());
        for (c, flips) in edge_flips.iter_mut().enumerate() {
            let v = base.cell_vertices.row(c);
            let (b, lc) = base.local(c);
            let poly = has_poly && matches!(self.mesh.blocks()[b], CellBlock::Poly { .. });
            if self.tdim >= 2 {
                for (i, e) in local_entities(&self.mesh, b, lc, v.len(), 1)
                    .iter()
                    .enumerate()
                {
                    let flip = v[e[0] as usize] > v[e[1] as usize];
                    if flip && i < 32 {
                        *flips |= 1 << i;
                    }
                    if poly {
                        poly_flips.push(flip as u8);
                    }
                }
            }
            if has_poly {
                poly_off.push(poly_flips.len() as i64);
            }
            if self.tdim == 3 {
                for (i, f) in local_entities(&self.mesh, b, lc, v.len(), 2)
                    .iter()
                    .enumerate()
                {
                    let g: SmallVec<[i32; 8]> = f.iter().map(|&l| v[l as usize]).collect();
                    face_perms[c * max_faces + i] = face_code(&g);
                }
            }
        }
        let o = Arc::new(Orientations::new(
            &self.alloc,
            self.shared,
            &edge_flips,
            &face_perms,
            max_faces,
            has_poly.then_some((&poly_off[..], &poly_flips[..])),
        )?);
        Ok(self.orient.get_or_init(|| o).clone())
    }

    /// Where each facet of each facet block sits: its cell and the local
    /// facet number. Errors with `mesh.facet_not_found` for a facet that is
    /// not on any cell.
    pub fn facet_map(&self, ctx: &TaskCtx) -> Result<Arc<FacetMap>> {
        if let Some(f) = self.facet_map.get() {
            return Ok(f.clone());
        }
        self.jit("facet map");
        let t = self.tdim;
        let fd = t.saturating_sub(1);
        let base = self.base()?.clone();
        let mut blocks = Vec::new();
        for (fb, block) in self.mesh.facets().iter().enumerate() {
            let layout = block.refcell.layout(block.order).expect("resolved");
            let r = block.conn.read()?;
            let k = block.conn.shape()[1].max(1);
            let mut out = Vec::new();
            for (fi, row) in r.as_slice::<i32>()?.chunks_exact(k).enumerate() {
                let not_found = MeshError::FacetNotFound {
                    block: fb,
                    facet: fi,
                    dim: fd,
                };
                let mut key: Key = SmallVec::new();
                for &n in &layout.vertex_nodes {
                    let p = row[n as usize];
                    match base
                        .point_vertex
                        .get(p as usize)
                        .copied()
                        .filter(|&v| v >= 0)
                    {
                        Some(v) => key.push(v),
                        None => return Err(not_found),
                    }
                }
                key.sort_unstable();
                let entity = if fd == 0 {
                    key[0] as usize
                } else {
                    let e = self.entities(ctx, fd)?;
                    match e.keys.binary_search(&key) {
                        Ok(i) => i,
                        Err(_) => return Err(not_found),
                    }
                };
                let up = self.connectivity(ctx, fd, t)?;
                let cell = up.row(entity)[0];
                let local = if fd == 0 {
                    base.cell_vertices
                        .row(cell as usize)
                        .iter()
                        .position(|&v| v as usize == entity)
                } else {
                    self.connectivity(ctx, t, fd)?
                        .row(cell as usize)
                        .iter()
                        .position(|&x| x as usize == entity)
                }
                .expect("entity in its cell");
                out.push((cell, local as u8));
            }
            blocks.push(out);
        }
        let fm = Arc::new(FacetMap { blocks });
        Ok(self.facet_map.get_or_init(|| fm).clone())
    }

    /// Hanging edges of a non-conforming mesh (D-078): a coarse edge
    /// `(a, b)` and the two fine edges `(a, m)`, `(m, b)` through a vertex
    /// `m` at its midpoint region (on the segment). A conforming mesh never
    /// has a vertex inside an edge, so any such triple is a hanging edge;
    /// this covers 2:1 refined edges in 2D and in 3D (around hanging faces
    /// and alone).
    pub fn hanging_edges(&self, ctx: &TaskCtx) -> Result<Arc<Vec<HangingEdge>>> {
        if let Some(h) = self.hanging.get() {
            return Ok(h.clone());
        }
        let mut out = Vec::new();
        if self.tdim >= 2 && self.mesh.has_hanging_faces() {
            let ent = self.entities(ctx, 1)?;
            let base = self.base()?;
            let r = self.mesh.points().read()?;
            let x = r.as_slice::<f64>()?;
            let pos = |v: i32| -> [f64; 3] {
                let p = base.vertex_points[v as usize] as usize * 3;
                [x[p], x[p + 1], x[p + 2]]
            };
            let find = |a: i32, b: i32| -> Option<usize> {
                let k: Key = SmallVec::from_slice(&[a.min(b), a.max(b)]);
                ent.keys.binary_search(&k).ok()
            };
            // Edges by vertex.
            let mut by_vertex: Vec<Vec<usize>> = vec![Vec::new(); base.vertex_points.len()];
            for (e, k) in ent.keys.iter().enumerate() {
                for &v in k {
                    by_vertex[v as usize].push(e);
                }
            }
            for (e, k) in ent.keys.iter().enumerate() {
                let (a, b) = (k[0], k[1]);
                for &e1 in &by_vertex[a as usize] {
                    if e1 == e {
                        continue;
                    }
                    let m = if ent.keys[e1][0] == a {
                        ent.keys[e1][1]
                    } else {
                        ent.keys[e1][0]
                    };
                    let Some(e2) = find(m, b) else { continue };
                    let (pa, pb, pm) = (pos(a), pos(b), pos(m));
                    let d = |p: [f64; 3], q: [f64; 3]| {
                        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2))
                            .sqrt()
                    };
                    let ab = d(pa, pb);
                    if (d(pa, pm) + d(pm, pb) - ab).abs() <= 1e-10 * ab {
                        out.push(HangingEdge {
                            parent: e as i32,
                            children: [e1 as i32, e2 as i32],
                            vertex: m,
                        });
                    }
                }
            }
            out.sort_by_key(|h| h.parent);
        }
        let h = Arc::new(out);
        Ok(self.hanging.get_or_init(|| h).clone())
    }

    /// Hanging faces of a non-conforming 3D mesh (D-078): a coarse face
    /// whose edges are all hanging (see [`Topology::hanging_edges`]) and
    /// whose area is covered by the four faces of a 2:1 split, each a face
    /// of the mesh: for a quad, one per corner through the two edge
    /// midpoints and a shared centre vertex; for a triangle, one per
    /// corner and the middle one. Anisotropic splits are not detected.
    pub fn hanging_faces(&self, ctx: &TaskCtx) -> Result<Arc<Vec<HangingFace>>> {
        if let Some(h) = self.hanging_faces.get() {
            return Ok(h.clone());
        }
        let mut out = Vec::new();
        if self.tdim == 3 && self.mesh.has_hanging_faces() {
            let edges = self.hanging_edges(ctx)?;
            let mid: std::collections::HashMap<i32, i32> =
                edges.iter().map(|h| (h.parent, h.vertex)).collect();
            let faces = self.entities(ctx, 2)?.clone();
            let f2e = self.connectivity(ctx, 2, 1)?;
            let v2f = self.connectivity(ctx, 0, 2)?;
            let e2v = self.connectivity(ctx, 1, 0)?;
            let find = |mut k: Key| -> Option<i32> {
                k.sort_unstable();
                faces.keys.binary_search(&k).ok().map(|f| f as i32)
            };
            for (f, key) in faces.keys.iter().enumerate() {
                let fe = f2e.row(f);
                let Some(ms) = fe
                    .iter()
                    .map(|e| mid.get(e).copied())
                    .collect::<Option<Vec<i32>>>()
                else {
                    continue;
                };
                // Midpoint of the edge between two corners of the face.
                let m_of = |a: i32, b: i32| -> Option<i32> {
                    fe.iter()
                        .zip(&ms)
                        .find(|(e, _)| {
                            let v = e2v.row(**e as usize);
                            (v[0] == a && v[1] == b) || (v[0] == b && v[1] == a)
                        })
                        .map(|(_, &m)| m)
                };
                let found = if key.len() == 3 {
                    let (v0, v1, v2) = (key[0], key[1], key[2]);
                    let (Some(m01), Some(m12), Some(m02)) =
                        (m_of(v0, v1), m_of(v1, v2), m_of(v0, v2))
                    else {
                        continue;
                    };
                    [
                        [v0, m01, m02],
                        [v1, m01, m12],
                        [v2, m02, m12],
                        [m01, m12, m02],
                    ]
                    .iter()
                    .map(|c| find(SmallVec::from_slice(c)))
                    .collect::<Option<Vec<i32>>>()
                    .map(|ch| (ch, vec![m01, m12, m02]))
                } else {
                    // Each corner and its two neighbours along the face's edges.
                    let mut children = Vec::new();
                    let mut centre = None;
                    let mut ok = true;
                    for &v in key {
                        let nb: Vec<i32> = fe
                            .iter()
                            .map(|e| e2v.row(*e as usize))
                            .filter(|ev| ev.contains(&v))
                            .map(|ev| if ev[0] == v { ev[1] } else { ev[0] })
                            .collect();
                        let (Some(m1), Some(m2)) = (
                            nb.first().and_then(|&b| m_of(v, b)),
                            nb.get(1).and_then(|&b| m_of(v, b)),
                        ) else {
                            ok = false;
                            break;
                        };
                        // A four-vertex face through v, m1 and m2.
                        let child = v2f.row(v as usize).iter().copied().find(|&g| {
                            let k = &faces.keys[g as usize];
                            k.len() == 4 && k.contains(&m1) && k.contains(&m2)
                        });
                        let Some(g) = child else {
                            ok = false;
                            break;
                        };
                        let c = faces.keys[g as usize]
                            .iter()
                            .copied()
                            .find(|&u| u != v && u != m1 && u != m2)
                            .expect("four vertices");
                        if centre.is_some_and(|x| x != c) {
                            ok = false;
                            break;
                        }
                        centre = Some(c);
                        children.push(g);
                    }
                    (ok && children.len() == 4).then(|| {
                        let mut vs = ms.clone();
                        vs.push(centre.expect("set"));
                        (children, vs)
                    })
                };
                if let Some((children, vertices)) = found {
                    out.push(HangingFace {
                        parent: f as i32,
                        children,
                        vertices,
                    });
                }
            }
        }
        let h = Arc::new(out);
        Ok(self.hanging_faces.get_or_init(|| h).clone())
    }

    /// Bytes of what was built so far and is not in segments of the
    /// allocator: the sorted vertex keys.
    pub fn plain_bytes(&self) -> usize {
        let base = self.base.get().map_or(0, |b| b.vertex_points.len() * 8);
        let keys = self.entities.iter().filter_map(OnceLock::get);
        let keys = keys.map(|e| e.keys.len() * std::mem::size_of::<Key>());
        base + keys.sum::<usize>()
    }

    /// Bytes held by everything built so far.
    pub fn nbytes(&self) -> usize {
        let mut n = self.plain_bytes();
        n += self.base.get().map_or(0, |b| b.cell_vertices.nbytes());
        for e in self.entities.iter().filter_map(OnceLock::get) {
            n += e.cells.nbytes();
        }
        for row in &self.conn {
            for c in row.iter().filter_map(OnceLock::get) {
                n += c.nbytes();
            }
        }
        n + self.orient.get().map_or(0, |o| o.nbytes())
    }
}

/// Merges two sorted, duplicate-free lists into one.
fn merge_sorted(a: Vec<Key>, b: Vec<Key>) -> Vec<Key> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i].clone());
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j].clone());
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i].clone());
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}
