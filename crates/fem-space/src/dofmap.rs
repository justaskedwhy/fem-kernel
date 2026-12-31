//! The dof map and the kernel's default function space: dofs numbered
//! entity by entity (deterministic, D-054), shared entities oriented
//! (D-024), RCM renumbering on by default (D-083), hanging-node
//! constraints (D-078).

use std::sync::Arc;

use fem_mesh::{CellBlock, Csr, Mesh, Topology, TopologyNeeds};
use fem_pxf::{ArrayPath, ArrayRead, DType, PxfArray, PxfObject, PxfType, types};
use fem_runtime::TaskCtx;
use fem_shm::Allocator;
use fem_units::Unit;
use serde_json::json;

use crate::constraints::Constraints;
use crate::element::Element;
use crate::geometry::{GeomTable, GeometryMap, NodeGeometry};
use crate::poly;
use crate::space::{BlockElements, SpaceBuilder, SpaceParts};
use crate::{Result, SpaceError};

/// Which global dofs each cell touches (LLD `DofMap`). Stored per node:
/// with a block size `b`, node `n` carries dofs `n*b .. n*b + b`
/// (interleaved, L-35).
///
/// The cell-to-node table is a [`Csr`] of sealed PxfArrays in fem-shm
/// Segments, from the topology's allocator (D-121), so the budget counts
/// it and fem-host can hand it to a module; so are the node coordinates.
#[derive(Debug)]
pub struct DofMap {
    cells: Csr,
    num_nodes: usize,
    block_size: usize,
    coords: Option<(PxfArray, ArrayRead)>,
}

impl PartialEq for DofMap {
    fn eq(&self, o: &DofMap) -> bool {
        self.cells == o.cells
            && self.num_nodes == o.num_nodes
            && self.block_size == o.block_size
            && self.node_coords() == o.node_coords()
    }
}

impl DofMap {
    /// A map from finished arrays: the cell-to-node table, and optionally
    /// `(num_nodes, 3)` f64 node coordinates. What a module-backed builder
    /// returns.
    pub fn from_arrays(
        cells: Csr,
        num_nodes: usize,
        block_size: usize,
        coords: Option<PxfArray>,
    ) -> Result<DofMap> {
        let coords = match coords {
            Some(a) => {
                if a.dtype() != DType::F64 || a.shape() != [num_nodes, 3] {
                    return Err(SpaceError::Pxf(fem_pxf::PxfError::Shape {
                        path: "node_coords".into(),
                        message: format!(
                            "{:?} {:?} for {num_nodes} nodes (want f64 ({num_nodes}, 3))",
                            a.dtype(),
                            a.shape()
                        ),
                    }));
                }
                let r = a.read()?;
                Some((a, r))
            }
            None => None,
        };
        Ok(DofMap {
            cells,
            num_nodes,
            block_size: block_size.max(1),
            coords,
        })
    }

    /// Reads a `DofMap/1.0` object, or the same arrays of a `SpaceParts/1.0`.
    pub fn from_pxf(obj: &PxfObject, alloc: &Allocator) -> Result<DofMap> {
        let of = |key: &str| obj.meta()[key].as_u64().unwrap_or(0) as usize;
        let block = of("block_size").max(1);
        let (nodes, dofs) = (of("num_nodes"), of("num_dofs"));
        if nodes * block != dofs {
            return Err(SpaceError::Pxf(fem_pxf::PxfError::Schema {
                schema: "DofMap/1.0".into(),
                message: format!(
                    "num_dofs is {dofs}, but {nodes} nodes (num_nodes) with {block} unknowns each (block_size) have {}",
                    nodes * block
                ),
            }));
        }
        let cells = match (obj.get("cell_nodes"), obj.get("offsets"), obj.get("nodes")) {
            (Some(a), _, _) => {
                let (c, l) = (a.shape()[0], a.shape()[1]);
                let offsets: Vec<i64> = (0..=c).map(|k| (k * l) as i64).collect();
                let offsets = PxfArray::from_slice(alloc, false, &[c + 1], None, &offsets)?;
                Csr::from_arrays(offsets, a.reshaped(&[c * l])?)?
            }
            (None, Some(o), Some(d)) => Csr::from_arrays(o.clone(), d.clone())?,
            _ => {
                return Err(SpaceError::Pxf(fem_pxf::PxfError::Shape {
                    path: "cell_nodes".into(),
                    message: match obj.get("cell_dofs") {
                        Some(_) => {
                            "cell_dofs is called cell_nodes: it holds the nodes of each cell".into()
                        }
                        None => "a dof map has cell_nodes, or offsets and nodes".into(),
                    },
                }));
            }
        };
        let coords = obj.get("node_coords").cloned();
        DofMap::from_arrays(cells, nodes, block, coords)
    }

    /// A map from plain vectors, copied into segments from `alloc`
    /// (shared memory when `shared`).
    pub fn from_vecs(
        alloc: &Allocator,
        shared: bool,
        offsets: &[i64],
        cell_nodes: &[i32],
        num_nodes: usize,
        block_size: usize,
        coords: Option<&[[f64; 3]]>,
        length_unit: Option<Unit>,
    ) -> Result<DofMap> {
        let cells = Csr::from_vecs(alloc, shared, offsets, cell_nodes)?;
        let coords = match coords {
            Some(x) => Some(PxfArray::from_slice(
                alloc,
                shared,
                &[x.len(), 3],
                length_unit,
                x.as_flattened(),
            )?),
            None => None,
        };
        DofMap::from_arrays(cells, num_nodes, block_size, coords)
    }

    /// Nodes of cell `c`.
    pub fn cell(&self, c: usize) -> &[i32] {
        self.cells.row(c)
    }

    /// The cell-to-node table.
    pub fn cells(&self) -> &Csr {
        &self.cells
    }

    /// Per global cell: offsets into [`DofMap::cell_nodes`] (`C + 1`).
    pub fn offsets(&self) -> &[i64] {
        self.cells.offsets()
    }

    /// Node numbers of every cell, in the element's local order.
    pub fn cell_nodes(&self) -> &[i32] {
        self.cells.targets()
    }

    /// Number of cells.
    pub fn num_cells(&self) -> usize {
        self.cells.len()
    }

    /// Number of nodes.
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Interleaved components per node.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Total dofs (nodes x block size).
    pub fn num_dofs(&self) -> usize {
        self.num_nodes * self.block_size
    }

    /// Physical coordinates of each node (nodal spaces).
    pub fn node_coords(&self) -> Option<&[[f64; 3]]> {
        self.coords.as_ref().map(|(_, r)| {
            bytemuck::cast_slice::<f64, [f64; 3]>(r.as_slice::<f64>().expect("f64 array"))
        })
    }

    /// The node coordinates array, to share with a module.
    pub fn node_coords_array(&self) -> Option<&PxfArray> {
        self.coords.as_ref().map(|(a, _)| a)
    }

    /// Dofs of cell `c`, components interleaved: node 0 comp 0, node 0
    /// comp 1, ..., node 1 comp 0, ...
    pub fn cell_dofs(&self, c: usize) -> Vec<i32> {
        let b = self.block_size as i32;
        self.cell(c)
            .iter()
            .flat_map(|&n| (0..b).map(move |k| n * b + k))
            .collect()
    }

    /// The map as a `DofMap/1.0` object (node numbers; `block_size` in the
    /// meta). Uniform cells give `cell_nodes (C, L)`, mixed ones CSR. The
    /// cell table's segments are shared, not copied; `node_coords` has one row per
    /// node.
    pub fn to_pxf(&self, alloc: &Allocator, length_unit: Unit) -> Result<PxfObject> {
        let meta = json!({"num_nodes": self.num_nodes, "num_dofs": self.num_dofs(), "block_size": self.block_size});
        let c = self.num_cells();
        let o = self.offsets();
        let lens: Vec<i64> = o.windows(2).map(|w| w[1] - w[0]).collect();
        let uniform = lens.windows(2).all(|w| w[0] == w[1]);
        let mut arrays = std::collections::BTreeMap::new();
        let (off, tgt) = self.cells.arrays();
        if uniform {
            let l = lens.first().copied().unwrap_or(0) as usize;
            arrays.insert(ArrayPath::new("cell_nodes")?, tgt.reshaped(&[c, l])?);
        } else {
            arrays.insert(ArrayPath::new("offsets")?, off.clone());
            arrays.insert(ArrayPath::new("nodes")?, tgt.clone());
        }
        if let Some(x) = self.node_coords() {
            let own = self.coords.as_ref().map(|(a, _)| a);
            let a = match own.filter(|a| a.unit() == Some(length_unit)) {
                Some(a) => a.clone(),
                None => {
                    let shape = [x.len(), 3];
                    PxfArray::from_slice(alloc, false, &shape, Some(length_unit), x.as_flattened())?
                }
            };
            arrays.insert(ArrayPath::new("node_coords")?, a);
        }
        Ok(PxfObject::assemble(
            fem_pxf::Header::new(types::DofMap::SCHEMA, meta),
            arrays,
        )?)
    }
}

/// A dof map being built by the default space, in plain vectors.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NodeMap {
    pub(crate) offsets: Vec<i64>,
    pub(crate) cell_nodes: Vec<i32>,
    pub(crate) num_nodes: usize,
    pub(crate) block_size: usize,
    pub(crate) node_coords: Option<Vec<[f64; 3]>>,
}

impl NodeMap {
    /// Nodes of cell `c`.
    pub(crate) fn cell(&self, c: usize) -> &[i32] {
        &self.cell_nodes[self.offsets[c] as usize..self.offsets[c + 1] as usize]
    }

    /// Number of cells.
    pub(crate) fn num_cells(&self) -> usize {
        self.offsets.len() - 1
    }
}

/// The kernel's default function space (D-060).
#[derive(Clone, Debug)]
pub struct DefaultSpace {
    /// Reverse Cuthill-McKee renumbering for locality (D-083: on by
    /// default, can be switched off).
    pub renumber: bool,
}

impl Default for DefaultSpace {
    fn default() -> Self {
        DefaultSpace { renumber: true }
    }
}

fn mismatch(msg: String) -> SpaceError {
    SpaceError::ShareMismatch {
        source_name: "default function space".into(),
        msg,
    }
}

impl SpaceBuilder for DefaultSpace {
    fn name(&self) -> &str {
        "default function space"
    }

    fn needs(&self, mesh: &Mesh, elems: &BlockElements) -> TopologyNeeds {
        let t = mesh.dim;
        let with_dofs = |d: &u8| {
            let mut specs = elems.iter().map(|e| e.spec());
            specs.any(|s| s.dofs_per_entity[*d as usize] > 0)
        };
        let mut n = TopologyNeeds::of((0..t).filter(with_dofs).map(|d| (t, d)));
        n.orientations = t >= 2;
        let h1 = elems.iter().all(|e| e.spec().continuity == "H1");
        if h1 && t >= 2 && mesh.has_hanging_faces() {
            n.pairs.extend([(t, 1), (1, 0)]);
            if t == 3 {
                n.pairs.extend([(3, 2), (2, 0), (2, 1), (2, 3), (0, 2)]);
            }
        }
        n
    }

    fn build(&self, ctx: &TaskCtx, topo: &Topology, elems: &BlockElements) -> Result<SpaceParts> {
        let mesh = topo.mesh().clone();
        let tdim = topo.dim();
        if elems.len() != mesh.blocks().len() {
            return Err(mismatch(format!(
                "{} elements given for {} cell blocks",
                elems.len(),
                mesh.blocks().len()
            )));
        }
        for (b, (blk, el)) in mesh.blocks().iter().zip(elems.iter()).enumerate() {
            let ok = match blk {
                CellBlock::Fixed { refcell, .. } => refcell.name == el.refcell().name,
                CellBlock::Poly { .. } => false,
            };
            if !ok {
                return Err(SpaceError::ElementCell {
                    element: format!("{} order {}", el.spec().family, el.spec().order),
                    cell: blk.cell_name().to_string(),
                    msg: format!("block {b} holds other cells than the element is defined on"),
                });
            }
        }
        let bs = elems[0].block_size();
        if elems.iter().any(|e| e.block_size() != bs) {
            return Err(mismatch("blocks use different block sizes".into()));
        }
        let ncells = mesh.num_cells();
        let cell_block = topo.cell_blocks()?.to_vec();
        let starts = mesh.block_starts();
        let el_of = |c: usize| -> &Arc<dyn Element> { &elems[cell_block[c] as usize] };

        // Connectivity for each entity dimension that carries dofs.
        let mut conns = Vec::new();
        let mut counts: Vec<Vec<u32>> = Vec::new();
        for d in 0..tdim {
            let used = elems
                .iter()
                .any(|e| e.spec().dofs_per_entity[d as usize] > 0);
            if !used {
                conns.push(None);
                counts.push(Vec::new());
                continue;
            }
            let conn = topo.connectivity(ctx, tdim, d)?;
            let n_ent = topo.count(ctx, d)?;
            let mut cnt = vec![u32::MAX; n_ent];
            for c in 0..ncells {
                let el = el_of(c);
                for (e, &g) in conn.row(c).iter().enumerate() {
                    let k = el.entity_dofs(d, e).len() as u32;
                    let slot = &mut cnt[g as usize];
                    if *slot == u32::MAX {
                        *slot = k;
                    } else if *slot != k {
                        return Err(mismatch(format!(
                            "entity {g} of dimension {d}: cell {c} gives it {k} dofs, another cell {}",
                            *slot
                        )));
                    }
                }
            }
            conns.push(Some(conn));
            counts.push(cnt);
        }
        // Base node number of every entity, dimension by dimension, then
        // cell interiors.
        let mut next = 0i64;
        let mut base: Vec<Vec<i64>> = Vec::new();
        for cnt in &counts {
            let mut b = Vec::with_capacity(cnt.len());
            for &k in cnt {
                b.push(next);
                next += i64::from(k.min(u32::MAX - 1));
            }
            base.push(b);
        }
        let mut cell_base = Vec::with_capacity(ncells);
        for c in 0..ncells {
            cell_base.push(next);
            next += el_of(c).entity_dofs(tdim, 0).len() as i64;
        }
        let num_nodes = next as usize;
        if num_nodes > i32::MAX as usize {
            return Err(SpaceError::Pxf(fem_pxf::PxfError::IndexOverflow {
                path: "cell_nodes".into(),
                count: num_nodes as u64,
            }));
        }
        let orient = if tdim >= 2 {
            Some(topo.orientations(ctx)?)
        } else {
            None
        };
        let mut offsets = Vec::with_capacity(ncells + 1);
        offsets.push(0i64);
        for c in 0..ncells {
            let last = *offsets.last().expect("not empty");
            offsets.push(last + el_of(c).ndofs() as i64);
        }
        let cell_nodes: Vec<i32> = ctx.par_reduce(
            ncells,
            |r| {
                let mut out = Vec::new();
                for c in r {
                    let el = el_of(c);
                    let mut local = vec![-1i32; el.ndofs()];
                    for d in 0..tdim {
                        let Some(conn) = &conns[d as usize] else {
                            continue;
                        };
                        for (e, &g) in conn.row(c).iter().enumerate() {
                            let code = match (d, &orient) {
                                (1, Some(o)) => o.edge_flip(c, e) as u8,
                                (2, Some(o)) if tdim == 3 => o.face_perm(c, e),
                                _ => 0,
                            };
                            let b0 = base[d as usize][g as usize];
                            for (j, &ld) in el.entity_perm(d, e, code).iter().enumerate() {
                                local[ld as usize] = (b0 + j as i64) as i32;
                            }
                        }
                    }
                    for (j, &ld) in el.entity_dofs(tdim, 0).iter().enumerate() {
                        local[ld as usize] = (cell_base[c] + j as i64) as i32;
                    }
                    out.extend(local);
                }
                out
            },
            |mut a, b| {
                a.extend(b);
                a
            },
        );
        let mut dm = NodeMap {
            offsets,
            cell_nodes,
            num_nodes,
            block_size: bs,
            node_coords: None,
        };
        // Coordinates of nodal dofs (needed for hanging constraints and
        // handed to modules).
        let geom = NodeGeometry::with(&mesh, elems)?;
        if elems.iter().all(|e| e.functionals().is_some()) {
            dm.node_coords = Some(node_coords(&dm, elems, &geom, &starts)?);
        }
        let mut cons = Constraints::new();
        let h1 = elems.iter().all(|e| e.spec().continuity == "H1");
        if h1 && tdim >= 2 {
            hanging(ctx, topo, &dm, &base, &counts, &mut cons)?;
            if tdim == 3 {
                hanging_faces(
                    ctx,
                    topo,
                    &dm,
                    elems,
                    &cell_block,
                    &base,
                    &counts,
                    &mut cons,
                )?;
            }
        }
        if self.renumber {
            let new_of_old = rcm(&dm);
            apply_renumber(&mut dm, &mut cons, &new_of_old);
        }
        let (alloc, shared) = topo.allocator();
        let dofmap = DofMap::from_vecs(
            alloc,
            shared,
            &dm.offsets,
            &dm.cell_nodes,
            dm.num_nodes,
            dm.block_size,
            dm.node_coords.as_deref(),
            Some(mesh.length_unit()),
        )?;
        Ok(SpaceParts {
            dofmap,
            extraction: None,
            weights: None,
            constraints: cons,
            geometry: None,
            unit: None,
        })
    }
}

fn node_coords(
    dm: &NodeMap,
    elems: &BlockElements,
    geom: &NodeGeometry,
    starts: &[usize],
) -> Result<Vec<[f64; 3]>> {
    let mut x = vec![[0.0; 3]; dm.num_nodes];
    let gdim = geom.gdim() as usize;
    for (b, el) in elems.iter().enumerate() {
        let pts = &el.functionals().expect("checked").points;
        let (s, e) = (starts[b], starts[b + 1]);
        let cells: Vec<i32> = (0..(e - s) as i32).collect();
        let mut t = GeomTable::default();
        for chunk in cells.chunks(4096) {
            geom.eval(b as u16, chunk, pts, &mut t)?;
            for (ci, &c) in chunk.iter().enumerate() {
                let nodes = dm.cell(s + c as usize);
                for (i, &nd) in nodes.iter().enumerate() {
                    let row = (ci * pts.len() + i) * gdim;
                    let mut p = [0.0; 3];
                    p[..gdim].copy_from_slice(&t.x[row..row + gdim]);
                    x[nd as usize] = p;
                }
            }
        }
    }
    Ok(x)
}

/// Hanging-node constraints (D-078): every node on a fine edge of a
/// hanging pair is written through the coarse edge's 1D Lagrange basis.
fn hanging(
    ctx: &TaskCtx,
    topo: &Topology,
    dm: &NodeMap,
    base: &[Vec<i64>],
    counts: &[Vec<u32>],
    cons: &mut Constraints,
) -> Result<()> {
    let hang = topo.hanging_edges(ctx)?;
    if hang.is_empty() {
        return Ok(());
    }
    let coords = dm.node_coords.as_ref().ok_or_else(|| {
        SpaceError::NoFunctionals("hanging-node constraints need nodal dof coordinates".into())
    })?;
    let e2v = topo.connectivity(ctx, 1, 0)?;
    let nodes_of = |d: usize, g: usize| -> Vec<i32> {
        if counts[d].is_empty() {
            return Vec::new();
        }
        let k = i64::from(counts[d][g]);
        (base[d][g]..base[d][g] + k).map(|n| n as i32).collect()
    };
    let bs = dm.block_size as i32;
    let mut rows: Vec<(i32, Vec<(i32, f64)>)> = Vec::new();
    for h in hang.iter() {
        let pv = e2v.row(h.parent as usize);
        let (a, b) = (pv[0] as usize, pv[1] as usize);
        let mut masters = nodes_of(0, a);
        masters.extend(nodes_of(0, b));
        masters.extend(nodes_of(1, h.parent as usize));
        let mut slaves = nodes_of(0, h.vertex as usize);
        for &c in &h.children {
            slaves.extend(nodes_of(1, c as usize));
        }
        let (Some(&ma), Some(&mb)) = (nodes_of(0, a).first(), nodes_of(0, b).first()) else {
            continue;
        };
        let xa = coords[ma as usize];
        let xb = coords[mb as usize];
        let ab = [xb[0] - xa[0], xb[1] - xa[1], xb[2] - xa[2]];
        let len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        let t_of = |n: i32| {
            let x = coords[n as usize];
            ((x[0] - xa[0]) * ab[0] + (x[1] - xa[1]) * ab[1] + (x[2] - xa[2]) * ab[2]) / len2
        };
        let tm: Vec<f64> = masters.iter().map(|&n| t_of(n)).collect();
        for &s in &slaves {
            let w = poly::lagrange_1d(&tm, t_of(s));
            let m: Vec<(i32, f64)> = masters
                .iter()
                .zip(w)
                .filter(|(_, w)| w.abs() > 1e-14)
                .map(|(&n, w)| (n, w))
                .collect();
            rows.push((s, m));
        }
    }
    rows.sort_by_key(|r| r.0);
    rows.dedup_by_key(|r| r.0);
    for (s, m) in rows {
        for k in 0..bs {
            let mk: Vec<(i32, f64)> = m.iter().map(|&(n, w)| (n * bs + k, w)).collect();
            cons.push(s * bs + k, &mk, None);
        }
    }
    Ok(())
}

/// Hanging-face constraints (D-078): every node on the four fine faces of
/// a 2:1 split (hanging vertices, fine edges, fine face interiors) is
/// written through the coarse face's trace space, Q_k on a quad and P_k on
/// a triangle, interpolating at the coarse face's own nodes. Nodes on the
/// halves of the coarse edges get the same values as from their hanging
/// edge (the trace of the face space on an edge is the edge's 1D space).
#[allow(clippy::too_many_arguments)]
fn hanging_faces(
    ctx: &TaskCtx,
    topo: &Topology,
    dm: &NodeMap,
    elems: &BlockElements,
    cell_block: &[u16],
    base: &[Vec<i64>],
    counts: &[Vec<u32>],
    cons: &mut Constraints,
) -> Result<()> {
    let hang = topo.hanging_faces(ctx)?;
    if hang.is_empty() {
        return Ok(());
    }
    let coords = dm.node_coords.as_ref().ok_or_else(|| {
        SpaceError::NoFunctionals("hanging-face constraints need nodal dof coordinates".into())
    })?;
    let f2v = topo.connectivity(ctx, 2, 0)?;
    let f2e = topo.connectivity(ctx, 2, 1)?;
    let f2c = topo.connectivity(ctx, 2, 3)?;
    let e2v = topo.connectivity(ctx, 1, 0)?;
    let nodes_of = |d: usize, g: usize| -> Vec<i32> {
        if counts.get(d).is_none_or(|c| c.is_empty()) {
            return Vec::new();
        }
        let k = i64::from(counts[d][g]);
        (base[d][g]..base[d][g] + k).map(|n| n as i32).collect()
    };
    // Every node of a face: vertices, edge interiors, face interior.
    let face_nodes = |f: usize| -> Vec<i32> {
        let mut out: Vec<i32> = f2v
            .row(f)
            .iter()
            .flat_map(|&v| nodes_of(0, v as usize))
            .collect();
        for &e in f2e.row(f) {
            out.extend(nodes_of(1, e as usize));
        }
        out.extend(nodes_of(2, f));
        out
    };
    let bs = dm.block_size as i32;
    let mut rows: Vec<(i32, Vec<(i32, f64)>)> = Vec::new();
    for h in hang.iter() {
        let p = h.parent as usize;
        let masters = face_nodes(p);
        let mut slaves: Vec<i32> = h
            .children
            .iter()
            .flat_map(|&c| face_nodes(c as usize))
            .collect();
        slaves.sort_unstable();
        slaves.dedup();
        slaves.retain(|s| !masters.contains(s));
        // The coarse cell's element gives the order of the trace space.
        let cell = f2c.row(p)[0] as usize;
        let order = elems[cell_block[cell] as usize].spec().order as usize;
        let corners = f2v.row(p);
        let quad = corners.len() == 4;
        let exps = poly::exponents(if quad { "quad" } else { "tri" }, order)
            .expect("built-in face spaces");
        if exps.len() != masters.len() {
            return Err(SpaceError::ShareMismatch {
                source_name: "default function space".into(),
                msg: format!(
                    "hanging face {p}: {} nodes on the coarse face, the order-{order} trace space has {}",
                    masters.len(),
                    exps.len()
                ),
            });
        }
        // Face frame: corner a, and its neighbours along the face's edges
        // (quads) or the other two corners (triangles).
        let a = corners[0];
        let (b, d) = if quad {
            let nb: Vec<i32> = f2e
                .row(p)
                .iter()
                .map(|&e| e2v.row(e as usize))
                .filter(|v| v.contains(&a))
                .map(|v| if v[0] == a { v[1] } else { v[0] })
                .collect();
            (nb[0], nb[1])
        } else {
            (corners[1], corners[2])
        };
        let x_of = |v: i32| coords[nodes_of(0, v as usize)[0] as usize];
        let (xa, xb, xd) = (x_of(a), x_of(b), x_of(d));
        let sub = |p: [f64; 3], q: [f64; 3]| [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
        let dot = |p: [f64; 3], q: [f64; 3]| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
        let (u, v) = (sub(xb, xa), sub(xd, xa));
        let (g11, g12, g22) = (dot(u, u), dot(u, v), dot(v, v));
        let det = g11 * g22 - g12 * g12;
        let local = |n: i32| -> [f64; 3] {
            let r = sub(coords[n as usize], xa);
            let (r1, r2) = (dot(r, u), dot(r, v));
            [
                (r1 * g22 - r2 * g12) / det,
                (g11 * r2 - g12 * r1) / det,
                0.0,
            ]
        };
        let m = masters.len();
        let mut vand = vec![0.0; m * m];
        for (i, &n) in masters.iter().enumerate() {
            let e = poly::eval_space(&exps, order, &local(n));
            vand[i * m..(i + 1) * m].copy_from_slice(&e.v);
        }
        let inv = poly::invert(&vand, m).ok_or_else(|| SpaceError::ShareMismatch {
            source_name: "default function space".into(),
            msg: format!("hanging face {p}: the coarse face's nodes are not unisolvent"),
        })?;
        for &s in &slaves {
            let e = poly::eval_space(&exps, order, &local(s));
            let w: Vec<(i32, f64)> = (0..m)
                .map(|i| {
                    (
                        masters[i],
                        (0..m).map(|k| e.v[k] * inv[k * m + i]).sum::<f64>(),
                    )
                })
                .filter(|(_, w)| w.abs() > 1e-14)
                .collect();
            rows.push((s, w));
        }
    }
    rows.sort_by_key(|r| r.0);
    rows.dedup_by_key(|r| r.0);
    // Nodes on the coarse edges' halves already have their hanging-edge row.
    let done: std::collections::HashSet<i32> = cons.rows.iter().copied().collect();
    for (s, m) in rows {
        if done.contains(&(s * bs)) {
            continue;
        }
        for k in 0..bs {
            let mk: Vec<(i32, f64)> = m.iter().map(|&(n, w)| (n * bs + k, w)).collect();
            cons.push(s * bs + k, &mk, None);
        }
    }
    Ok(())
}

/// Reverse Cuthill-McKee on the node graph (nodes sharing a cell are
/// neighbours). Deterministic: start at the lowest-degree unvisited node
/// (lowest number on ties), visit neighbours by (degree, number).
fn rcm(dm: &NodeMap) -> Vec<i32> {
    let n = dm.num_nodes;
    // Node -> cells.
    let mut cnt = vec![0i64; n + 1];
    for &nd in &dm.cell_nodes {
        cnt[nd as usize + 1] += 1;
    }
    for i in 0..n {
        cnt[i + 1] += cnt[i];
    }
    let mut fill = cnt.clone();
    let mut cells_of = vec![0i32; dm.cell_nodes.len()];
    for c in 0..dm.num_cells() {
        for &nd in dm.cell(c) {
            cells_of[fill[nd as usize] as usize] = c as i32;
            fill[nd as usize] += 1;
        }
    }
    let mut mark = vec![usize::MAX; n];
    let neighbours = |u: usize, mark: &mut Vec<usize>, out: &mut Vec<usize>| {
        out.clear();
        mark[u] = u;
        for &c in &cells_of[cnt[u] as usize..cnt[u + 1] as usize] {
            for &v in dm.cell(c as usize) {
                let v = v as usize;
                if mark[v] != u {
                    mark[v] = u;
                    out.push(v);
                }
            }
        }
    };
    let mut degree = vec![0usize; n];
    let mut buf = Vec::new();
    for (u, d) in degree.iter_mut().enumerate() {
        neighbours(u, &mut mark, &mut buf);
        *d = buf.len();
    }
    let mut by_degree: Vec<usize> = (0..n).collect();
    by_degree.sort_by_key(|&u| (degree[u], u));
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut mark2 = vec![usize::MAX; n];
    for &s in &by_degree {
        if visited[s] {
            continue;
        }
        visited[s] = true;
        let mut head = order.len();
        order.push(s);
        while head < order.len() {
            let u = order[head];
            head += 1;
            neighbours(u, &mut mark2, &mut buf);
            let mut fresh: Vec<usize> = buf.iter().copied().filter(|&v| !visited[v]).collect();
            fresh.sort_by_key(|&v| (degree[v], v));
            for v in fresh {
                visited[v] = true;
                order.push(v);
            }
        }
    }
    let mut new_of_old = vec![0i32; n];
    for (k, &u) in order.iter().rev().enumerate() {
        new_of_old[u] = k as i32;
    }
    new_of_old
}

fn apply_renumber(dm: &mut NodeMap, cons: &mut Constraints, new_of_old: &[i32]) {
    for nd in dm.cell_nodes.iter_mut() {
        *nd = new_of_old[*nd as usize];
    }
    if let Some(x) = &dm.node_coords {
        let mut y = vec![[0.0; 3]; x.len()];
        for (old, p) in x.iter().enumerate() {
            y[new_of_old[old] as usize] = *p;
        }
        dm.node_coords = Some(y);
    }
    let bs = dm.block_size as i32;
    let map = |d: i32| new_of_old[(d / bs) as usize] * bs + d % bs;
    if !cons.is_empty() {
        let mut rows: Vec<(i32, Vec<(i32, f64)>)> = (0..cons.len())
            .map(|k| {
                let (d, c, v) = cons.row(k);
                (
                    map(d),
                    c.iter().map(|&c| map(c)).zip(v.iter().copied()).collect(),
                )
            })
            .collect();
        rows.sort_by_key(|r| r.0);
        let mut out = Constraints::new();
        for (d, m) in rows {
            out.push(d, &m, None);
        }
        *cons = out;
    }
}
