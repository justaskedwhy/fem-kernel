//! The mesh as the kernel holds it, built from a `Mesh` PXF object.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use fem_pxf::{PxfArray, PxfObject, PxfType, types};
use fem_units::{Dim, Unit};
use serde::Deserialize;
use smallvec::SmallVec;

use crate::refcell::{CellTypeId, RefCell, RefCellRegistry};
use crate::{InvertedCell, MeshError, Result};

/// One block of cells of the same type.
#[derive(Clone, Debug)]
pub enum CellBlock {
    /// Cells with a fixed number of nodes.
    Fixed {
        /// Cell type.
        cell: CellTypeId,
        /// The reference cell.
        refcell: Arc<RefCell>,
        /// Polynomial order of the geometry.
        order: u8,
        /// `(C, k)` i32 node indices, pxf-1 order.
        conn: PxfArray,
        /// `(C,)` i32 tags, if given.
        tags: Option<PxfArray>,
    },
    /// Polytopal cells (D-021) without a reference cell: polyhedra, and
    /// polygons of several lengths in one block (see [`crate::polygon`]).
    /// CSR offsets into a flat vertex list. A
    /// polygon lists its vertices walking around it; a polyhedron lists
    /// its vertices in any order and adds a face list in CSR.
    Poly {
        /// Topological dimension: 2 for polygons, 3 for polyhedra.
        dim: u8,
        /// `(C+1,)` i64.
        offsets: PxfArray,
        /// i32 point indices.
        conn: PxfArray,
        /// `(C,)` i32 tags, if given.
        tags: Option<PxfArray>,
        /// Polyhedra only: the faces of every cell.
        faces: Option<Arc<PolyFaces>>,
    },
}

/// The faces of a block of polyhedra (D-021): `cell_faces` (C+1,) i64 picks
/// each cell's rows of `face_offsets` (G+1,) i64, which is CSR into `faces`
/// (i32 point indices). Each face is a ring, counter-clockwise seen from
/// outside the cell.
#[derive(Clone, Debug)]
pub struct PolyFaces {
    /// `(C+1,)` i64.
    pub cell_faces: PxfArray,
    /// `(G+1,)` i64.
    pub face_offsets: PxfArray,
    /// i32 point indices.
    pub faces: PxfArray,
    /// Per cell: its faces and its edges as local vertex lists (positions
    /// in the cell's vertex list). Four-vertex faces are stored in tensor
    /// order like a hex face; other faces as rings. Edges follow the faces,
    /// each once, in the order first met.
    pub(crate) local: Vec<(Vec<LocalList>, Vec<LocalList>)>,
}

/// A local vertex list: positions in a cell's vertex list.
pub type LocalList = SmallVec<[u8; 8]>;

impl PolyFaces {
    /// Local faces (`d = 2`) or edges (`d = 1`) of cell `cell` of the block.
    pub fn local(&self, cell: usize, d: u8) -> &[LocalList] {
        match d {
            1 => &self.local[cell].1,
            2 => &self.local[cell].0,
            _ => &[],
        }
    }

    /// The largest number of faces of one cell.
    pub fn max_faces(&self) -> usize {
        self.local.iter().map(|l| l.0.len()).max().unwrap_or(0)
    }
}

impl CellBlock {
    /// Number of cells in the block.
    pub fn len(&self) -> usize {
        match self {
            CellBlock::Fixed { conn, .. } => conn.shape()[0],
            CellBlock::Poly { offsets, .. } => offsets.len() - 1,
        }
    }

    /// True for an empty block.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The cell tags, if given.
    pub fn tags(&self) -> Option<&PxfArray> {
        match self {
            CellBlock::Fixed { tags, .. } | CellBlock::Poly { tags, .. } => tags.as_ref(),
        }
    }

    /// The reference cell of a fixed block.
    pub fn refcell(&self) -> Option<&Arc<RefCell>> {
        match self {
            CellBlock::Fixed { refcell, .. } => Some(refcell),
            CellBlock::Poly { .. } => None,
        }
    }

    /// The faces of a polyhedron block.
    pub fn poly_faces(&self) -> Option<&Arc<PolyFaces>> {
        match self {
            CellBlock::Poly { faces, .. } => faces.as_ref(),
            CellBlock::Fixed { .. } => None,
        }
    }

    /// The cell type name: the reference cell's, or `polygon` / `polyhedron`.
    pub fn cell_name(&self) -> &str {
        match self {
            CellBlock::Fixed { refcell, .. } => &refcell.name,
            CellBlock::Poly { dim: 3, .. } => "polyhedron",
            CellBlock::Poly { .. } => "polygon",
        }
    }
}

/// A block of tagged boundary or interface facets (D-020).
#[derive(Clone, Debug)]
pub struct FacetBlock {
    /// Facet cell type (line, tri, quad, ...).
    pub cell: CellTypeId,
    /// The reference cell.
    pub refcell: Arc<RefCell>,
    /// Polynomial order.
    pub order: u8,
    /// `(F, kf)` i32 node indices.
    pub conn: PxfArray,
    /// `(F,)` i32 tags, if given.
    pub tags: Option<PxfArray>,
}

#[derive(Deserialize)]
struct BlockMeta {
    cell_type: String,
    #[serde(default = "one")]
    order: u8,
}

fn one() -> u8 {
    1
}

#[derive(Deserialize)]
struct MeshMeta {
    dim: u8,
    gdim: u8,
    cell_blocks: Vec<BlockMeta>,
    #[serde(default)]
    facet_blocks: Vec<BlockMeta>,
    #[serde(default)]
    tag_names: BTreeMap<String, String>,
    #[serde(default)]
    facet_tag_names: BTreeMap<String, String>,
    node_ordering: String,
    #[serde(default)]
    hanging_faces: bool,
}

/// The mesh as the kernel holds it. Immutable, shared by `Arc` (D-045).
#[derive(Debug)]
pub struct Mesh {
    /// Topological dimension.
    pub dim: u8,
    /// Real coordinates per point; points are stored padded to 3 (D-077).
    pub gdim: u8,
    points: PxfArray,
    blocks: Vec<CellBlock>,
    facets: Vec<FacetBlock>,
    /// Names of the tags of cells, and of those of facets.
    tag_names: [BTreeMap<i32, String>; 2],
    used: OnceLock<[BTreeSet<i32>; 2]>,
    partition: Option<PxfArray>,
    length_unit: Unit,
    hanging_faces: bool,
    source: PxfObject,
}

impl Mesh {
    /// Reads and checks a `Mesh` object (the stage-2 contract, D-077): pxf-1
    /// ordering, a length unit on points, finite coordinates padded with
    /// zeros, known cell types with the right node counts, no repeated
    /// vertex in a cell, every tagged facet on a cell, no inverted cell.
    pub fn from_pxf(obj: PxfObject, reg: &RefCellRegistry) -> Result<Mesh> {
        obj.check::<types::Mesh>()?;
        let meta: MeshMeta = serde_json::from_value(obj.meta().clone())
            .map_err(|e| MeshError::Check(format!("mesh meta: {e}")))?;
        if meta.node_ordering != "pxf-1" {
            return Err(MeshError::OrderingUnknown {
                cell: "mesh".into(),
                from: meta.node_ordering,
                to: "pxf-1 (convert at the boundary with fem_mesh::ordering::convert)".into(),
            });
        }
        if meta.gdim < meta.dim.max(1) {
            return Err(MeshError::Check(format!(
                "gdim {} is smaller than the mesh dimension {}",
                meta.gdim, meta.dim
            )));
        }
        let points = obj.array("points")?.clone();
        let length_unit = points.unit().ok_or(MeshError::Units {
            found: "no unit".into(),
        })?;
        let mut length = Dim::NONE;
        length.0[0] = 1;
        // A nondimensional problem has coordinates without unit (D-027).
        if length_unit.dim != length && length_unit != fem_units::Unit::ONE {
            return Err(MeshError::Units {
                found: format!("`{}`", length_unit.canonical()),
            });
        }
        {
            let r = points.read()?;
            let xs = r.as_slice::<f64>()?;
            for (i, p) in xs.chunks_exact(3).enumerate() {
                if p.iter().any(|x| !x.is_finite()) {
                    return Err(MeshError::Check(format!(
                        "point {i} has a non-finite coordinate"
                    )));
                }
                if p[meta.gdim as usize..].iter().any(|&x| x != 0.0) {
                    return Err(MeshError::Check(format!(
                        "point {i} has a non-zero coordinate beyond gdim = {} (pad with zeros)",
                        meta.gdim
                    )));
                }
            }
        }

        let mut blocks = Vec::with_capacity(meta.cell_blocks.len());
        for (b, bm) in meta.cell_blocks.iter().enumerate() {
            let get = |name: &str| obj.get(&format!("blocks/{b}/{name}")).cloned();
            let tags = get("cell_tags");
            if matches!(bm.cell_type.as_str(), "polygon" | "polyhedron") {
                let (Some(offsets), Some(conn)) = (get("offsets"), get("vertices")) else {
                    return Err(MeshError::Array(format!(
                        "block {b} ({}) needs blocks/{b}/offsets and blocks/{b}/vertices",
                        bm.cell_type
                    )));
                };
                let dim = if bm.cell_type == "polygon" { 2 } else { 3 };
                if dim != meta.dim {
                    return Err(MeshError::Check(format!(
                        "block {b}: {} cells are {dim}D in a {}D mesh (mixed-dimensional meshes come in v2)",
                        bm.cell_type, meta.dim
                    )));
                }
                let faces = if dim == 3 {
                    let (Some(cf), Some(fo), Some(fv)) =
                        (get("cell_faces"), get("face_offsets"), get("faces"))
                    else {
                        return Err(MeshError::Array(format!(
                            "block {b} (polyhedron) needs blocks/{b}/cell_faces, blocks/{b}/face_offsets and blocks/{b}/faces"
                        )));
                    };
                    Some(Arc::new(crate::poly::build_faces(
                        b, &offsets, &conn, cf, fo, fv,
                    )?))
                } else {
                    if ["cell_faces", "face_offsets", "faces"]
                        .iter()
                        .any(|n| get(n).is_some())
                    {
                        return Err(MeshError::Array(format!(
                            "block {b}: polygons take no face list (only polyhedra do)"
                        )));
                    }
                    None
                };
                let same = match faces {
                    None => crate::polygon::common(&offsets.to_vec::<i64>()?),
                    Some(_) => None,
                };
                if let Some(n) = same.filter(|n| conn.len() == n * (offsets.len() - 1)) {
                    let (cell, order, _) = reg.resolve(&format!("polygon{n}"))?;
                    blocks.push(CellBlock::Fixed {
                        cell,
                        refcell: reg.get(cell).clone(),
                        order,
                        conn: conn.reshaped(&[offsets.len() - 1, n])?,
                        tags,
                    });
                    continue;
                }
                blocks.push(CellBlock::Poly {
                    dim,
                    offsets,
                    conn,
                    tags,
                    faces,
                });
                continue;
            }
            let (cell, order, nodes) = reg.resolve(&bm.cell_type)?;
            let refcell = reg.get(cell).clone();
            let conn = get("connectivity").ok_or_else(|| {
                MeshError::Array(format!(
                    "block {b} ({}) has no blocks/{b}/connectivity",
                    bm.cell_type
                ))
            })?;
            if order != bm.order {
                return Err(MeshError::Array(format!(
                    "block {b}: `{}` is order {order}, but the meta says order {}",
                    bm.cell_type, bm.order
                )));
            }
            if conn.shape()[1] != nodes {
                return Err(MeshError::Array(format!(
                    "block {b}: `{}` has {nodes} nodes per cell, connectivity has {}",
                    bm.cell_type,
                    conn.shape()[1]
                )));
            }
            if refcell.dim != meta.dim {
                return Err(MeshError::Check(format!(
                    "block {b}: `{}` cells are {}D in a {}D mesh (mixed-dimensional meshes come in v2)",
                    bm.cell_type, refcell.dim, meta.dim
                )));
            }
            blocks.push(CellBlock::Fixed {
                cell,
                refcell,
                order,
                conn,
                tags,
            });
        }
        if obj.arrays().keys().any(|p| {
            p.as_str()
                .strip_prefix("blocks/")
                .and_then(|r| r.split('/').next())
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| n >= blocks.len())
        }) {
            return Err(MeshError::Array(format!(
                "arrays exist for more cell blocks than the meta's {}",
                blocks.len()
            )));
        }

        let mut facets = Vec::with_capacity(meta.facet_blocks.len());
        for (f, fm) in meta.facet_blocks.iter().enumerate() {
            let (cell, order, nodes) = reg.resolve(&fm.cell_type)?;
            let refcell = reg.get(cell).clone();
            let conn = obj
                .get(&format!("facets/{f}/connectivity"))
                .cloned()
                .ok_or_else(|| {
                    MeshError::Array(format!("facet block {f} has no facets/{f}/connectivity"))
                })?;
            if conn.shape()[1] != nodes || refcell.dim + 1 != meta.dim {
                return Err(MeshError::Array(format!(
                    "facet block {f}: `{}` does not fit a {}D mesh with {} nodes per facet",
                    fm.cell_type,
                    meta.dim,
                    conn.shape()[1]
                )));
            }
            facets.push(FacetBlock {
                cell,
                refcell,
                order,
                conn,
                tags: obj.get(&format!("facets/{f}/tags")).cloned(),
            });
        }

        let named = |names: BTreeMap<String, String>| -> Result<BTreeMap<i32, String>> {
            let one = |(k, v): (String, String)| match k.parse() {
                Ok(id) => Ok((id, v)),
                Err(_) => Err(MeshError::Check(format!("tag id `{k}` is not an integer"))),
            };
            names.into_iter().map(one).collect()
        };
        let cells = named(meta.tag_names)?;
        let mut facet_names = cells.clone();
        facet_names.extend(named(meta.facet_tag_names)?);
        let tag_names = [cells, facet_names];
        let mesh = Mesh {
            dim: meta.dim,
            gdim: meta.gdim,
            partition: obj.get("partition").cloned(),
            points,
            blocks,
            facets,
            tag_names,
            used: OnceLock::new(),
            length_unit,
            hanging_faces: meta.hanging_faces,
            source: obj,
        };
        if let Some(p) = &mesh.partition {
            if p.len() != mesh.num_cells() {
                return Err(MeshError::Array(format!(
                    "partition has {} entries for {} cells",
                    p.len(),
                    mesh.num_cells()
                )));
            }
        }
        mesh.check_cells()?;
        Ok(mesh)
    }

    /// Number of points (all nodes, including high-order ones).
    pub fn num_points(&self) -> usize {
        self.points.shape()[0]
    }

    /// Number of cells in all blocks.
    pub fn num_cells(&self) -> usize {
        self.blocks.iter().map(CellBlock::len).sum()
    }

    /// The `(N, 3)` f64 points.
    pub fn points(&self) -> &PxfArray {
        &self.points
    }

    /// The unit of the coordinates.
    pub fn length_unit(&self) -> Unit {
        self.length_unit
    }

    /// The cell blocks.
    pub fn blocks(&self) -> &[CellBlock] {
        &self.blocks
    }

    /// Global number of the first cell of each block, plus the total.
    pub fn block_starts(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.blocks.len() + 1);
        let mut at = 0;
        for b in &self.blocks {
            out.push(at);
            at += b.len();
        }
        out.push(at);
        out
    }

    /// The facet blocks (D-020).
    pub fn facets(&self) -> &[FacetBlock] {
        &self.facets
    }

    /// Number to name of the tags of cells or of facets. A name that nothing
    /// tells to be of the other kind is in both.
    pub fn tag_names(&self, cells: bool) -> &BTreeMap<i32, String> {
        &self.tag_names[usize::from(!cells)]
    }

    /// The tags that a cell has, and those that a tagged facet has.
    pub fn used_tags(&self) -> &[BTreeSet<i32>; 2] {
        self.used.get_or_init(|| {
            let all = |a: Option<&PxfArray>| a.and_then(|a| a.to_vec::<i32>().ok());
            let mut out = [BTreeSet::new(), BTreeSet::new()];
            for b in &self.blocks {
                out[0].extend(all(b.tags()).into_iter().flatten());
            }
            for f in &self.facets {
                out[1].extend(all(f.tags.as_ref()).into_iter().flatten());
            }
            out
        })
    }

    /// The ids of a tag of cells or of facets, by its name or its number:
    /// all that have this name. The same name may stand for cells and for
    /// facets.
    pub fn tags_of(&self, name: &str, cells: bool) -> Vec<i32> {
        let used = &self.used_tags()[usize::from(!cells)];
        let ids = self.tag_names(cells).iter();
        let ids = ids.filter(|(_, n)| *n == name);
        let ids: Vec<i32> = ids.map(|(i, _)| *i).collect();
        let right: Vec<i32> = ids.iter().filter(|i| used.contains(i)).copied().collect();
        match (right.is_empty(), ids.first()) {
            (false, _) => right,
            (true, Some(i)) => vec![*i],
            (true, None) => name.parse().into_iter().collect(),
        }
    }

    /// The partition array, kept for v2.
    pub fn partition(&self) -> Option<&PxfArray> {
        self.partition.as_ref()
    }

    /// True when the producer says the mesh is non-conforming (D-078).
    pub fn has_hanging_faces(&self) -> bool {
        self.hanging_faces
    }

    /// The object the mesh came from. Its content hash is the mesh id.
    pub fn source(&self) -> &PxfObject {
        &self.source
    }

    /// Calls `f(block, cell_in_block, vertex_points)` for every cell, in
    /// order. Vertex points are the point indices of the cell's vertices
    /// (high-order nodes left out).
    pub fn for_each_cell(&self, mut f: impl FnMut(usize, usize, &[i32])) -> Result<()> {
        let mut verts = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            match block {
                CellBlock::Fixed {
                    refcell,
                    order,
                    conn,
                    ..
                } => {
                    let layout = refcell.layout(*order).expect("resolved order has a layout");
                    let r = conn.read()?;
                    let c = r.as_slice::<i32>()?;
                    let k = conn.shape()[1];
                    for (i, row) in c.chunks_exact(k.max(1)).enumerate() {
                        verts.clear();
                        verts.extend(layout.vertex_nodes.iter().map(|&n| row[n as usize]));
                        f(b, i, &verts);
                    }
                }
                CellBlock::Poly { offsets, conn, .. } => {
                    let ro = offsets.read()?;
                    let rc = conn.read()?;
                    let (o, c) = (ro.as_slice::<i64>()?, rc.as_slice::<i32>()?);
                    for i in 0..o.len() - 1 {
                        f(b, i, &c[o[i] as usize..o[i + 1] as usize]);
                    }
                }
            }
        }
        Ok(())
    }

    fn check_cells(&self) -> Result<()> {
        let r = self.points.read()?;
        let x = r.as_slice::<f64>()?;
        let pt = |i: i32| -> [f64; 3] {
            let i = i as usize * 3;
            [x[i], x[i + 1], x[i + 2]]
        };
        // Repeated points inside a cell.
        for (b, block) in self.blocks.iter().enumerate() {
            let rows: Vec<Vec<i32>> = match block {
                CellBlock::Fixed { conn, .. } => {
                    let r = conn.read()?;
                    let k = conn.shape()[1].max(1);
                    r.as_slice::<i32>()?
                        .chunks_exact(k)
                        .map(<[i32]>::to_vec)
                        .collect()
                }
                CellBlock::Poly { .. } => {
                    let mut out = Vec::new();
                    self.for_each_block_poly(b, |row| out.push(row.to_vec()))?;
                    out
                }
            };
            for (c, row) in rows.iter().enumerate() {
                let mut s = row.clone();
                s.sort_unstable();
                if let Some(w) = s.windows(2).find(|w| w[0] == w[1]) {
                    return Err(MeshError::RepeatedVertex {
                        block: b,
                        cell: c,
                        point: w[0],
                    });
                }
            }
        }
        self.check_repeated()?;
        // Inverted cells: only where the cell fills its space (dim == gdim).
        let (mut err, mut cells, mut count) = (None, Vec::new(), 0);
        self.for_each_cell(|b, c, v| {
            if err.is_some() || self.dim != self.gdim || self.dim < 2 {
                return;
            }
            let block = &self.blocks[b];
            let p: Vec<[f64; 3]> = v.iter().map(|&i| pt(i)).collect();
            let worst = match block.poly_faces() {
                Some(pf) => {
                    let faces = pf.local(c, 2);
                    if let Some(k) = faces.iter().position(|f| {
                        let r = crate::poly::ring(f);
                        let q: Vec<[f64; 3]> = r.iter().map(|&l| p[l as usize]).collect();
                        !crate::poly::face_is_simple(&q)
                    }) {
                        err = Some(MeshError::Check(format!(
                            "block {b} (polyhedron), cell {c}: face {k} is degenerate or crosses itself"
                        )));
                        return;
                    }
                    Some((0, crate::poly::volume(&p, faces)))
                }
                None => match block.refcell().and_then(|c| c.like.as_ref()) {
                    None => crate::geometry::worst_corner(block.cell_name(), &p),
                    Some(l) => {
                        let q: Vec<_> = l.vertices.iter().map(|&v| p[v as usize]).collect();
                        crate::geometry::worst_corner(&l.cell, &q)
                            .map(|(v, det)| (l.vertices[v] as usize, det))
                    }
                },
            };
            if let Some((vertex, det)) = worst {
                if det <= 0.0 || det.is_nan() {
                    count += 1;
                    if cells.len() < InvertedCell::MAX_LISTED {
                        let n = p.len() as f64;
                        cells.push(InvertedCell {
                            block: b,
                            cell: c,
                            cell_type: block.cell_name().to_string(),
                            vertices: v.to_vec(),
                            volume: match (block.poly_faces(), block.refcell()) {
                                (Some(_), _) => det,
                                (None, Some(r)) => crate::geometry::signed_volume(r, &p),
                                // Twice the area of a polygon.
                                (None, None) => det / 2.0,
                            },
                            vertex,
                            det,
                            at: [0, 1, 2].map(|k| p.iter().map(|q| q[k]).sum::<f64>() / n),
                        });
                    }
                }
            }
        })?;
        match err {
            Some(e) => Err(e),
            None if count > 0 => Err(MeshError::InvertedCells { cells, count }),
            None => Ok(()),
        }
    }

    /// No two cells have the same vertices.
    fn check_repeated(&self) -> Result<()> {
        use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
        let hash = BuildHasherDefault::<DefaultHasher>::default();
        let mut all: Vec<(u64, u32)> = Vec::with_capacity(self.num_cells());
        let mut key = Vec::new();
        self.for_each_cell(|_, _, v| {
            key.clear();
            key.extend_from_slice(v);
            key.sort_unstable();
            all.push((hash.hash_one(&key), all.len() as u32));
        })?;
        all.sort_unstable();
        // Those with one hash, by their vertices.
        let same = |w: &[(u64, u32)]| w[0].0 == w[1].0;
        let maybe: BTreeSet<u32> = (all.windows(2).filter(|w| same(w)))
            .flat_map(|w| [w[0].1, w[1].1])
            .collect();
        if maybe.is_empty() {
            return Ok(());
        }
        let mut seen: BTreeMap<Vec<i32>, usize> = BTreeMap::new();
        let (mut found, mut others, mut at) = (None, 0, 0);
        self.for_each_cell(|_, _, v| {
            if maybe.contains(&(at as u32)) {
                let mut key = v.to_vec();
                key.sort_unstable();
                match (seen.get(&key), &found) {
                    (Some(first), None) => found = Some((*first, at, v.to_vec())),
                    (Some(_), Some(_)) => others += 1,
                    (None, _) => _ = seen.insert(key, at),
                }
            }
            at += 1;
        })?;
        match found {
            None => Ok(()),
            Some((first, second, points)) => Err(MeshError::RepeatedCell {
                first,
                second,
                points,
                others,
            }),
        }
    }

    /// How many facets, or cells, each tag has, and their length, area or
    /// volume, measured between the vertices; points have the size 0.
    pub fn tag_sizes(&self, cells: bool) -> Result<BTreeMap<i32, (usize, f64)>> {
        let mut out: BTreeMap<i32, (usize, f64)> = BTreeMap::new();
        let r = self.points.read()?;
        let x = r.as_slice::<f64>()?;
        let pt = |i: i32| [0, 1, 2].map(|k| x[i as usize * 3 + k]);
        let mut add = |t: i32, size: f64| {
            let e = out.entry(t).or_default();
            *e = (e.0 + 1, e.1 + size);
        };
        if !cells {
            for f in &self.facets {
                let Some(tags) = &f.tags else { continue };
                let layout = f.refcell.layout(f.order).expect("resolved");
                let (rt, rc) = (tags.read()?, f.conn.read()?);
                let rows = rc.as_slice::<i32>()?.chunks_exact(f.conn.shape()[1].max(1));
                for (t, row) in rt.as_slice::<i32>()?.iter().zip(rows) {
                    let v = layout.vertex_nodes.iter().map(|&n| pt(row[n as usize]));
                    add(*t, crate::geometry::flat_size(&v.collect::<Vec<_>>(), true));
                }
            }
            return Ok(out);
        }
        let tags = self.blocks.iter().map(|b| match b.tags() {
            Some(t) => t.to_vec::<i32>().map_err(MeshError::from),
            None => Ok(Vec::new()),
        });
        let tags = tags.collect::<Result<Vec<_>>>()?;
        self.for_each_cell(|b, c, v| {
            let Some(t) = tags[b].get(c) else { return };
            let p: Vec<[f64; 3]> = v.iter().map(|&i| pt(i)).collect();
            let block = &self.blocks[b];
            let size = match (block.poly_faces(), block.refcell()) {
                (Some(f), _) => crate::poly::volume(&p, f.local(c, 2)),
                (None, Some(r)) if r.dim == 3 => crate::geometry::signed_volume(r, &p),
                (None, r) => crate::geometry::flat_size(&p, r.is_some()),
            };
            add(*t, size.abs());
        })?;
        Ok(out)
    }

    fn for_each_block_poly(&self, b: usize, mut f: impl FnMut(&[i32])) -> Result<()> {
        if let CellBlock::Poly { offsets, conn, .. } = &self.blocks[b] {
            let ro = offsets.read()?;
            let rc = conn.read()?;
            let (o, c) = (ro.as_slice::<i64>()?, rc.as_slice::<i32>()?);
            for i in 0..o.len() - 1 {
                f(&c[o[i] as usize..o[i + 1] as usize]);
            }
        }
        Ok(())
    }
}

/// A shortcut for tests and tools: the PXF type of a mesh object.
pub fn is_mesh(obj: &PxfObject) -> bool {
    obj.header().schema.starts_with(types::Mesh::TYPE)
}
