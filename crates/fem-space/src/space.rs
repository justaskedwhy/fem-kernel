//! The function space (D-043, D-060): what a builder returns, the checks
//! every builder's output passes, and the finished, immutable space.

use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::{Arc, OnceLock};

use fem_ids::ObjectId;
use fem_mesh::{Mesh, Topology, TopologyNeeds};
use fem_runtime::TaskCtx;
use fem_units::Unit;

use crate::constraints::Constraints;
use crate::dofmap::DofMap;
use crate::element::{BasisTable, Element};
use crate::extraction::Extraction;
use crate::geometry::{GeomTable, GeometryMap, NodeGeometry};
use crate::{Result, SpaceError};

/// One element per cell block.
pub type BlockElements = Vec<Arc<dyn Element>>;

/// What a [`SpaceBuilder`] returns. fem-space checks it whoever made it.
#[derive(Debug)]
pub struct SpaceParts {
    /// Which dofs each cell touches.
    pub dofmap: DofMap,
    /// IGA / splines: C_cell (D-043, D-083).
    pub extraction: Option<Extraction>,
    /// NURBS weights, one per node.
    pub weights: Option<Vec<f64>>,
    /// Constraints the space implies (hanging nodes, periodicity, C1 ...).
    pub constraints: Constraints,
    /// `None`: the default map from the mesh nodes.
    pub geometry: Option<Arc<dyn GeometryMap>>,
    /// The unit the builder says its field carries, if it says one.
    pub unit: Option<Unit>,
}

/// Builds the global parts of a space. The default one is
/// [`crate::DefaultSpace`]; function_space modules implement it in fem-host.
pub trait SpaceBuilder: Send + Sync {
    /// Name used in error messages (module id, or the kernel default).
    fn name(&self) -> &str;

    /// The topology `build` will ask for, so that it is built before and
    /// within the budget (D-077).
    fn needs(&self, _mesh: &Mesh, _elems: &BlockElements) -> TopologyNeeds {
        TopologyNeeds::default()
    }

    /// Numbers the dofs and returns the parts.
    fn build(&self, ctx: &TaskCtx, topo: &Topology, elems: &BlockElements) -> Result<SpaceParts>;

    /// The builder's own interpolation; `None` = use the kernel fallback
    /// (element functionals).
    fn interpolate(
        &self,
        _space: &FunctionSpace,
        _f: &(dyn Fn(&[f64; 3], &mut [f64]) + Sync),
    ) -> Option<Result<Vec<f64>>> {
        None
    }

    /// The builder's own transfer; `None` = use the evaluate-based fallback.
    fn transfer(
        &self,
        _from: &FunctionSpace,
        _to: &FunctionSpace,
        _values: &[f64],
    ) -> Option<Result<Vec<f64>>> {
        None
    }
}

/// A finished function space (D-045: never changes; refining makes a new
/// one).
pub struct FunctionSpace {
    mesh: Arc<Mesh>,
    topo: Arc<Topology>,
    elements: BlockElements,
    parts: SpaceParts,
    geometry: Arc<dyn GeometryMap>,
    unit: Unit,
    builder: String,
    interp: Option<Arc<dyn SpaceBuilder>>,
    id: OnceLock<ObjectId>,
}

impl Debug for FunctionSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FunctionSpace")
            .field("builder", &self.builder)
            .field("num_dofs", &self.num_dofs())
            .field("unit", &self.unit)
            .finish()
    }
}

impl FunctionSpace {
    /// Builds and checks a space.
    pub fn build(
        ctx: &TaskCtx,
        topo: Arc<Topology>,
        elements: BlockElements,
        builder: Arc<dyn SpaceBuilder>,
        unit: Unit,
    ) -> Result<FunctionSpace> {
        let parts = builder.build(ctx, &topo, &elements)?;
        let name = builder.name().to_string();
        check(ctx, &topo, &elements, &parts, &unit, &name)?;
        let mesh = topo.mesh().clone();
        let geometry: Arc<dyn GeometryMap> = match &parts.geometry {
            Some(g) => g.clone(),
            None => Arc::new(NodeGeometry::new(&mesh)?),
        };
        Ok(FunctionSpace {
            mesh,
            topo,
            elements,
            parts,
            geometry,
            unit,
            builder: name,
            interp: Some(builder),
            id: OnceLock::new(),
        })
    }

    /// The mesh.
    pub fn mesh(&self) -> &Arc<Mesh> {
        &self.mesh
    }

    /// The topology.
    pub fn topology(&self) -> &Arc<Topology> {
        &self.topo
    }

    /// The element of each block.
    pub fn elements(&self) -> &BlockElements {
        &self.elements
    }

    /// The dof map.
    pub fn dofmap(&self) -> &DofMap {
        &self.parts.dofmap
    }

    /// Nodes of a cell (global cell number).
    pub fn cell_dofs(&self, cell: usize) -> &[i32] {
        self.parts.dofmap.cell(cell)
    }

    /// Total dofs.
    pub fn num_dofs(&self) -> usize {
        self.parts.dofmap.num_dofs()
    }

    /// Constraints the space implies.
    pub fn constraints(&self) -> &Constraints {
        &self.parts.constraints
    }

    /// Extraction, for spline spaces.
    pub fn extraction(&self) -> Option<&Extraction> {
        self.parts.extraction.as_ref()
    }

    /// NURBS weights.
    pub fn weights(&self) -> Option<&[f64]> {
        self.parts.weights.as_deref()
    }

    /// The geometry map.
    pub fn geometry(&self) -> &Arc<dyn GeometryMap> {
        &self.geometry
    }

    /// The unit of the field this space carries.
    pub fn unit(&self) -> Unit {
        self.unit
    }

    /// Who built it.
    pub fn builder(&self) -> &str {
        &self.builder
    }

    /// The store id of this space (LLD 9, D-121), once assigned.
    pub fn id(&self) -> Option<ObjectId> {
        self.id.get().copied()
    }

    /// Records the store id. The planner puts `dofmap().to_pxf(..)` in
    /// the store and passes the id it got back; the id is set once and a
    /// second call with another id is refused (returns the id already set).
    pub fn assign_id(&self, id: ObjectId) -> std::result::Result<(), ObjectId> {
        let have = *self.id.get_or_init(|| id);
        if have == id { Ok(()) } else { Err(have) }
    }

    /// Interpolates `f(x, out)` (out has `block_size` values): the
    /// builder's own interpolation, else point functionals. Fails with
    /// `space.no_functionals` when neither exists; fem-exec then projects
    /// (L2 projection needs assembly, C-4).
    pub fn interpolate(
        &self,
        _ctx: &TaskCtx,
        f: &(dyn Fn(&[f64; 3], &mut [f64]) + Sync),
    ) -> Result<Vec<f64>> {
        if let Some(r) = self.interp.as_ref().and_then(|b| b.interpolate(self, f)) {
            return r;
        }
        if self.parts.extraction.is_some() {
            return Err(SpaceError::NoFunctionals(format!(
                "{}: spline coefficients are not point values; use L2 projection",
                self.builder
            )));
        }
        let dm = &self.parts.dofmap;
        let bs = dm.block_size();
        let gdim = self.geometry.gdim() as usize;
        let mut v = vec![0.0; dm.num_dofs()];
        let starts = self.mesh.block_starts();
        let mut out = vec![0.0; bs];
        for (b, el) in self.elements.iter().enumerate() {
            let pts = &el
                .functionals()
                .ok_or_else(|| {
                    SpaceError::NoFunctionals(format!(
                        "element {} order {} has no functionals; use L2 projection",
                        el.spec().family,
                        el.spec().order
                    ))
                })?
                .points;
            let cells: Vec<i32> = (0..(starts[b + 1] - starts[b]) as i32).collect();
            let mut t = GeomTable::default();
            for chunk in cells.chunks(4096) {
                self.geometry.eval(b as u16, chunk, pts, &mut t)?;
                for (ci, &c) in chunk.iter().enumerate() {
                    for (i, &nd) in dm.cell(starts[b] + c as usize).iter().enumerate() {
                        let row = (ci * pts.len() + i) * gdim;
                        let mut x = [0.0; 3];
                        x[..gdim].copy_from_slice(&t.x[row..row + gdim]);
                        f(&x, &mut out);
                        v[nd as usize * bs..nd as usize * bs + bs].copy_from_slice(&out);
                    }
                }
            }
        }
        Ok(v)
    }

    /// The builder's own transfer from `from`, if it has one.
    pub(crate) fn builder_transfer(
        &self,
        from: &FunctionSpace,
        values: &[f64],
    ) -> Option<Result<Vec<f64>>> {
        self.interp
            .as_ref()
            .and_then(|b| b.transfer(from, self, values))
    }

    /// Moves `values` from `from` into this space: the builder's own
    /// transfer, else evaluation at this space's functional points. The
    /// fallback needs both spaces on the same mesh; after a refine or
    /// coarsen step use [`FunctionSpace::transfer_mapped`].
    pub fn transfer(
        &self,
        _ctx: &TaskCtx,
        from: &FunctionSpace,
        values: &[f64],
    ) -> Result<Vec<f64>> {
        if let Some(r) = self
            .interp
            .as_ref()
            .and_then(|b| b.transfer(from, self, values))
        {
            return r;
        }
        let same_mesh = Arc::ptr_eq(&self.mesh, &from.mesh)
            || self.mesh.source().content_hash() == from.mesh.source().content_hash();
        if !same_mesh {
            return Err(SpaceError::CellMap(
                "the spaces are on different meshes: use transfer_mapped with the step's CellMap"
                    .into(),
            ));
        }
        if from.parts.extraction.is_some() || self.parts.extraction.is_some() {
            return Err(SpaceError::NoFunctionals(
                "evaluate-based transfer does not handle extraction; the function_space module must".into(),
            ));
        }
        let (dt, ds) = (&self.parts.dofmap, &from.parts.dofmap);
        let bs = dt.block_size();
        if ds.block_size() != bs {
            return Err(SpaceError::Units(format!(
                "transfer between block sizes {} and {bs}",
                ds.block_size()
            )));
        }
        let mut v = vec![0.0; dt.num_dofs()];
        let starts = self.mesh.block_starts();
        let mut tab = BasisTable::default();
        for (b, el) in self.elements.iter().enumerate() {
            let pts = &el
                .functionals()
                .ok_or_else(|| {
                    SpaceError::NoFunctionals("target element has no functionals".into())
                })?
                .points;
            from.elements[b].tabulate(pts, 0, &mut tab)?;
            for c in starts[b]..starts[b + 1] {
                let src = ds.cell(c);
                for (i, &nd) in dt.cell(c).iter().enumerate() {
                    for k in 0..bs {
                        let mut s = 0.0;
                        for (j, &sn) in src.iter().enumerate() {
                            s += tab.value(i, j) * values[sn as usize * bs + k];
                        }
                        v[nd as usize * bs + k] = s;
                    }
                }
            }
        }
        Ok(v)
    }
}

/// The checks every builder's output passes (LLD fem-space, "Checks").
pub fn check(
    ctx: &TaskCtx,
    topo: &Topology,
    elems: &BlockElements,
    parts: &SpaceParts,
    unit: &Unit,
    source: &str,
) -> Result<()> {
    let dm = &parts.dofmap;
    let mesh = topo.mesh();
    let ncells = mesh.num_cells();
    if dm.num_cells() != ncells {
        return Err(SpaceError::ShareMismatch {
            source_name: source.into(),
            msg: format!("dof map has {} cells, the mesh {ncells}", dm.num_cells()),
        });
    }
    if let Some(u) = parts.unit {
        if &u != unit {
            return Err(SpaceError::Units(format!(
                "{source} builds a field in {}, the problem asks for {}",
                u.canonical(),
                unit.canonical()
            )));
        }
    }
    // Range and use.
    let mut used = vec![false; dm.num_nodes()];
    for c in 0..ncells {
        for &nd in dm.cell(c) {
            if nd < 0 || nd as usize >= dm.num_nodes() {
                return Err(SpaceError::DofRange {
                    source_name: source.into(),
                    cell: c,
                    dof: i64::from(nd),
                    num: dm.num_nodes(),
                });
            }
            used[nd as usize] = true;
        }
    }
    if let Some(d) = used.iter().position(|u| !u) {
        return Err(SpaceError::DofUnused {
            source_name: source.into(),
            dof: d,
        });
    }
    // Shared entities give the same dofs from both sides.
    let cell_block = topo.cell_blocks()?;
    let tdim = topo.dim();
    for d in 0..tdim {
        if !elems
            .iter()
            .any(|e| e.spec().dofs_per_entity[d as usize] > 0)
        {
            continue;
        }
        let conn = topo.connectivity(ctx, tdim, d)?;
        let mut seen: HashMap<i32, (usize, Vec<i32>)> = HashMap::new();
        for c in 0..ncells {
            let el = &elems[cell_block[c] as usize];
            let nodes = dm.cell(c);
            if nodes.len() != el.ndofs() && parts.extraction.is_none() {
                return Err(SpaceError::ShareMismatch {
                    source_name: source.into(),
                    msg: format!(
                        "cell {c} lists {} dofs, its element has {}",
                        nodes.len(),
                        el.ndofs()
                    ),
                });
            }
            if parts.extraction.is_some() {
                continue;
            }
            for (e, &g) in conn.row(c).iter().enumerate() {
                let mut s: Vec<i32> = el
                    .entity_dofs(d, e)
                    .iter()
                    .map(|&l| nodes[l as usize])
                    .collect();
                s.sort_unstable();
                match seen.get(&g) {
                    None => {
                        seen.insert(g, (c, s));
                    }
                    Some((c0, s0)) if *s0 != s => {
                        return Err(SpaceError::ShareMismatch {
                            source_name: source.into(),
                            msg: format!(
                                "entity {g} (dimension {d}): cell {c0} gives dofs {s0:?}, cell {c} gives {s:?}"
                            ),
                        });
                    }
                    Some(_) => {}
                }
            }
        }
    }
    parts.constraints.check(dm.num_dofs(), source)?;
    if let Some(x) = &parts.extraction {
        let len0 = dm.cell(0).len();
        let basis = elems[0].ndofs();
        x.check(ncells, len0, basis, source)?;
    }
    if let Some(w) = &parts.weights {
        if w.len() != dm.num_nodes() {
            return Err(SpaceError::ExtractionShape {
                source_name: source.into(),
                msg: format!("{} NURBS weights for {} nodes", w.len(), dm.num_nodes()),
            });
        }
    }
    Ok(())
}
