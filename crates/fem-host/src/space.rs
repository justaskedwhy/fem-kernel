//! fem-space's `SpaceBuilder` and `GeometryMap` from a function_space/1
//! module (D-043, D-060, D-082, D-083).
//!
//! `build` is always the module's. `interpolate`, `transfer` and
//! `geometry` are asked for only when the module declares the capability;
//! otherwise the kernel's own way is used. With extraction `module` the
//! module applies its matrices to unit vectors, a few cells at a time, and
//! the kernel uses the answer like a stored matrix.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use fem_ids::codes;
use fem_mesh::{Mesh, Topology, TopologyNeeds};
use fem_pxf::{ArrayPath, DType, Header, PxfArray, PxfBuilder, PxfObject, PxfType};
use fem_runtime::TaskCtx;
use fem_schema::ErrorObject;
use fem_space::{
    BlockElements, CellMap, CellMapKind, Constraints, DofMap, Extraction, FunctionSpace, GeomTable,
    GeometryMap, Result, SpaceBuilder, SpaceError, SpaceParts,
};
use fem_units::Unit;
use serde_json::{Value, json};

use crate::host::{CallOutput, CallSpec, Host, InstanceId};
use crate::plugs::{array, element_spec, space_err, vector};
use crate::registry::ModuleRecord;

fn pxf(e: fem_pxf::PxfError) -> SpaceError {
    SpaceError::Pxf(e)
}

/// The module, called by one thread at a time (D-087).
struct Module {
    host: Arc<Host>,
    id: InstanceId,
    name: String,
    turn: Mutex<()>,
}

impl Module {
    fn call(&self, mut spec: CallSpec) -> Result<CallOutput> {
        spec.stage = Some(fem_ids::StageId::new("function_space"));
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        self.host.call(self.id, spec).map_err(space_err)
    }

    /// For what it reads.
    fn alloc(&self) -> fem_shm::Allocator {
        self.host.allocator_for(self.id)
    }

    fn numbers(&self, out: &CallOutput, port: &str) -> Result<Vec<f64>> {
        let o = out.output(port).ok_or_else(|| {
            let m = format!("the module returned no {port}");
            space_err(ErrorObject::new(codes::HOST_PORT_TYPE, m).with_module(self.name.as_str()))
        })?;
        o.array("values").and_then(|a| a.to_vec()).map_err(pxf)
    }

    fn wrong(&self, msg: String) -> SpaceError {
        let e = ErrorObject::new(codes::HOST_PORT_TYPE, msg);
        space_err(e.with_module(self.name.as_str()))
    }
}

/// A function_space/1 module as a [`SpaceBuilder`].
pub struct ModuleSpace {
    module: Arc<Module>,
    /// Components of the field.
    components: usize,
    unit: Unit,
}

impl std::fmt::Debug for ModuleSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModuleSpace")
            .field("module", &self.module.name)
            .finish()
    }
}

impl ModuleSpace {
    /// The builder for one field with `components` components.
    pub fn new(host: Arc<Host>, id: InstanceId, components: usize, unit: Unit) -> ModuleSpace {
        let name = host.instance(id).map(|i| i.record.label());
        ModuleSpace {
            module: Arc::new(Module {
                host,
                id,
                name: name.unwrap_or_default(),
                turn: Mutex::new(()),
            }),
            components,
            unit,
        }
    }

    fn can(&self, key: &str) -> bool {
        let i = self.module.host.instance(self.module.id);
        i.is_some_and(|i| i.record.capability(key).and_then(Value::as_bool) == Some(true))
    }

    fn tables(&self, dim: u8) -> Result<Tables> {
        let i = self.module.host.instance(self.module.id);
        i.map_or(Ok(vec![]), |i| named_tables(&i.record, dim))
            .map_err(space_err)
    }

    /// The tables of the module, without copying them.
    fn topology(&self, ctx: &TaskCtx, topo: &Topology) -> Result<Option<PxfObject>> {
        let dim = topo.mesh().dim;
        let asked = self.tables(dim)?;
        if asked.is_empty() {
            return Ok(None);
        }
        let (alloc, shared) = topo.allocator();
        let v = topo.vertex_points()?;
        let v = PxfArray::from_slice(alloc, shared, &[v.len()], None, v).map_err(pxf)?;
        let path = |p: &str| ArrayPath::new(p).map_err(pxf);
        let mut arrays = BTreeMap::from([(path("vertex_points")?, v)]);
        let mut names = Vec::new();
        for (name, (from, to)) in asked {
            let t = topo.connectivity(ctx, from, to)?;
            let (offsets, targets) = t.arrays();
            arrays.insert(path(&format!("tables/{name}/offsets"))?, offsets.clone());
            arrays.insert(path(&format!("tables/{name}/targets"))?, targets.clone());
            names.push(name);
        }
        let meta = json!({"dim": dim, "tables": names});
        let header = Header::new(fem_pxf::types::MeshTopology::SCHEMA, meta);
        PxfObject::assemble(header, arrays).map(Some).map_err(pxf)
    }

    fn extraction(&self, o: &PxfObject) -> Result<Option<Extraction>> {
        let need = |path: &str| {
            let m = format!("extraction without the array {path}");
            o.get(path).ok_or_else(|| self.module.wrong(m))
        };
        Ok(match o.meta()["extraction"].as_str().unwrap_or("none") {
            "none" => None,
            "module" => Some(Extraction::Module),
            "table" => {
                let m = need("extraction/matrices")?;
                Some(Extraction::Table {
                    n: m.shape()[1],
                    m: m.shape()[2],
                    unique: m.to_vec().map_err(pxf)?,
                    of_cell: need("extraction/cell")?.to_vec().map_err(pxf)?,
                })
            }
            _ => {
                let (mut sizes, mut per_dir) = (vec![], vec![]);
                while let Some(a) = o.get(&format!("extraction/dir/{}", sizes.len())) {
                    sizes.push(a.shape()[1]);
                    per_dir.push(a.to_vec().map_err(pxf)?);
                }
                let span = need("extraction/span")?;
                let width = span.shape()[1];
                if width != sizes.len() || !(1..=3).contains(&width) {
                    let m = format!("{} directions, spans of {width}", sizes.len());
                    return Err(self.module.wrong(m));
                }
                let flat: Vec<i32> = span.to_vec().map_err(pxf)?;
                let one = |s: &[i32]| {
                    let mut x = [0; 3];
                    x[..width].copy_from_slice(s);
                    x
                };
                Some(Extraction::Tensor {
                    sizes,
                    per_dir,
                    span_of_cell: flat.chunks_exact(width).map(one).collect(),
                })
            }
        })
    }
}

impl SpaceBuilder for ModuleSpace {
    fn name(&self) -> &str {
        &self.module.name
    }

    fn needs(&self, mesh: &Mesh, _: &BlockElements) -> TopologyNeeds {
        // A name nobody knows is an error of `build`.
        let own = self.tables(mesh.dim).unwrap_or_default();
        TopologyNeeds::of(own.into_iter().map(|(_, pair)| pair))
    }

    fn build(&self, ctx: &TaskCtx, topo: &Topology, elems: &BlockElements) -> Result<SpaceParts> {
        let mesh = topo.mesh();
        let src = mesh.source();
        let src = PxfObject::assemble(src.header().clone(), src.arrays().clone()).map_err(pxf)?;
        let mut spec = CallSpec::run("build")
            .param("components", json!(self.components))
            .input("mesh", Arc::new(src))
            .output("parts", "SpaceParts");
        for (k, e) in elems.iter().enumerate() {
            let s = element_spec(&self.module.alloc(), e.as_ref()).map_err(pxf)?;
            spec = spec.input(&crate::list_item("elements", k), Arc::new(s));
        }
        if let Some(t) = self.topology(ctx, topo)? {
            spec = spec.input("topology", Arc::new(t));
        }
        let out = self.module.call(spec)?;
        let o = out
            .output("parts")
            .ok_or_else(|| self.module.wrong("the module returned no parts".into()))?;
        if o.get("weights").is_some() {
            let e = ErrorObject::new(
                codes::PLAN_NOT_SUPPORTED,
                "rational (NURBS) weights of a function_space module are not supported yet",
            );
            return Err(space_err(e.with_module(self.module.name.as_str())));
        }
        let dofmap = DofMap::from_pxf(o, self.module.host.allocator())?;
        if dofmap.block_size() != self.components {
            return Err(self.module.wrong(format!(
                "a space with {} per node for a field with {}",
                fem_schema::words::counted(dofmap.block_size(), "component"),
                self.components
            )));
        }
        let unit = match o.meta()["units"].as_str() {
            None => None,
            Some(u) => Some(
                u.parse()
                    .map_err(|e| SpaceError::Units(format!("{u}: {e}")))?,
            ),
        };
        let geometry = self.can("provides_geometry").then(|| {
            Arc::new(ModuleGeometry {
                module: self.module.clone(),
                gdim: mesh.gdim,
                dim: mesh.dim,
            }) as Arc<dyn GeometryMap>
        });
        Ok(SpaceParts {
            dofmap,
            extraction: self.extraction(o)?,
            weights: None,
            constraints: Constraints::from_pxf(o, "constraints/")?,
            geometry,
            unit,
        })
    }

    fn interpolates(&self) -> bool {
        self.can("interpolate")
    }

    fn interpolate(
        &self,
        space: &FunctionSpace,
        f: &(dyn Fn(&[f64; 3], &mut [f64]) + Sync),
    ) -> Option<Result<Vec<f64>>> {
        if !self.interpolates() {
            return None;
        }
        // Where the module put its dofs.
        let points = space.dofmap().node_coords()?;
        let bs = self.components;
        let mut v = vec![0.0; points.len() * bs];
        for (x, out) in points.iter().zip(v.chunks_exact_mut(bs)) {
            f(x, out);
        }
        let ask = || {
            let meta = json!({"location": "dof", "name": "f", "units": self.unit.canonical()});
            let alloc = &self.module.alloc();
            let mut b = PxfBuilder::of::<fem_pxf::types::Field>(alloc, meta);
            let shape = [v.len()];
            let s = b
                .array("values", DType::F64, &shape, Some(self.unit))
                .map_err(pxf)?;
            b.fill_from(s, &v).map_err(pxf)?;
            let spec = CallSpec::run("interpolate")
                .input("f", Arc::new(b.finish().map_err(pxf)?))
                .output("values", "Vector");
            let got = self.module.numbers(&self.module.call(spec)?, "values")?;
            self.sized(got, space.num_dofs())
        };
        Some(ask())
    }

    fn transfer(
        &self,
        from: &FunctionSpace,
        to: &FunctionSpace,
        values: &[f64],
        map: Option<&CellMap>,
    ) -> Option<Result<Vec<f64>>> {
        if !self.can("transfer") {
            return None;
        }
        let ask = || {
            let alloc = &self.module.alloc();
            let dofs = |s: &FunctionSpace| s.dofmap().to_pxf(alloc, s.mesh().length_unit());
            let u = vector(alloc, values).map_err(space_err)?;
            let mut spec = CallSpec::run("transfer")
                .input("from", Arc::new(dofs(from)?))
                .input("to", Arc::new(dofs(to)?))
                .input("u", Arc::new(u))
                .output("values", "Vector");
            if let Some(m) = map {
                let kind = match m.kind {
                    CellMapKind::Refine => "refine",
                    CellMapKind::Coarsen => "coarsen",
                };
                let meta = json!({"kind": kind});
                let mut b = PxfBuilder::of::<fem_pxf::types::CellMap>(alloc, meta);
                let s = b
                    .array("parent", DType::I32, &[m.parent.len()], None)
                    .map_err(pxf)?;
                b.fill_from(s, &m.parent).map_err(pxf)?;
                spec = spec.input("parent", Arc::new(b.finish().map_err(pxf)?));
            }
            let got = self.module.numbers(&self.module.call(spec)?, "values")?;
            self.sized(got, to.num_dofs())
        };
        Some(ask())
    }

    fn extract(&self, block: u16, cells: &[i32], n: usize, m: usize) -> Result<Vec<f64>> {
        let alloc = &self.module.alloc();
        let list: Vec<i32> = cells
            .iter()
            .flat_map(|&c| std::iter::repeat_n(c, m))
            .collect();
        let mut unit = vec![0.0; list.len() * m];
        for (k, row) in unit.chunks_exact_mut(m).enumerate() {
            row[k % m] = 1.0;
        }
        let meta = json!({"cell_block": block});
        let mut b = PxfBuilder::of::<fem_pxf::types::LocalVectors>(alloc, meta);
        let shape = [list.len(), m];
        let s = b
            .array("values", DType::F64, &shape, Some(Unit::ONE))
            .map_err(pxf)?;
        b.fill_from(s, &unit).map_err(pxf)?;
        let spec = CallSpec::run("extract")
            .input("block", Arc::new(indices(alloc, &list)?))
            .input("local", Arc::new(b.finish().map_err(pxf)?))
            .output("local", "LocalVectors");
        let got = self.module.numbers(&self.module.call(spec)?, "local")?;
        let got = self.sized(got, list.len() * n)?;
        // The answer for unit vector j is column j of C.
        let mut c = vec![0.0; cells.len() * n * m];
        for (k, col) in got.chunks_exact(n).enumerate() {
            let (cell, j) = (k / m, k % m);
            for (i, v) in col.iter().enumerate() {
                c[(cell * n + i) * m + j] = *v;
            }
        }
        Ok(c)
    }
}

impl ModuleSpace {
    fn sized(&self, v: Vec<f64>, want: usize) -> Result<Vec<f64>> {
        if v.len() != want {
            let m = format!("{} numbers, wanted {want}", v.len());
            return Err(self.module.wrong(m));
        }
        Ok(v)
    }
}

/// What a function_space module needs of a mesh with cells of dimension
/// `dim`, from its manifest: the kernel builds it before the module starts
/// (D-077).
pub fn topology_needs(
    record: &ModuleRecord,
    dim: u8,
) -> std::result::Result<TopologyNeeds, ErrorObject> {
    let own = named_tables(record, dim)?;
    Ok(TopologyNeeds::of(own.into_iter().map(|(_, pair)| pair)))
}

/// Tables of a mesh by name, each with its two dimensions.
type Tables = Vec<(String, (u8, u8))>;

/// The tables in the capability `topology` (`cells_edges`), each with its two
/// dimensions. One that does not exist on this mesh is left out.
fn named_tables(record: &ModuleRecord, dim: u8) -> std::result::Result<Tables, ErrorObject> {
    let side = |s: &str| match s {
        "cells" => Some(dim),
        "facets" => Some(dim.saturating_sub(1)),
        "edges" => Some(1),
        "vertices" => Some(0),
        _ => None,
    };
    let mut out = Vec::new();
    let list = record.capability("topology").and_then(Value::as_array);
    for n in list.into_iter().flatten() {
        let n = n.as_str().unwrap_or_default();
        let pair = n.split_once('_');
        let pair = pair.filter(|(a, b)| a != b);
        let pair = pair.and_then(|(a, b)| Some((side(a)?, side(b)?)));
        let Some((a, b)) = pair else {
            let m = format!("the capability topology lists {n:?}, which is not a table of a mesh");
            return Err(ErrorObject::new(codes::HOST_MANIFEST, m)
                .with_module(record.id.as_str())
                .with_hint("write what each row is of and what it lists, like cells_edges"));
        };
        if a != b && a.max(b) <= dim {
            out.push((n.to_string(), (a, b)));
        }
    }
    Ok(out)
}

fn indices(alloc: &fem_shm::Allocator, v: &[i32]) -> Result<PxfObject> {
    let mut b = PxfBuilder::of::<fem_pxf::types::Array>(alloc, json!({}));
    let s = b
        .array("indices", DType::I32, &[v.len()], None)
        .map_err(pxf)?;
    b.fill_from(s, v).map_err(pxf)?;
    b.finish().map_err(pxf)
}

/// The module's map from reference to physical points.
struct ModuleGeometry {
    module: Arc<Module>,
    gdim: u8,
    dim: u8,
}

impl std::fmt::Debug for ModuleGeometry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModuleGeometry")
            .field("module", &self.module.name)
            .finish()
    }
}

impl GeometryMap for ModuleGeometry {
    fn gdim(&self) -> u8 {
        self.gdim
    }

    fn eval(
        &self,
        block: u16,
        cells: &[i32],
        ref_pts: &[[f64; 3]],
        out: &mut GeomTable,
    ) -> Result<()> {
        let (gdim, dim) = (self.gdim as usize, self.dim as usize);
        let alloc = &self.module.alloc();
        let flat: Vec<f64> = ref_pts.iter().flat_map(|p| p[..dim].to_vec()).collect();
        let pts = array(alloc, &[ref_pts.len(), dim], &flat).map_err(space_err)?;
        let spec = CallSpec::run("geometry")
            .param("block", json!(block))
            .input("cells", Arc::new(indices(alloc, cells)?))
            .input("points", Arc::new(pts))
            .output("geometry", "Array");
        let got = self.module.numbers(&self.module.call(spec)?, "geometry")?;
        let (rows, width) = (cells.len() * ref_pts.len(), gdim * (1 + dim));
        if got.len() != rows * width {
            let m = format!("geometry: {} numbers, wanted {rows} x {width}", got.len());
            return Err(self.module.wrong(m));
        }
        let (mut x, mut j) = (Vec::new(), Vec::new());
        for p in got.chunks_exact(width) {
            x.extend_from_slice(&p[..gdim]);
            j.extend_from_slice(&p[gdim..]);
        }
        *out = GeomTable::from_map(ref_pts.len(), gdim, dim, x, j);
        Ok(())
    }
}
