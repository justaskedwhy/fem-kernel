//! Pipeline roles of the test module: function spaces, boundary
//! conditions, form transforms. The module id picks the variant.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use fem_mesh::RefCellRegistry;
use fem_pxf::{DType, PxfBuilder, PxfObject, PxfType, types};
use fem_shm::Allocator;
use fem_space::{BasisTable, Element};
use fem_units::Unit;
use serde_json::{Value, json};

use fem_ids::codes;
use fem_schema::ErrorObject;

use super::{Res, fail, formulation};

pub type Outs = Vec<(String, PxfObject)>;

/// What a call gets.
pub struct Call<'a> {
    pub module: &'a str,
    pub op: &'a str,
    pub params: &'a Value,
    pub inputs: &'a BTreeMap<String, PxfObject>,
}

impl Call<'_> {
    pub fn input(&self, port: &str) -> Res<&PxfObject> {
        let o = self.inputs.get(port);
        o.ok_or_else(|| fail(format!("no input {port}")))
    }

    pub fn numbers(&self, port: &str, path: &str) -> Res<Vec<f64>> {
        let a = self.input(port)?.array(path);
        a.and_then(|a| a.to_vec()).map_err(|e| fail(e.to_string()))
    }

    pub fn indices(&self, port: &str, path: &str) -> Res<Vec<i32>> {
        let a = self.input(port)?.array(path);
        a.and_then(|a| a.to_vec()).map_err(|e| fail(e.to_string()))
    }
}

/// What the module keeps between calls.
#[derive(Default)]
pub struct Memory {
    /// Points and cells of the mesh the last space was built on.
    points: Vec<f64>,
    cells: Vec<Vec<i32>>,
    /// States to hand to `core.output.emit`, with their times.
    pub emit: Vec<(f64, PxfObject)>,
    /// The distributed orders of the time system.
    pub densities: Vec<Value>,
}

/// The numbers of an array.
enum Data {
    F64(Unit, Vec<f64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

/// One step of `M u' + D u = f` from t = 0 to 1 for a linear u, where D is
/// a distributed order with weights `gamma(2 - alpha) c(x)`. The derivative
/// of order alpha is then `(u1 - u0) / gamma(2 - alpha)`, so that D counts
/// like a matrix with c and the length of the range in it. `c` is a Vector
/// with the nodal values of c(x).
pub fn distributed_step(densities: &[Value], c: &Value) -> Res<Value> {
    let r = |id: &str| json!({"$ref": id});
    let mut list = Vec::new();
    let mut sum = vec![json!([1.0, "atom0"])];
    for (k, d) in densities.iter().enumerate() {
        let (a, b) = (d["range"][0].as_f64(), d["range"][1].as_f64());
        let len = b.unwrap_or(0.0) - a.unwrap_or(0.0);
        let weight = &d["weight"];
        match (weight["expr"].as_str().unwrap_or_default(), &d["matrix"]) {
            ("gamma(2 - alpha)", Value::String(m)) => sum.push(json!([len, m])),
            (w, Value::Null)
                if w.starts_with("gamma(2 - alpha)*") && weight["of"] == json!(["alpha", "x"]) =>
            {
                let term = format!("c*{}", d["term"].as_str().unwrap_or_default());
                let id = format!("term{k}");
                list.push(json!({"id": id, "method": "core.assemble.term",
                    "params": {"term": term, "out": "matrix", "coefficients": {"c": c}}}));
                sum.push(json!([len, r(&id)]));
            }
            _ => return Err(fail(format!("an unknown distributed order: {d}"))),
        }
    }
    list.extend([
        json!({"id": "f", "method": "core.assemble.force",
               "params": {"t": 1.0, "u": "$input:state"}}),
        json!({"id": "b", "method": "core.vector.combine", "params": {"terms": [[1.0, r("f")]]}}),
        json!({"id": "a", "method": "core.assemble.combination", "params": {"terms": sum}}),
        json!({"id": "d", "method": "core.linalg.solve", "params": {"a": r("a"), "b": r("b")}}),
        json!({"id": "u1", "method": "core.vector.combine",
               "params": {"terms": [[1.0, "$input:state"], [1.0, r("d")]]}, "keep": true}),
    ]);
    Ok(json!({"requests": list}))
}

/// Collects the arrays of an object.
pub struct Make<'a>(PxfBuilder<'a>, Vec<(String, Vec<usize>, Data)>);

impl<'a> Make<'a> {
    pub fn new<T: PxfType>(a: &'a Allocator, meta: Value) -> Make<'a> {
        Make(PxfBuilder::of::<T>(a, meta), vec![])
    }

    fn with(mut self, path: &str, shape: &[usize], d: Data) -> Make<'a> {
        self.1.push((path.into(), shape.to_vec(), d));
        self
    }

    pub fn f64(self, path: &str, shape: &[usize], unit: Unit, v: &[f64]) -> Make<'a> {
        self.with(path, shape, Data::F64(unit, v.to_vec()))
    }

    pub fn i32(self, path: &str, shape: &[usize], v: &[i32]) -> Make<'a> {
        self.with(path, shape, Data::I32(v.to_vec()))
    }

    pub fn i64(self, path: &str, shape: &[usize], v: &[i64]) -> Make<'a> {
        self.with(path, shape, Data::I64(v.to_vec()))
    }

    pub fn done(self) -> PxfObject {
        let Make(mut b, list) = self;
        let mut slots = Vec::new();
        for (path, shape, d) in &list {
            let (ty, unit) = match d {
                Data::F64(u, _) => (DType::F64, Some(*u)),
                Data::I32(_) => (DType::I32, None),
                Data::I64(_) => (DType::I64, None),
            };
            slots.push(b.array(path, ty, shape, unit).unwrap());
        }
        for (s, (_, _, d)) in slots.into_iter().zip(&list) {
            match d {
                Data::F64(_, v) => b.fill_from(s, v).unwrap(),
                Data::I32(v) => b.fill_from(s, v).unwrap(),
                Data::I64(v) => b.fill_from(s, v).unwrap(),
            }
        }
        b.finish().unwrap()
    }
}

/// Answers the operations of this file; `None` for the others.
pub fn run(a: &Allocator, m: &mut Memory, c: &Call<'_>) -> Option<Res<(Value, Outs)>> {
    let one = |port: &str, o: Res<PxfObject>| Some(o.map(|o| (json!({}), vec![(port.into(), o)])));
    match c.op {
        // For the fallbacks: it starts and answers nothing.
        _ if c.module.starts_with("test.broken") => Some(Err(fail("broken on purpose"))),
        "step"
            if c.params["dt"].as_f64()
                > c.params["config"]["fail_above"].as_f64().or(Some(f64::MAX)) =>
        {
            let dt = &c.params["dt"];
            let e = ErrorObject::new(
                codes::LINALG_NOT_CONVERGED,
                format!("dt = {dt} is too much"),
            );
            Some(Err(super::RpcError {
                data: serde_json::to_value(e).ok(),
                ..fail("the step failed")
            }))
        }
        "rule" if c.module == "test.least" => one("rule", Ok(least_rule(a, c))),
        "rule" if c.module == "test.light" => one("rule", Ok(light_rule(a, c))),
        "apply" if c.module == "test.hangs" => {
            one("mesh", Ok(super::mesh_that_says(a, 3, 3, true)))
        }
        "apply" if c.module == "test.lossy" => one("mesh", Ok(super::square_mesh(a, 3, 3))),
        "build" => one("parts", space(a, m, c)),
        "interpolate" => one("values", interpolate(a, c)),
        "geometry" => one("geometry", geometry(a, m, c)),
        "extract" => one("local", extract(a, c)),
        "values" => one("values", bc_values(a, c)),
        "constraints" => one("constraints", bc_rows(a, c)),
        "compile" => one("library", compile(a, c)),
        "local" | "local_facets" | "action" | "assemble" => Some(formulation::run(a, c)),
        "run" if c.module.starts_with("test.whole") => Some(whole(a, m, c)),
        "apply" if c.module.starts_with("test.cells") => one("mesh", own_cells(a, c)),
        "apply" if c.module == "test.tiles" => one("mesh", tiles(a, c)),
        "describe" | "tabulate" | "rule" if c.module.starts_with("test.big") => big(a, c),
        "describe" if c.module.starts_with("test.nodal") => one("spec", nodal_spec(a, c)),
        "tabulate" if c.module.starts_with("test.nodal") => one("table", nodal_table(a, c)),
        "evaluate" if c.module.starts_with("test.nodal") => one("values", nodal_values(a, c)),
        "describe" if c.module == "test.flux" => one("spec", Ok(flux(a, c))),
        "transform" => Some(rewritten(a, c).map(|o| (json!({}), o))),
        _ => None,
    }
}

// ------------------------------------------------------------ spaces

/// The unknowns are the values at the mesh nodes, numbered backwards. In
/// the variants with an extraction they are half the values, and every
/// cell lists them in the opposite order of its element's functions.
fn space(a: &Allocator, m: &mut Memory, c: &Call<'_>) -> Res<PxfObject> {
    let mesh = c.input("mesh")?;
    let bs = c.params["components"].as_u64().unwrap_or(1) as usize;
    m.points = c.numbers("mesh", "points")?;
    m.cells.clear();
    let n = m.points.len() / 3;
    let unit = mesh.get("points").and_then(|p| p.unit());
    let kind = match c.module {
        "test.space_table" => "table",
        "test.space_module" => "module",
        _ => "none",
    };
    let block = mesh.get("blocks/0/connectivity");
    let width = block.ok_or_else(|| fail("a mesh with one block"))?.shape()[1];
    let mut dofs = Vec::new();
    for cell in c.indices("mesh", "blocks/0/connectivity")?.chunks(width) {
        let mut own: Vec<i32> = cell.iter().map(|v| n as i32 - 1 - v).collect();
        if kind != "none" {
            own.reverse();
        }
        dofs.extend(own);
        m.cells.push(cell.to_vec());
    }
    if c.module == "test.space_edges" {
        same_edges(c, &m.cells)?;
    }
    let at: Vec<f64> = m.points.chunks(3).rev().flatten().copied().collect();
    let meta = json!({"num_nodes": n, "num_dofs": n * bs, "block_size": bs, "extraction": kind});
    let mut o = Make::new::<types::SpaceParts>(a, meta)
        .i32("cell_nodes", &[m.cells.len(), width], &dofs)
        .f64("node_coords", &[n, 3], unit.unwrap_or(Unit::ONE), &at);
    if kind == "table" {
        let mut t = vec![0.0; width * width];
        for i in 0..width {
            t[i * width + width - 1 - i] = 2.0;
        }
        o = o
            .f64("extraction/matrices", &[1, width, width], Unit::ONE, &t)
            .i32("extraction/cell", &[m.cells.len()], &vec![0; m.cells.len()]);
    }
    Ok(o.done())
}

/// The tables of the capability `topology`: every edge of a cell joins two of
/// its vertices, and lists the cell in turn.
fn same_edges(c: &Call<'_>, cells: &[Vec<i32>]) -> Res<()> {
    let t = c.input("topology")?;
    if t.meta()["tables"] != json!(["cells_edges", "edges_vertices", "edges_cells"]) {
        return Err(fail(format!("tables {}", t.meta()["tables"])));
    }
    let row = |name: &str, i: usize| -> Res<Vec<i32>> {
        let o = t
            .array(&format!("tables/{name}/offsets"))
            .map_err(|e| fail(e.to_string()))?;
        let o = o.to_vec::<i64>().map_err(|e| fail(e.to_string()))?;
        let all = c.indices("topology", &format!("tables/{name}/targets"))?;
        Ok(all[o[i] as usize..o[i + 1] as usize].to_vec())
    };
    let point = c.indices("topology", "vertex_points")?;
    for (k, cell) in cells.iter().enumerate() {
        let edges = row("cells_edges", k)?;
        for &e in &edges {
            let ends = row("edges_vertices", e as usize)?;
            let own = ends.iter().all(|&v| cell.contains(&point[v as usize]));
            if edges.len() != cell.len()
                || !own
                || !row("edges_cells", e as usize)?.contains(&(k as i32))
            {
                return Err(fail(format!("edge {e} of cell {k}")));
            }
        }
    }
    Ok(())
}

fn interpolate(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let mut v = c.numbers("f", "values")?;
    if c.module != "test.space" {
        v.iter_mut().for_each(|x| *x *= 0.5);
    }
    let f = c.input("f")?;
    let unit = f.get("values").and_then(|x| x.unit()).unwrap_or(Unit::ONE);
    let o = Make::new::<types::Vector>(a, json!({}));
    Ok(o.f64("values", &[v.len()], unit, &v).done())
}

fn extract(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let local = c.input("local")?;
    let m = local.get("values").map_or(1, |x| x.shape()[1]);
    let mut v = c.numbers("local", "values")?;
    for row in v.chunks_mut(m) {
        row.reverse();
        row.iter_mut().for_each(|x| *x *= 2.0);
    }
    let o = Make::new::<types::LocalVectors>(a, local.meta().clone());
    Ok(o.f64("values", &[v.len() / m, m], Unit::ONE, &v).done())
}

/// The straight-sided triangle or quad of the mesh.
fn geometry(a: &Allocator, m: &Memory, c: &Call<'_>) -> Res<PxfObject> {
    let pts = c.numbers("points", "values")?;
    let mut out = Vec::new();
    for k in c.indices("cells", "indices")? {
        let cell = &m.cells[k as usize];
        for p in pts.chunks(2) {
            let (x, y) = (p[0], p[1]);
            // Value and both derivatives of each corner's function.
            let n: Vec<[f64; 3]> = match cell.len() {
                3 => vec![[1.0 - x - y, -1.0, -1.0], [x, 1.0, 0.0], [y, 0.0, 1.0]],
                _ => vec![
                    [(1.0 - x) * (1.0 - y), y - 1.0, x - 1.0],
                    [x * (1.0 - y), 1.0 - y, -x],
                    [(1.0 - x) * y, -y, 1.0 - x],
                    [x * y, y, x],
                ],
            };
            let sum = |i: usize, d: usize| -> f64 {
                let at = |v: i32| m.points[3 * v as usize + i];
                cell.iter().zip(&n).map(|(v, n)| at(*v) * n[d]).sum()
            };
            out.extend([sum(0, 0), sum(1, 0)]);
            out.extend([sum(0, 1), sum(0, 2), sum(1, 1), sum(1, 2)]);
        }
    }
    let o = Make::new::<types::Array>(a, json!({}));
    Ok(o.f64("values", &[out.len() / 6, 6], Unit::ONE, &out).done())
}

/// Quads under the name `cell`, each with its corners in another order.
fn own_cells(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let conf = &c.params["config"];
    let mut meta = c.input("mesh")?.meta().clone();
    meta["cell_blocks"][0]["cell_type"] = conf["cell"].clone();
    let order = conf["corners"].as_array().cloned().unwrap_or_default();
    let order: Vec<usize> = order
        .iter()
        .filter_map(Value::as_u64)
        .map(|v| v as usize)
        .collect();
    let cells = c.indices("mesh", "blocks/0/connectivity")?;
    let cells: Vec<i32> = cells
        .chunks(4)
        .flat_map(|q| order.iter().map(|&i| q[i]).collect::<Vec<_>>())
        .collect();
    let points = c.numbers("mesh", "points")?;
    let sides = c.indices("mesh", "facets/0/connectivity")?;
    let tags = c.indices("mesh", "facets/0/tags")?;
    Ok(Make::new::<types::Mesh>(a, meta)
        .f64("points", &[points.len() / 3, 3], Unit::ONE, &points)
        .i32("blocks/0/connectivity", &[cells.len() / 4, 4], &cells)
        .i32("facets/0/connectivity", &[tags.len(), 2], &sides)
        .i32("facets/0/tags", &[tags.len()], &tags)
        .done())
}

/// The truncated square tiling: every point of a mesh of quads that is not
/// on the boundary becomes a small square standing on its tip, which cuts
/// the corners off the cells around it. They have 5, 6 or 8 sides then.
fn tiles(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let mut points = c.numbers("mesh", "points")?;
    let old = points.clone();
    let cells = c.indices("mesh", "blocks/0/connectivity")?;
    let sides = c.indices("mesh", "facets/0/connectivity")?;
    let tags = c.indices("mesh", "facets/0/tags")?;
    let outer: BTreeSet<i32> = sides.iter().copied().collect();
    // The new point next to `v` on the way to `w`; the first one of every
    // `v` takes its number.
    let mut near: BTreeMap<i32, Vec<(i32, i32)>> = BTreeMap::new();
    let mut toward = |v: i32, w: i32| -> i32 {
        let known = near.entry(v).or_default();
        if let Some((_, p)) = known.iter().find(|(x, _)| *x == w) {
            return *p;
        }
        let at = |n: i32, d: usize| old[n as usize * 3 + d];
        let x = [0, 1, 2].map(|d| at(v, d) + 0.25 * (at(w, d) - at(v, d)));
        let p = match known.is_empty() {
            true => {
                points[v as usize * 3..][..3].copy_from_slice(&x);
                v
            }
            false => {
                points.extend(x);
                points.len() as i32 / 3 - 1
            }
        };
        known.push((w, p));
        p
    };
    let mut rings: Vec<Vec<i32>> = Vec::new();
    for q in cells.chunks(4) {
        let walk = [q[0], q[1], q[3], q[2]];
        let mut ring = Vec::new();
        for i in 0..4 {
            let (from, v, to) = (walk[(i + 3) % 4], walk[i], walk[(i + 1) % 4]);
            match outer.contains(&v) {
                true => ring.push(v),
                false => ring.extend([toward(v, from), toward(v, to)]),
            }
        }
        rings.push(ring);
    }
    for (v, mut list) in near {
        let turn = |w: i32| {
            let d = |k: usize| old[w as usize * 3 + k] - old[v as usize * 3 + k];
            d(1).atan2(d(0))
        };
        list.sort_by(|a, b| turn(a.0).total_cmp(&turn(b.0)));
        rings.push(list.into_iter().map(|(_, p)| p).collect());
    }
    let mut meta = c.input("mesh")?.meta().clone();
    meta["cell_blocks"] = json!([{"cell_type": "polygon", "order": 1}]);
    let mut offsets = vec![0];
    for r in &rings {
        offsets.push(offsets[offsets.len() - 1] + r.len() as i64);
    }
    let rings = rings.concat();
    Ok(Make::new::<types::Mesh>(a, meta)
        .f64("points", &[points.len() / 3, 3], Unit::ONE, &points)
        .i64("blocks/0/offsets", &[offsets.len()], &offsets)
        .i32("blocks/0/vertices", &[rings.len()], &rings)
        .i32("facets/0/connectivity", &[tags.len(), 2], &sides)
        .i32("facets/0/tags", &[tags.len()], &tags)
        .done())
}

/// The kernel's nodal element that the call asks for.
fn nodal(c: &Call<'_>) -> Res<Arc<dyn Element>> {
    let name = c.params["cell_type"].as_str().unwrap_or_default();
    let reg = RefCellRegistry::builtin();
    let (id, _, _) = reg.resolve(name).map_err(|e| fail(e.to_string()))?;
    let order = c.params["order"].as_u64().unwrap_or(1) as u8;
    fem_space::nodal(reg.get(id).clone(), order, 1).map_err(|e| fail(e.to_string()))
}

/// Its dofs one entity after the other, the order element modules have; the
/// kernel's own is another one on quadrilaterals and hexahedra.
fn by_entity(el: &dyn Element) -> Vec<usize> {
    let cell = el.refcell();
    let mut out = Vec::new();
    for d in 0..=cell.dim {
        let n = if d == cell.dim {
            1
        } else {
            cell.sub_entities(d).len()
        };
        let n = if d == 0 { cell.vertices.len() } else { n };
        for e in 0..n {
            out.extend(el.entity_dofs(d, e).iter().map(|&i| i as usize));
        }
    }
    out
}

/// Its description with its points; as `test.nodal_perms` also with the order
/// of the dofs of every face, as `test.nodal_silent` with neither.
fn nodal_spec(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let el = nodal(c)?;
    let dim = el.refcell().dim as usize;
    let own = |d: usize| el.entity_dofs(d as u8, 0).len();
    let shared = |d: usize| if d < dim { own(d) } else { 0 };
    let per = [shared(0), shared(1), shared(2), own(dim)];
    let meta = json!({
        "family": "P", "order": c.params["order"], "cell_type": c.params["cell_type"],
        "value_shape": [], "continuity": "H1", "mapping": "identity",
        "dofs_per_entity": {"vertex": per[0], "edge": per[1], "face": per[2], "cell": per[3]},
    });
    let mut o = Make::new::<types::ElementSpec>(a, meta);
    if c.module == "test.nodal_silent" {
        return Ok(o.done());
    }
    let order = by_entity(&*el);
    // As it was before D-158: `test.nodal_mixed` does not tell its order.
    if c.module != "test.nodal_mixed" {
        let mut to: Vec<i32> = order.iter().map(|&i| i as i32).collect();
        // The two dofs of edge 1 the wrong way round.
        if c.module == "test.nodal_twisted" && per[1] == 2 {
            to.swap(
                per[0] * el.refcell().vertices.len() + 2,
                per[0] * el.refcell().vertices.len() + 3,
            );
        }
        o = o.i32("to_pxf1", &[to.len()], &to);
    }
    if c.module == "test.nodal_perms" {
        let (faces, k) = (el.refcell().sub_entities(2).len(), per[2]);
        let mut v = Vec::new();
        for f in 0..faces {
            let own = el.entity_dofs(2, f);
            for code in 0..8 {
                let dofs = el.entity_perm(2, f, code);
                let place = |d: &u16| own.iter().position(|x| x == d).unwrap() as i32;
                v.extend(dofs.iter().map(place));
            }
        }
        o = o.i32("face_perms", &[faces, 8, k], &v);
    }
    let at = &el.functionals().ok_or_else(|| fail("no points"))?.points;
    let mut at: Vec<f64> = order.iter().flat_map(|&i| at[i][..dim].to_vec()).collect();
    if c.module == "test.nodal_shifted" {
        // Two points that are not where the functions have their dofs.
        let n = at.len();
        let (a, b) = at[n - 2 * dim..].split_at_mut(dim);
        a.swap_with_slice(b);
    }
    Ok(o.f64("ref_dof_points", &[el.ndofs(), dim], Unit::ONE, &at)
        .done())
}

/// Its functions at points: twice what they are as `test.nodal_wrong`.
fn nodal_values(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let table = nodal_table(a, c)?;
    let t: Vec<f64> = table
        .array("values")
        .and_then(|a| a.to_vec())
        .map_err(|e| fail(e.to_string()))?;
    let n = nodal(c)?.ndofs();
    let dofs = c.numbers("dofs", "values")?;
    let by = if c.module == "test.nodal_wrong" {
        2.0
    } else {
        1.0
    };
    let mut out = Vec::new();
    for u in dofs.chunks(n) {
        let at = |t: &[f64]| by * t.iter().zip(u).map(|(t, u)| t * u).sum::<f64>();
        out.extend(t.chunks(n).map(at));
    }
    let shape = [dofs.len() / n, t.len() / n];
    let o = Make::new::<types::Array>(a, json!({}));
    Ok(o.f64("values", &shape, Unit::ONE, &out).done())
}

fn nodal_table(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let el = nodal(c)?;
    let dim = el.refcell().dim as usize;
    let mut points = Vec::new();
    for p in c.numbers("points", "values")?.chunks(dim) {
        let mut x = [0.0; 3];
        x[..dim].copy_from_slice(p);
        points.push(x);
    }
    let mut t = BasisTable::default();
    el.tabulate(&points, 1, &mut t)
        .map_err(|e| fail(e.to_string()))?;
    let (n, k) = (points.len(), el.ndofs());
    let order = by_entity(&*el);
    let of = |all: &[f64], w: usize| -> Vec<f64> {
        let at = (0..n).flat_map(|q| order.iter().map(move |i| (q * k + i) * w));
        at.flat_map(|i| all[i..i + w].to_vec()).collect()
    };
    Ok(
        Make::new::<types::BasisTable>(a, json!({"element_id": "nodal"}))
            .f64("values", &[n, k, 1], Unit::ONE, &of(&t.values, 1))
            .f64("derivs", &[n, k, dim, 1], Unit::ONE, &of(&t.derivs, dim))
            .done(),
    )
}

/// What a Raviart-Thomas element of lowest order says about itself.
fn flux(a: &Allocator, c: &Call<'_>) -> PxfObject {
    let meta = json!({
        "family": "RT", "order": 1, "cell_type": c.params["cell_type"], "value_shape": [2],
        "dofs_per_entity": {"vertex": 0, "edge": 1, "face": 0, "cell": 0},
        "continuity": "Hdiv", "mapping": "contravariant_piola",
    });
    Make::new::<types::ElementSpec>(a, meta)
        .f64(
            "ref_dof_points",
            &[3, 2],
            Unit::ONE,
            &[0.5, 0.0, 0.0, 0.5, 0.5, 0.5],
        )
        .done()
}

/// One point in the middle with a weight that is too small.
fn light_rule(a: &Allocator, c: &Call<'_>) -> PxfObject {
    let meta = json!({"cell_type": c.params["cell_type"], "degree": c.params["degree"]});
    let o = Make::new::<types::QuadratureRule>(a, meta);
    let o = o.f64("points", &[1, 2], Unit::ONE, &[0.25, 0.25]);
    o.f64("weights", &[1], Unit::ONE, &[0.4]).done()
}

/// Gauss points on the unit square, 3 by 3 up to degree 5, else 4 by 4: no
/// more than the degree needs.
fn least_rule(a: &Allocator, c: &Call<'_>) -> PxfObject {
    let few = c.params["degree"].as_u64() <= Some(5);
    let (x, w): (&[f64], &[f64]) = match few {
        true => (&[0.0, 0.7745966692414834], &[8.0 / 9.0, 5.0 / 9.0]),
        false => (
            &[0.3399810435848563, 0.8611363115940526],
            &[0.6521451548625461, 0.3478548451374538],
        ),
    };
    let line: Vec<(f64, f64)> = [-1.0, 1.0]
        .iter()
        .flat_map(|s| x.iter().zip(w).map(move |(x, w)| (s * x, *w)))
        .filter(|(x, _)| !(*x == 0.0 && x.is_sign_negative()))
        .map(|(x, w)| ((1.0 + x) / 2.0, w / 2.0))
        .collect();
    let (mut points, mut weights) = (vec![], vec![]);
    for (x, u) in &line {
        for (y, v) in &line {
            points.extend([*x, *y]);
            weights.push(u * v);
        }
    }
    let n = weights.len();
    let meta = json!({"cell_type": c.params["cell_type"], "degree": c.params["degree"]});
    let o = Make::new::<types::QuadratureRule>(a, meta);
    let o = o.f64("points", &[n, 2], Unit::ONE, &points);
    o.f64("weights", &[n], Unit::ONE, &weights).done()
}

/// The bilinear element and a Gauss rule on the square with side 2.
fn big(a: &Allocator, c: &Call<'_>) -> Option<Res<(Value, Outs)>> {
    let one = |port: &str, o: PxfObject| Some(Ok((json!({}), vec![(port.to_string(), o)])));
    let cell = &c.params["cell_type"];
    if cell != "test.big" {
        return Some(Err(fail(format!("asked for {cell}"))));
    }
    match c.op {
        "describe" => {
            let meta = json!({
                "family": "P", "order": 1, "cell_type": cell, "value_shape": [],
                "dofs_per_entity": {"vertex": 1, "edge": 0, "face": 0, "cell": 0},
                "continuity": "H1", "mapping": "identity",
            });
            let at = [0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 2.0, 2.0];
            let o = Make::new::<types::ElementSpec>(a, meta);
            one(
                "spec",
                o.f64("ref_dof_points", &[4, 2], Unit::ONE, &at).done(),
            )
        }
        "tabulate" => {
            let pts = match c.numbers("points", "values") {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            let (mut v, mut d) = (vec![], vec![]);
            for p in pts.chunks(2) {
                let (x, y) = (p[0] / 2.0, p[1] / 2.0);
                v.extend([(1.0 - x) * (1.0 - y), x * (1.0 - y), (1.0 - x) * y, x * y]);
                let own = [y - 1.0, x - 1.0, 1.0 - y, -x, -y, 1.0 - x, y, x];
                d.extend(own.map(|g| g / 2.0));
            }
            let n = pts.len() / 2;
            let o = Make::new::<types::BasisTable>(a, json!({"element_id": "P1 on test.big"}))
                .f64("values", &[n, 4, 1], Unit::ONE, &v)
                .f64("derivs", &[n, 4, 1, 2], Unit::ONE, &d);
            one("table", o.done())
        }
        _ => {
            let g = (3.0f64 / 5.0).sqrt();
            let line = [(1.0 - g, 5.0 / 9.0), (1.0, 8.0 / 9.0), (1.0 + g, 5.0 / 9.0)];
            let (mut p, mut w) = (vec![], vec![]);
            for (y, wy) in line {
                for (x, wx) in line {
                    p.extend([x, y]);
                    w.push(wx * wy);
                }
            }
            let meta = json!({"cell_type": cell, "degree": 5});
            let o = Make::new::<types::QuadratureRule>(a, meta)
                .f64("points", &[9, 2], Unit::ONE, &p)
                .f64("weights", &[9], Unit::ONE, &w);
            one("rule", o.done())
        }
    }
}

// ------------------------------------------------------------ forms

/// The form with term `term` multiplied by `factor`; or, with `expr`, that
/// term replaced by an expression.
fn rewritten(a: &Allocator, c: &Call<'_>) -> Res<Outs> {
    let conf = &c.params["config"];
    let mut form = c.input("form")?.meta().clone();
    let k = conf["term"].as_u64().unwrap_or(0) as usize;
    let term = &mut form["terms"][k]["expr"];
    *term = match conf.get("expr") {
        Some(e) => e.clone(),
        None => json!({"op": "mul", "args": [{"const": conf["factor"]}, term.clone()]}),
    };
    // More terms, and fields of its own for them.
    let list = |k: &str| conf[k].as_array().cloned().unwrap_or_default();
    form["terms"].as_array_mut().unwrap().extend(list("terms"));
    let mut outs = Vec::new();
    for (k, s) in list("storage").into_iter().enumerate() {
        if s["kind"] == "aux" {
            let name = s["name"].as_str().unwrap_or_default();
            let test = format!("v_{name}");
            form["trial"].as_array_mut().unwrap().push(json!(name));
            form["test"].as_array_mut().unwrap().push(json!(test));
            form["test_fields"][&test] = json!(name);
        }
        let port = match k {
            0 => "storage".to_string(),
            k => format!("storage[{k}]"),
        };
        outs.push((port, Make::new::<types::AuxDecl>(a, s).done()));
    }
    outs.push(("form".into(), Make::new::<types::WeakForm>(a, form).done()));
    Ok(outs)
}

// ------------------------------------------------------------ everything

/// `-laplace(u) = 2 pi^2 sin(pi x) sin(pi y)` with P1 triangles on the unit
/// square, u = 0 on its boundary: mesh, assembly and solve, nothing of it
/// from the kernel. With `steps` in its params it returns `u = t x`
/// instead, for t = 1, 2, ..., and emits all but the last, or those of `emit`.
fn whole(a: &Allocator, m: &mut Memory, c: &Call<'_>) -> Res<(Value, Outs)> {
    let conf = &c.params["config"];
    let (points, cells) = match c.inputs.contains_key("mesh") {
        true => (
            c.numbers("mesh", "points")?,
            c.indices("mesh", "blocks/0/connectivity")?,
        ),
        false => {
            let n = conf["cells"].as_u64().unwrap_or(4) as usize;
            let mut points = Vec::new();
            let mut cells = Vec::new();
            for j in 0..=n {
                for i in 0..=n {
                    points.extend([i as f64 / n as f64, j as f64 / n as f64, 0.0]);
                }
            }
            for j in 0..n {
                for i in 0..n {
                    let p = (j * (n + 1) + i) as i32;
                    let up = p + n as i32 + 1;
                    cells.extend([p, p + 1, up + 1, p, up + 1, up]);
                }
            }
            (points, cells)
        }
    };
    let n = points.len() / 3;
    let u = |t: f64| points.chunks(3).map(move |p| t * p[0]).collect::<Vec<_>>();
    let state = |t: f64, v: &[f64]| {
        let shape = [conf["rows"].as_u64().unwrap_or(n as u64) as usize];
        Make::new::<types::Solution>(a, json!({"time": t}))
            .f64("values", &shape, Unit::ONE, &v[..shape[0]])
            .done()
    };
    let solution = match conf["steps"].as_u64() {
        Some(steps) => {
            let given = conf["emit"].as_array();
            let all: Vec<f64> = match given {
                Some(l) => l.iter().filter_map(Value::as_f64).collect(),
                None => (1..steps).map(|k| k as f64).collect(),
            };
            m.emit = all.into_iter().map(|t| (t, state(t, &u(t)))).collect();
            state(steps as f64, &u(steps as f64))
        }
        None => state(0.0, &poisson(&points, &cells)),
    };
    if let Some(file) = conf["file"].as_str() {
        std::fs::write(file, format!("{n} nodes")).map_err(|e| fail(e.to_string()))?;
    }
    let meta = json!({
        "dim": 2, "gdim": 2, "cell_blocks": [{"cell_type": "tri"}],
        "node_ordering": conf["ordering"].as_str().unwrap_or("vtk"),
    });
    let mesh = Make::new::<types::Mesh>(a, meta)
        .f64("points", &[n, 3], Unit::ONE, &points)
        .i32("blocks/0/connectivity", &[cells.len() / 3, 3], &cells)
        .done();
    let outs = vec![("solution".into(), solution), ("mesh".into(), mesh)];
    Ok((json!({}), outs))
}

fn poisson(points: &[f64], cells: &[i32]) -> Vec<f64> {
    use std::f64::consts::PI;
    let n = points.len() / 3;
    let at = |v: i32| (points[3 * v as usize], points[3 * v as usize + 1]);
    let inside = |v: usize| {
        let (x, y) = at(v as i32);
        [x, 1.0 - x, y, 1.0 - y].iter().all(|d| *d > 1e-9)
    };
    let mut k: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n];
    let mut b = vec![0.0; n];
    for c in cells.chunks(3) {
        let p = [at(c[0]), at(c[1]), at(c[2])];
        let edge = |i: usize| {
            let (q, r) = (p[(i + 1) % 3], p[(i + 2) % 3]);
            (q.1 - r.1, r.0 - q.0)
        };
        let g = [edge(0), edge(1), edge(2)];
        let area = (g[0].0 * g[1].1 - g[0].1 * g[1].0).abs() / 2.0;
        for i in 0..3 {
            for j in 0..3 {
                let v = (g[i].0 * g[j].0 + g[i].1 * g[j].1) / (4.0 * area);
                *k[c[i] as usize].entry(c[j] as usize).or_default() += v;
                // The middle of an edge has half of each of its ends.
                if i != j {
                    let (x, y) = ((p[i].0 + p[j].0) / 2.0, (p[i].1 + p[j].1) / 2.0);
                    let f = 2.0 * PI * PI * (PI * x).sin() * (PI * y).sin();
                    b[c[i] as usize] += area / 3.0 * f / 2.0;
                }
            }
        }
    }
    // Conjugate gradients on the inner nodes.
    let keep = |v: &mut Vec<f64>| (0..n).filter(|i| !inside(*i)).for_each(|i| v[i] = 0.0);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    keep(&mut b);
    let (mut x, mut r, mut p) = (vec![0.0; n], b.clone(), b.clone());
    let (mut rr, stop) = (dot(&r, &r), 1e-24 * dot(&b, &b));
    while rr > stop {
        let row = |r: &BTreeMap<usize, f64>| r.iter().map(|(j, v)| v * p[*j]).sum();
        let mut q: Vec<f64> = k.iter().map(row).collect();
        keep(&mut q);
        let s = rr / dot(&p, &q);
        for i in 0..n {
            x[i] += s * p[i];
            r[i] -= s * q[i];
        }
        let new = dot(&r, &r);
        for i in 0..n {
            p[i] = r[i] + new / rr * p[i];
        }
        rr = new;
    }
    x
}

/// Builds `kernel.c` around the form with the C compiler. The slot's params
/// say where the reference evaluator's library is (`reference`) and give a
/// `scale` for a kernel that is wrong, from the first call on or after some
/// that are `right`. It counts its builds in `log`.
fn compile(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let io = |e: std::io::Error| fail(e.to_string());
    let conf = |k: &str| c.params["config"][k].as_str().unwrap_or_default();
    let dir = Path::new(c.params["dir"].as_str().unwrap_or_default());
    let form = c.input("form")?.meta();
    let head = json!({
        "weak_form": form, "basis": c.params["basis"], "coefficients": c.params["coefficients"],
    })
    .to_string();
    // As a C text, without the closing brace.
    let head = json!(head[..head.len() - 1]).to_string();
    let source = format!("#define FORM {head}\n{}", include_str!("kernel.c"));
    let (src, lib) = (dir.join("kernel.c"), dir.join("kernel.so"));
    std::fs::write(&src, source).map_err(io)?;
    let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let reference = conf("reference");
    let ok = Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()))
        .args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(&lib)
        .arg(&src)
        .arg(format!(
            "-DSCALE={}",
            c.params["config"]["scale"].as_f64().unwrap_or(1.0)
        ))
        .arg(format!(
            "-DRIGHT={}",
            c.params["config"]["right"].as_u64().unwrap_or(0)
        ))
        .arg(format!("-I{}", here.join("fem-host/include").display()))
        .arg(format!(
            "-I{}",
            here.join("fem-reference-capi/include").display()
        ))
        .arg(format!("-L{reference}"))
        .arg(format!("-Wl,-rpath,{reference}"))
        .arg("-lfem_reference_capi")
        .status()
        .map_err(io)?;
    if !ok.success() {
        return Err(fail("the C compiler failed"));
    }
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(conf("log"));
    writeln!(log.map_err(io)?, "{}", lib.display()).map_err(io)?;
    let bytes = std::fs::read(&lib).map_err(io)?;
    let mut meta = json!({
        "library": lib.display().to_string(),
        "hash": blake3::hash(&bytes).to_hex().as_str(),
        "form": c.input("form")?.content_hash().to_hex(),
        "target": "cpu",
        "kernels": [{
            "name": "kernel.eval", "out": c.params["out"],
            "measure": form["terms"][0]["measure"]["kind"],
        }],
    });
    // The kernel that reads this field also adds 1 to it.
    let counts = &c.params["config"]["counts"];
    let read = c.params["coefficients"].as_array().unwrap();
    if c.params["out"] == "vector" && read.contains(counts) {
        meta["kernels"][0]["qp_state"] = counts.clone();
    }
    Ok(Make::new::<types::CompiledFormulation>(a, meta).done())
}

// ------------------------------------------------------------ conditions

/// `scale * x * t^power`, or `scale * x` without a power. The module
/// `test.bc_rates` also gives the time derivatives.
fn bc_values(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let conf = |key: &str| c.params["config"][key].as_f64();
    let t = c.params["t"].as_f64().unwrap_or(0.0);
    let p = conf("power").unwrap_or(0.0);
    let f = match c.params["derivative"].as_u64().unwrap_or(0) {
        0 => t.powf(p),
        1 => p * t.powf(p - 1.0),
        _ => p * (p - 1.0) * t.powf(p - 2.0),
    };
    let tags = c.indices("tags", "indices")?;
    let points = c.numbers("points", "values")?;
    if tags.len() * 3 != points.len() {
        return Err(fail("a tag for every point"));
    }
    let of = |x: &[f64]| conf("scale").unwrap_or(1.0) * x[0] * f;
    let v: Vec<f64> = points.chunks(3).map(of).collect();
    let o = Make::new::<types::Array>(a, json!({}));
    Ok(o.f64("values", &[v.len()], Unit::ONE, &v).done())
}

/// Ties the side x = 1 to the side x = 0.
fn bc_rows(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let x = c.numbers("space", "node_coords")?;
    let (mut left, mut right) = (vec![], vec![]);
    for (i, p) in x.chunks(3).enumerate() {
        match p[0] {
            x if x.abs() < 1e-12 => left.push((p[1], i as i32)),
            x if (x - 1.0).abs() < 1e-12 => right.push((p[1], i as i32)),
            _ => {}
        }
    }
    left.sort_by(|a, b| a.0.total_cmp(&b.0));
    right.sort_by(|a, b| a.0.total_cmp(&b.0));
    let of = |l: &[(f64, i32)]| -> Vec<i32> { l.iter().map(|x| x.1).collect() };
    let (n, offsets) = (left.len(), (0..=left.len() as i64).collect::<Vec<_>>());
    let meta = json!({"num_dofs": c.input("space")?.meta()["num_dofs"]});
    let o = Make::new::<types::Constraints>(a, meta)
        .i32("rows", &[n], &of(&right))
        .i64("offsets", &[n + 1], &offsets)
        .i32("cols", &[n], &of(&left))
        .f64("vals", &[n], Unit::ONE, &vec![1.0; n]);
    Ok(o.done())
}
