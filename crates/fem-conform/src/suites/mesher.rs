//! `mesher/1`: meshes made from `[geometry]`.

use std::collections::BTreeSet;
use std::sync::Arc;

use fem_host::CallSpec;
use fem_ids::codes;
use fem_mesh::{Mesh, Orderings, RefCell, RefCellRegistry};
use fem_plan::PlanOptions;
use fem_pxf::PxfObject;
use fem_schema::ErrorObject;
use serde_json::{Map, Value, json};

use super::Suite;
use crate::ctx::{Case, Ctx, R, Stop, contract, ensure, fail, innermost, skip, within};
use crate::geo::{Geo, distance};
use crate::{Level, Test, always};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.mesher.001",
        purpose: "The mesh passes the kernel's checks and every cell has a positive Jacobian",
        level: Level::Basic,
        needs: always,
        expects: codes::MESH_CHECK,
        causes: "Nodes of a cell in another order than the one node_ordering names, or an index that counts from 1.",
        run: valid,
    },
    Test {
        id: "conform.mesher.002",
        purpose: "No point is there twice",
        level: Level::Basic,
        needs: always,
        expects: codes::MESH_DUPLICATE_VERTEX,
        causes: "Parts of the domain meshed one by one without merging the points on their common boundary.",
        run: duplicates,
    },
    Test {
        id: "conform.mesher.003",
        purpose: "Every named tag is on some cell or facet, and every tag has a name",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "tag_names lists a part of the boundary that the mesh does not mark, so a condition on it would do nothing.",
        run: tags,
    },
    Test {
        id: "conform.mesher.004",
        purpose: "The node ordering converts to pxf-1 and back unchanged",
        level: Level::Basic,
        needs: always,
        expects: codes::MESH_ORDERING_UNKNOWN,
        causes: "node_ordering in the mesh differs from the capability, or names an ordering the kernel has no converter for.",
        run: ordering,
    },
    Test {
        id: "conform.mesher.005",
        purpose: "The mesher's own reference cells are valid",
        level: Level::Basic,
        needs: always,
        expects: codes::MESH_REFCELL_INVALID,
        causes: "Faces that do not close the cell, or a node map that is no permutation (D-042).",
        run: refcells,
    },
    Test {
        id: "conform.mesher.006",
        purpose: "Interior facets belong to two cells and the boundary is closed, unless hanging faces are marked",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "A crack between two parts of the mesh, a point on the edge of a cell that does not use it, or cells on top of each other.",
        run: conforming,
    },
    Test {
        id: "conform.mesher.007",
        purpose: "The cells fill the domain: their measures sum to its length, area or volume",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Cells missing at the end of a loop, or curved nodes not on the curve. Curved domains need a looser tolerance in [conformance.tolerances].",
        run: volume,
    },
    super::perf("conform.mesher.008"),
];

/// The [geometry] tables of a case: the one of its problem, else the unit
/// square and cube.
fn geometries(cx: &Ctx, case: &Case) -> R<Vec<Map<String, Value>>> {
    if let Some(p) = &case.problem {
        let mut o = PlanOptions::new(p);
        o.isolated = true;
        o.dev = true;
        return match fem_plan::load::load(&o) {
            Ok(p) => Ok(vec![p.doc.geometry]),
            Err(d) => fail(codes::PLAN_PROBLEM, d.render()),
        };
    }
    let dims = cx.capability("dims");
    let dims = dims
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_u64);
    let shape = |s: &str| json!({"shape": s}).as_object().cloned().unwrap_or_default();
    let v: Vec<_> = dims
        .map(|d| match d {
            1 => shape("interval"),
            2 => shape("square"),
            _ => shape("cube"),
        })
        .collect();
    Ok(if v.is_empty() { vec![Map::new()] } else { v })
}

/// A mesh the module made.
struct Made {
    /// As it came.
    object: Arc<PxfObject>,
    /// Descriptors of its own cells.
    cells: Vec<Arc<PxfObject>>,
    /// Exact measure, if known.
    measure: Option<f64>,
}

impl Made {
    fn registry(&self) -> R<RefCellRegistry> {
        let mut reg = RefCellRegistry::builtin();
        for c in &self.cells {
            reg = reg.with(RefCell::from_descriptor(c.meta())?)?;
        }
        Ok(reg)
    }

    fn mesh(&self, cx: &Ctx) -> R<Mesh> {
        let reg = self.registry()?;
        let from = self.object.meta()["node_ordering"]
            .as_str()
            .unwrap_or("pxf-1");
        let o = Orderings::builtin().convert(&self.object, from, "pxf-1", &reg, &cx.alloc)?;
        Ok(Mesh::from_pxf(o, &reg)?)
    }
}

/// The meshes of all cases. A case may refuse a geometry with an error of
/// its own, not all of them.
fn meshes(cx: &mut Ctx) -> R<Vec<Made>> {
    let mut made = Vec::new();
    for case in cx.cases.clone() {
        let rig = cx.rig(&case.params)?;
        let mut refused: Option<ErrorObject> = None;
        let mut some = false;
        for g in geometries(cx, &case)? {
            let unit = matches!(
                g.get("shape").and_then(Value::as_str),
                Some("square" | "cube" | "interval")
            );
            let spec = CallSpec::run("generate").param("geometry", Value::Object(g));
            match rig.call(spec) {
                Ok(o) => {
                    let Some(object) = o.output("mesh") else {
                        return fail(codes::HOST_PORT_TYPE, "generate returned no mesh");
                    };
                    let own = o.outputs.iter().filter(|(p, _)| p.starts_with("refcells"));
                    some = true;
                    made.push(Made {
                        object: object.clone(),
                        cells: own.map(|(_, o)| o.clone()).collect(),
                        measure: case
                            .measure
                            .or((unit && case.problem.is_none()).then_some(1.0)),
                    });
                }
                Err(e) if innermost(&e).category() != fem_ids::Category::Crash => {
                    refused = Some(e);
                }
                Err(e) => return Err(e.into()),
            }
        }
        if let (false, Some(e)) = (some, refused) {
            return Err(Stop::Fail(Box::new(e.with_hint(
                "give the mesher something it can mesh: [[conformance.cases]] with params, and a problem file with its [geometry]",
            ))));
        }
        cx.done(rig);
    }
    Ok(made)
}

fn sample(cx: &mut Ctx) -> R {
    meshes(cx).map(drop)
}

fn valid(cx: &mut Ctx) -> R {
    for m in meshes(cx)? {
        let mesh = m.mesh(cx)?;
        ensure(mesh.num_cells() > 0, || "the mesh has no cells".into())?;
        let g = Geo::new(&mesh)?;
        for (i, c) in g.cells.iter().enumerate() {
            if c.kind.as_ref().is_some_and(|(r, _)| {
                r.shape() == r.name && fem_quadrature::rule(&r.name, 1).is_none()
            }) {
                continue;
            }
            let (_, least) = g.cell_measure(c)?;
            if least <= 0.0 {
                let m = format!("cell {i} has the Jacobian determinant {least:.3e}");
                return fail(codes::MESH_INVERTED_CELL, m);
            }
        }
    }
    Ok(())
}

fn duplicates(cx: &mut Ctx) -> R {
    for m in meshes(cx)? {
        let g = Geo::new(&m.mesh(cx)?)?;
        let near = 1e-10 * g.size();
        let mut order: Vec<usize> = (0..g.points.len()).collect();
        order.sort_by(|a, b| g.points[*a][0].total_cmp(&g.points[*b][0]));
        for (i, &a) in order.iter().enumerate() {
            for &b in &order[i + 1..] {
                if g.points[b][0] - g.points[a][0] > near {
                    break;
                }
                if distance(&g.points[a], &g.points[b]) <= near {
                    let m = format!("points {a} and {b} are both at {:?}", g.points[a]);
                    return fail(codes::MESH_DUPLICATE_VERTEX, m);
                }
            }
        }
    }
    Ok(())
}

fn tags(cx: &mut Ctx) -> R {
    for m in meshes(cx)? {
        let mesh = m.mesh(cx)?;
        let mut used = BTreeSet::new();
        for t in mesh.blocks().iter().filter_map(|b| b.tags()) {
            used.extend(t.to_vec::<i32>()?);
        }
        for f in mesh.facets() {
            if let Some(t) = &f.tags {
                used.extend(t.to_vec::<i32>()?);
            }
        }
        for (id, name) in mesh.tag_names(true).iter().chain(mesh.tag_names(false)) {
            ensure(used.contains(id), || {
                format!("the tag {name} ({id}) is on no cell and no facet")
            })?;
        }
    }
    Ok(())
}

fn ordering(cx: &mut Ctx) -> R {
    let declared = cx.capability("node_ordering");
    let declared = declared.as_str().unwrap_or("pxf-1").to_string();
    for m in meshes(cx)? {
        let from = m.object.meta()["node_ordering"].as_str().unwrap_or("pxf-1");
        ensure(from == declared, || {
            format!("the mesh is in {from} ordering, the capability says {declared}")
        })?;
        let (reg, all) = (m.registry()?, Orderings::builtin());
        let own = all.convert(&m.object, from, "pxf-1", &reg, &cx.alloc)?;
        let back = all.convert(&own, "pxf-1", from, &reg, &cx.alloc)?;
        for (path, a) in m.object.arrays() {
            let b = back.array(path.as_str())?;
            ensure(a.read()?.bytes() == b.read()?.bytes(), || {
                format!("{} changes on the way to pxf-1 and back", path.as_str())
            })?;
        }
    }
    Ok(())
}

fn refcells(cx: &mut Ctx) -> R {
    let all = meshes(cx)?;
    if all.iter().all(|m| m.cells.is_empty()) {
        return skip("the mesher gives no reference cells of its own");
    }
    for m in all {
        m.registry()?;
    }
    Ok(())
}

/// A vertex strictly between the ends of an edge of the boundary.
fn hangs(
    g: &Geo,
    edges: &BTreeSet<(i32, i32)>,
    vertices: &BTreeSet<i32>,
) -> Option<(i32, (i32, i32))> {
    for &(a, b) in edges {
        let (p, q) = (g.points[a as usize], g.points[b as usize]);
        let len = distance(&p, &q);
        for &v in vertices.iter().filter(|v| **v != a && **v != b) {
            let x = g.points[v as usize];
            if distance(&p, &x) + distance(&x, &q) - len < 1e-12 * len {
                return Some((v, (a, b)));
            }
        }
    }
    None
}

/// Checks that facets match across cells and that the boundary has no
/// boundary itself.
pub(super) fn matching(g: &Geo) -> R {
    let facets = g.facets();
    if let Some((v, c)) = facets.iter().find(|(_, c)| c.len() > 2) {
        return contract(format!("the facet {v:?} belongs to {} cells", c.len()));
    }
    // A sheet or a wire in space has an open boundary of its own.
    if g.hanging || g.dim != g.gdim {
        return Ok(());
    }
    let mut edges = BTreeSet::new();
    let mut vertices = BTreeSet::new();
    let mut around = std::collections::BTreeMap::<Vec<i32>, usize>::new();
    for cells in facets.values().filter(|c| c.len() == 1) {
        let (c, f) = cells[0];
        let v = g.facet_vertices(&g.cells[c], f);
        vertices.extend(v.iter().copied());
        if g.dim == 1 {
            continue;
        }
        // Edges of the facet: itself in 2D, its sides in 3D.
        let sides: Vec<(i32, i32)> = match (g.dim, v.len()) {
            (2, _) => vec![(v[0], v[1])],
            // Quad faces are stored row by row.
            (_, 4) => vec![(v[0], v[1]), (v[2], v[3]), (v[0], v[2]), (v[1], v[3])],
            (_, n) => (0..n).map(|i| (v[i], v[(i + 1) % n])).collect(),
        };
        for (a, b) in sides {
            let e = (a.min(b), a.max(b));
            edges.insert(e);
            if g.dim == 2 {
                *around.entry(vec![a]).or_default() += 1;
                *around.entry(vec![b]).or_default() += 1;
            } else {
                *around.entry(vec![e.0, e.1]).or_default() += 1;
            }
        }
    }
    if let Some((e, n)) = around.iter().find(|(_, n)| **n % 2 == 1) {
        return contract(format!(
            "the boundary is open at {e:?}: {n} of its facets meet there"
        ));
    }
    if let Some((v, (a, b))) = hangs(g, &edges, &vertices) {
        return contract(format!(
            "vertex {v} lies on the edge from {a} to {b} of a cell that does not use it, and the mesh does not say hanging_faces"
        ));
    }
    Ok(())
}

fn conforming(cx: &mut Ctx) -> R {
    for m in meshes(cx)? {
        matching(&Geo::new(&m.mesh(cx)?)?)?;
    }
    Ok(())
}

fn volume(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-10);
    let mut known = 0;
    for m in meshes(cx)? {
        let Some(want) = m.measure else { continue };
        let g = Geo::new(&m.mesh(cx)?)?;
        let have = g.measure()?;
        within((have - want).abs() / want, tol, || {
            format!("the cells measure {have}, the domain {want}")
        })?;
        known += 1;
    }
    match known {
        0 => skip("no case gives the measure of its domain"),
        _ => Ok(()),
    }
}
