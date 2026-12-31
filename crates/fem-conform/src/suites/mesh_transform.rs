//! `mesh_transform/1`: new meshes from the ones of the fixture pack.

use std::collections::BTreeMap;
use std::sync::Arc;

use fem_fixtures::MESHES;
use fem_host::CallSpec;
use fem_ids::{Category, codes};
use fem_mesh::{Mesh, Orderings, RefCellRegistry};
use fem_pxf::types::Field;
use fem_pxf::{DType, PxfBuilder, PxfObject};
use fem_space::{BlockElements, CellMap, CellMapKind, DefaultSpace, Element, Lagrange};
use fem_units::Unit;
use serde_json::json;

use super::Suite;
use super::mesher::matching;
use crate::ctx::{
    Ctx, R, Rig, Stop, contract, difference, ensure, fail, innermost, kernel_mesh, skip, within,
};
use crate::geo::{Geo, numbers, space, straight};
use crate::{Level, Test, always};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.mesh_transform.001",
        purpose: "The new mesh passes the kernel's checks and every cell has a positive Jacobian",
        level: Level::Basic,
        needs: always,
        expects: codes::MESH_CHECK,
        causes: "New cells list their nodes in another order than pxf-1, or point to nodes of the old mesh.",
        run: valid,
    },
    Test {
        id: "conform.mesh_transform.002",
        purpose: "Splitting and merging cells comes with a CellMap: every cell has its parent",
        level: Level::Basic,
        needs: maps,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "The output parent is missing, or counts from 1. For refine it has an entry per new cell, for coarsen one per old cell.",
        run: parents,
    },
    Test {
        id: "conform.mesh_transform.003",
        purpose: "The names of the parts are still on cells and facets",
        level: Level::Basic,
        needs: keeps_tags,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "Facets of the boundary are split without copying their tag, or tag_names is not copied.",
        run: tags,
    },
    Test {
        id: "conform.mesh_transform.004",
        purpose: "Cells still meet face to face, or the mesh says that it has hanging faces",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "A cell is split and its neighbour is not: hanging_faces = true in the header, and makes_hanging in the manifest.",
        run: hanging,
    },
    Test {
        id: "conform.mesh_transform.005",
        purpose: "The domain keeps its measure, and children fill their parent",
        level: Level::Strict,
        needs: changes,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Mid-points of edges computed from the wrong pair, or cells left out.",
        run: volume,
    },
    Test {
        id: "conform.mesh_transform.006",
        purpose: "Reordering is a permutation of points and cells",
        level: Level::Strict,
        needs: reorders,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "The connectivity is renumbered with the inverse of the permutation the points were moved by.",
        run: reorder,
    },
    Test {
        id: "conform.mesh_transform.007",
        purpose: "Partitioning puts every cell in exactly one part",
        level: Level::Strict,
        needs: partitions,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "The array partition of the mesh is missing or has a part number per point.",
        run: partition,
    },
    Test {
        id: "conform.mesh_transform.008",
        purpose: "A field moved to the new cells and back is unchanged",
        level: Level::Strict,
        needs: maps,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The CellMap names a neighbour of the parent, or lists the children in another order than the cells of the mesh.",
        run: field,
    },
    super::perf("conform.mesh_transform.009"),
];

fn kinds(cx: &Ctx, any: &[&str]) -> Result<(), String> {
    match any.iter().any(|k| cx.has("kinds", k)) {
        true => Ok(()),
        false => Err(format!("kinds has no {}", any.join(" or "))),
    }
}

fn maps(cx: &Ctx) -> Result<(), String> {
    kinds(cx, &["refine", "coarsen"])
}

fn changes(cx: &Ctx) -> Result<(), String> {
    kinds(cx, &["refine", "coarsen", "reorder", "partition", "smooth"])
}

fn reorders(cx: &Ctx) -> Result<(), String> {
    kinds(cx, &["reorder"])
}

fn partitions(cx: &Ctx) -> Result<(), String> {
    kinds(cx, &["partition"])
}

fn keeps_tags(cx: &Ctx) -> Result<(), String> {
    let ok = cx.can("keeps_tags");
    ok.then_some(()).ok_or("keeps_tags is false".into())
}

/// A mesh before and after.
struct Turned {
    name: &'static str,
    old: Arc<Mesh>,
    new: Arc<Mesh>,
    object: Arc<PxfObject>,
    map: Option<CellMap>,
}

/// An error per cell, for transforms that ask where to refine.
fn indicator(cx: &Ctx, cells: usize) -> R<PxfObject> {
    let meta = json!({"location": "cell", "name": "indicator"});
    let mut b = PxfBuilder::of::<Field>(&cx.alloc, meta);
    let s = b.array("values", DType::F64, &[cells], Some(Unit::ONE))?;
    let v: Vec<f64> = (0..cells).map(|i| 1.0 / (1 + i) as f64).collect();
    b.fill_from(s, &v)?;
    Ok(b.finish()?)
}

fn turned(cx: &mut Ctx) -> R<Vec<Turned>> {
    let mut out = Vec::new();
    let mut refused = None;
    for case in cx.cases.clone() {
        let rig = cx.rig(&case.params)?;
        for m in MESHES
            .iter()
            .filter(|m| !m.hanging && m.cells != ["polygon"])
        {
            let object = Arc::new(m.object(&cx.alloc)?);
            let spec = || CallSpec::run("apply").input("mesh", object.clone());
            let mut r = rig.call(spec());
            if r.is_err() {
                let i = Arc::new(indicator(cx, kernel_mesh(&object)?.num_cells())?);
                r = rig.call(spec().input("indicator", i)).or(r);
            }
            let r = match r {
                Ok(r) => r,
                Err(e) if innermost(&e).category() == Category::Crash => return Err(e.into()),
                Err(e) => {
                    refused = Some(e);
                    continue;
                }
            };
            let Some(o) = r.output("mesh") else {
                return fail(codes::HOST_PORT_TYPE, "apply returned no mesh");
            };
            let reg = RefCellRegistry::builtin();
            let from = o.meta()["node_ordering"].as_str().unwrap_or("pxf-1");
            let new = Orderings::builtin().convert(o, from, "pxf-1", &reg, &cx.alloc)?;
            out.push(Turned {
                name: m.name,
                old: kernel_mesh(&object)?,
                new: Arc::new(Mesh::from_pxf(new, &reg)?),
                object: o.clone(),
                map: r
                    .output("parent")
                    .map(|p| CellMap::from_pxf(p))
                    .transpose()?,
            });
        }
        cx.done(rig);
    }
    match (out.is_empty(), refused) {
        (true, Some(e)) => Err(Stop::Fail(Box::new(e))),
        _ => Ok(out),
    }
}

fn sample(cx: &mut Ctx) -> R {
    turned(cx).map(drop)
}

fn valid(cx: &mut Ctx) -> R {
    for t in turned(cx)? {
        let g = Geo::new(&t.new)?;
        ensure(!g.cells.is_empty(), || {
            format!("{}: no cells are left", t.name)
        })?;
        for (i, c) in g.cells.iter().enumerate() {
            let (_, least) = g.cell_measure(c)?;
            if least <= 0.0 {
                let m = format!(
                    "{}: cell {i} has the Jacobian determinant {least:.3e}",
                    t.name
                );
                return fail(codes::MESH_INVERTED_CELL, m);
            }
        }
    }
    Ok(())
}

/// The map with the numbers of children (finer cells) and parents.
fn map(t: &Turned) -> R<(&CellMap, usize, usize)> {
    let Some(m) = &t.map else {
        return contract(format!("{}: no output parent", t.name));
    };
    let (old, new) = (t.old.num_cells(), t.new.num_cells());
    Ok(match m.kind {
        CellMapKind::Refine => (m, new, old),
        CellMapKind::Coarsen => (m, old, new),
    })
}

fn parents(cx: &mut Ctx) -> R {
    for t in turned(cx)? {
        let (m, fine, coarse) = map(&t)?;
        ensure(m.parent.len() == fine, || {
            format!(
                "{}: {} parents for {fine} finer cells",
                t.name,
                m.parent.len()
            )
        })?;
        let mut children = vec![0; coarse];
        for &p in &m.parent {
            match children.get_mut(p as usize) {
                Some(n) if p >= 0 => *n += 1,
                _ => return contract(format!("{}: there is no cell {p}, a parent", t.name)),
            }
        }
        ensure(!children.contains(&0), || {
            format!("{}: a cell of the coarser mesh has no children", t.name)
        })?;
    }
    Ok(())
}

/// How often each tag name is used, on cells and on facets.
fn used(m: &Mesh) -> R<BTreeMap<String, (usize, usize)>> {
    let cells = m.blocks().iter().filter_map(|b| b.tags());
    let facets = m.facets().iter().filter_map(|f| f.tags.as_ref());
    let mut out: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    // A name that nothing uses counts too: it was there.
    let names = [true, false].map(|on| m.tag_names(on));
    for name in names.iter().flat_map(|n| n.values()) {
        out.entry(name.clone()).or_default();
    }
    for (on, arrays) in [(true, cells.collect::<Vec<_>>()), (false, facets.collect())] {
        for tags in arrays {
            for name in tags
                .to_vec::<i32>()?
                .iter()
                .filter_map(|t| m.tag_names(on).get(t))
            {
                let n = out.entry(name.clone()).or_default();
                match on {
                    true => n.0 += 1,
                    false => n.1 += 1,
                }
            }
        }
    }
    Ok(out)
}

fn tags(cx: &mut Ctx) -> R {
    for t in turned(cx)? {
        let new = used(&t.new)?;
        for (name, (cells, facets)) in used(&t.old)? {
            let (c, f) = new.get(&name).copied().unwrap_or_default();
            ensure((cells == 0 || c > 0) && (facets == 0 || f > 0), || {
                format!(
                    "{}: {name} was on {cells} cells and {facets} facets, now on {c} and {f}",
                    t.name
                )
            })?;
        }
    }
    Ok(())
}

fn hanging(cx: &mut Ctx) -> R {
    let makes = cx.can("makes_hanging");
    for t in turned(cx)? {
        ensure(makes || !t.new.has_hanging_faces(), || {
            format!(
                "{}: hanging faces, but makes_hanging is not declared",
                t.name
            )
        })?;
        matching(&Geo::new(&t.new)?)?;
    }
    Ok(())
}

fn volume(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-12, 1e-10);
    for t in turned(cx)? {
        let (a, b) = (Geo::new(&t.old)?, Geo::new(&t.new)?);
        let want = a.measure()?;
        within((b.measure()? - want).abs() / want, tol, || {
            format!("{}: the measure of the domain", t.name)
        })?;
        let Some(m) = &t.map else { continue };
        let (coarse, fine) = match m.kind {
            CellMapKind::Refine => (&a, &b),
            CellMapKind::Coarsen => (&b, &a),
        };
        let mut sums = vec![0.0; coarse.cells.len()];
        for (c, &p) in fine.cells.iter().zip(&m.parent) {
            if let Some(s) = sums.get_mut(p as usize) {
                *s += fine.cell_measure(c)?.0;
            }
        }
        for (i, (c, s)) in coarse.cells.iter().zip(&sums).enumerate() {
            let want = coarse.cell_measure(c)?.0;
            within((s - want).abs() / want, tol.max(1e-10), || {
                format!("{}: the children of cell {i} against the cell", t.name)
            })?;
        }
    }
    Ok(())
}

/// The corners of every cell as numbers that can be sorted.
fn corners(g: &Geo) -> Vec<Vec<[u64; 3]>> {
    let mut v: Vec<Vec<[u64; 3]>> = g
        .cells
        .iter()
        .map(|c| {
            let p = c
                .nodes
                .iter()
                .map(|&n| g.points[n as usize].map(f64::to_bits));
            let mut p: Vec<_> = p.collect();
            p.sort_unstable();
            p
        })
        .collect();
    v.sort();
    v
}

fn reorder(cx: &mut Ctx) -> R {
    for t in turned(cx)? {
        let (a, b) = (Geo::new(&t.old)?, Geo::new(&t.new)?);
        ensure(
            a.points.len() == b.points.len() && corners(&a) == corners(&b),
            || {
                format!(
                    "{}: the cells are not the old ones in another order",
                    t.name
                )
            },
        )?;
    }
    Ok(())
}

fn partition(cx: &mut Ctx) -> R {
    for t in turned(cx)? {
        let Some(p) = t.object.get("partition") else {
            return contract(format!("{}: the new mesh has no array partition", t.name));
        };
        let p: Vec<i32> = p.to_vec()?;
        ensure(
            p.len() == t.new.num_cells() && p.iter().all(|x| *x >= 0),
            || {
                format!(
                    "{}: partition must have a part (0, 1, ...) per cell",
                    t.name
                )
            },
        )?;
    }
    Ok(())
}

/// Linear elements on every block.
pub(super) fn lagrange(mesh: &Mesh, order: u8, block: usize) -> R<BlockElements> {
    let one = |b: &fem_mesh::CellBlock| match b.refcell() {
        Some(c) => {
            let l = Lagrange::on(c.clone(), order)?.blocked(block);
            Ok(Arc::new(l) as Arc<dyn Element>)
        }
        None => contract("a polygon without an element"),
    };
    mesh.blocks().iter().map(one).collect()
}

/// Moves values between spaces along a map.
fn moved(
    rig: &Rig,
    from: &Arc<fem_space::FunctionSpace>,
    to: &Arc<fem_space::FunctionSpace>,
    u: Vec<f64>,
    map: CellMap,
) -> R<Vec<f64>> {
    let (from, to) = (from.clone(), to.clone());
    rig.par(move |ctx| {
        to.transfer_mapped(ctx, &from, &u, &map)
            .map_err(|e| fem_schema::ErrorObject::new(e.code(), e.to_string()))
    })
}

fn field(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-10, 1e-8);
    let all = turned(cx)?;
    let params = cx.cases[0].params.clone();
    let rig = cx.rig(&params)?;
    let mut seen = 0;
    for t in &all {
        // Points of a new curved cell are not on the old one.
        let (m, ..) = map(t)?;
        if !straight(&t.old) || t.new.has_hanging_faces() {
            continue;
        }
        let build = |mesh: &Arc<Mesh>| {
            space(
                &rig,
                mesh,
                lagrange(mesh, 1, 1)?,
                Arc::new(DefaultSpace::default()),
            )
        };
        let (coarse, fine) = match m.kind {
            CellMapKind::Refine => (build(&t.old)?, build(&t.new)?),
            CellMapKind::Coarsen => (build(&t.new)?, build(&t.old)?),
        };
        let u = numbers(coarse.num_dofs());
        let with = |kind| CellMap {
            kind,
            parent: m.parent.clone(),
        };
        let v = moved(&rig, &coarse, &fine, u.clone(), with(CellMapKind::Refine))?;
        let back = moved(&rig, &fine, &coarse, v, with(CellMapKind::Coarsen))?;
        within(difference(&back, &u), tol, || {
            format!("{}: a field moved to the finer cells and back", t.name)
        })?;
        seen += 1;
    }
    match seen {
        0 => skip("no mesh with straight cells and no hanging faces came back"),
        _ => Ok(()),
    }
}
