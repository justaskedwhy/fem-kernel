//! `fem.ref.gmsh`: meshes from Gmsh files.
//!
//! ```toml
//! [geometry]
//! files = ["wing.msh"]
//! unit = "m"
//!
//! [mesher]
//! use = "fem.ref.gmsh@^1"
//! ```
//!
//! Physical groups of the highest dimension become cell tags, those one
//! dimension lower become facet tags; both keep their names and their
//! numbers, so `ds(7)` is over the physical curve 7. Node numbers
//! stay in Gmsh's order, which the kernel converts (D-017).

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

mod msh;

use std::collections::{BTreeMap, HashMap};

use fem_mesh::{OrderingTable, RefCellRegistry};
use fem_module_rt::{Cx, ErrorCode, ErrorObject, Module, Out, Reply, Res, Stop, codes, fail};
use fem_units::Unit;
use msh::{Msh, Need};
use serde_json::{Value, json};

/// The module.
#[derive(Debug, Default)]
pub struct Gmsh;

fn geometry(msg: impl Into<String>) -> ErrorObject {
    fail(codes::MESHER_GEOMETRY_INVALID, msg)
}

/// Gmsh element type -> kernel cell, order, nodes.
fn types() -> BTreeMap<i32, (String, u8, usize)> {
    let reg = RefCellRegistry::builtin();
    let table = OrderingTable::gmsh();
    let entry = |(name, ty): (&String, &u32)| {
        let (id, order, nodes) = reg.resolve(name).ok()?;
        // The number of nodes is part of the name above order 1.
        let cell = reg.get(id).name.clone();
        let cell = if order > 1 {
            format!("{cell}{nodes}")
        } else {
            cell
        };
        Some((*ty as i32, (cell, order, nodes)))
    };
    table.cell_types.iter().filter_map(entry).collect()
}

/// Blocks of one dimension, merged by element type.
#[derive(Default)]
struct Block {
    conn: Vec<i32>,
    tags: Vec<i32>,
}

/// The dimension of the cells. Once a model has a physical group, Gmsh saves
/// only what is in one: without a physical surface a file of a plate has
/// nothing but lines.
fn dimension(m: &Msh) -> Res<i32> {
    let dim = m.blocks.iter().map(|b| b.dim).max().unwrap_or(0);
    if dim >= 1 && dim >= m.top {
        return Ok(dim);
    }
    let (what, group) = match m.top {
        3 => ("volumes, but no cells in them", "Physical Volume"),
        2 => ("surfaces, but no cells on them", "Physical Surface"),
        1 => ("curves, but no cells on them", "Physical Curve"),
        _ => return Err(geometry("the file has no cells")),
    };
    let e = format!("the file has {what}");
    Err(geometry(e).with_hint(format!(
        "add a {group} with all that is to be meshed, and mesh in {}D: once there is a physical group, Gmsh saves only what is in one",
        m.top
    )))
}

/// Names by tag, of the cells and of the facets. A tag has the number of its
/// physical group, which repeats between dimensions.
type Tags = [serde_json::Map<String, Value>; 2];

/// The tags of cells of dimension `dim` and of their facets.
fn tags(m: &Msh, dim: i32) -> Tags {
    [dim, dim - 1].map(|d| {
        let mut names = serde_json::Map::new();
        let groups = m.groups.iter().filter(|(k, _)| k.0 == d);
        let mut all: Vec<i32> = groups.flat_map(|(_, g)| g.clone()).collect();
        all.sort_unstable();
        all.dedup();
        for g in all {
            let name = m.names.get(&(d, g)).cloned();
            let name = name.unwrap_or_else(|| match d == dim {
                true => format!("cells_{g}"),
                false => format!("facets_{g}"),
            });
            names.insert(g.to_string(), json!(name));
        }
        names
    })
}

/// `check`: what the mesh will have, from the file without its elements'
/// nodes.
fn preview(m: &Msh, dim: i32, unit: &str) -> Value {
    let types = types();
    let mut names = tags(m, dim);
    let mut on = [serde_json::Map::new(), serde_json::Map::new()];
    let mut cells: Vec<&str> = Vec::new();
    let mut sizes = [BTreeMap::new(), BTreeMap::new()];
    let at: HashMap<u64, [f64; 3]> = m.nodes.iter().copied().collect();
    for b in m.blocks.iter().filter(|b| b.count > 0) {
        let k = dim - b.dim;
        if k == 0 {
            cells.push(&types[&b.ty].0);
        }
        let first = m.groups.get(&(b.dim, b.entity)).and_then(|g| g.first());
        let (Some(g), 0..=1) = (first, k) else {
            continue;
        };
        // The vertices come first, round the facet.
        let (name, _, nodes) = &types[&b.ty];
        let corners = match name.trim_end_matches(|c: char| c.is_ascii_digit()) {
            "point" => 1,
            "line" => 2,
            "tri" => 3,
            _ => 4,
        };
        let one = |n: &[u64]| {
            let p: Vec<_> = n[..corners]
                .iter()
                .filter_map(|n| at.get(n).copied())
                .collect();
            fem_mesh::flat_size(&p, false)
        };
        let e: &mut (usize, f64) = sizes[k as usize].entry(*g).or_default();
        *e = (
            e.0 + b.count,
            e.1 + b.nodes.chunks_exact(*nodes).map(one).sum::<f64>(),
        );
        let id = g.to_string();
        if let Some(name) = names[k as usize].remove(&id) {
            on[k as usize].insert(id, name);
        }
    }
    cells.sort_unstable();
    cells.dedup();
    let mut bounds = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
    for (_, x) in &m.nodes {
        for a in 0..3 {
            bounds[0][a] = bounds[0][a].min(x[a]);
            bounds[1][a] = bounds[1][a].max(x[a]);
        }
    }
    let [cell, facet] = on;
    // Only the name counts of a group that nothing is in.
    let [mut unused, facets] = names;
    for (id, name) in facets {
        match unused.contains_key(&id) {
            true => unused.insert(format!("facets {id}"), name),
            false => unused.insert(id, name),
        };
    }
    // Named groups of what the kernel does not read, such as a corner.
    let below = |k: &(i32, i32)| k.0 < dim - 1 && k.0 >= 0;
    let smaller: serde_json::Map<String, Value> = (m.names.iter().filter(|(k, _)| below(k)))
        .map(|(k, name)| (name.clone(), json!(["point", "curve"][k.0.min(1) as usize])))
        .collect();
    let [of_cells, of_facets] = sizes;
    // The nodes of the cells were not read.
    let of_cells = of_cells
        .into_iter()
        .map(|(g, s)| (g, json!({"count": s.0})));
    let of_facets = of_facets.into_iter();
    let of_facets = of_facets.map(|(g, s)| (g, json!({"count": s.0, "size": s.1})));
    let tag_sizes = json!({
        "cells": of_cells.collect::<BTreeMap<_, _>>(),
        "facets": of_facets.collect::<BTreeMap<_, _>>(),
    });
    let mut out = json!({
        "dim": dim, "length_unit": unit, "cell_types": cells, "tag_sizes": tag_sizes,
        "tags": {"cells": cell, "facets": facet, "unused": unused, "smaller": smaller},
    });
    if !m.nodes.is_empty() {
        out["bounds"] = json!(bounds);
        // A point out of the plane may belong to no cell.
        let size = (0..3)
            .map(|a| bounds[1][a] - bounds[0][a])
            .fold(0.0, f64::max);
        let zero = |a: usize| bounds.iter().all(|b| b[a].abs() <= FLAT * size);
        if (dim as usize..3).all(zero) {
            out["gdim"] = json!(dim);
        }
    }
    out
}

/// Turns the file into a `Mesh`; `warn` hears about what was simplified.
fn build(m: &Msh, unit: &str, warn: &mut dyn FnMut(ErrorCode, String), stop: Stop<'_>) -> Res<Out> {
    let types = types();
    let dim = dimension(m)?;
    let names = tags(m, dim);
    let file_index: HashMap<u64, usize> =
        m.nodes.iter().enumerate().map(|(i, n)| (n.0, i)).collect();
    if file_index.len() != m.nodes.len() {
        return Err(geometry("two nodes have the same number"));
    }
    // Only the nodes of cells: files also hold construction points.
    let mut used = vec![false; m.nodes.len()];
    for b in m.blocks.iter().filter(|b| b.dim == dim) {
        for (i, n) in b.nodes.iter().enumerate() {
            stop.at(i)?;
            let i = file_index.get(n).ok_or_else(|| {
                geometry(format!("a cell uses node {n}, which is not in the file"))
            })?;
            used[*i] = true;
        }
    }
    let mut new = vec![-1i32; m.nodes.len()];
    let mut points: Vec<f64> = Vec::new();
    for (i, u) in used.iter().enumerate() {
        if *u {
            new[i] = (points.len() / 3) as i32;
            points.extend(m.nodes[i].1);
        }
    }
    let mut blocks: [BTreeMap<i32, Block>; 2] = Default::default();
    let mut shared: BTreeMap<&[i32], Vec<(i32, i32)>> = BTreeMap::new();
    for b in &m.blocks {
        if b.dim < dim - 1 {
            continue;
        }
        let groups = m.groups.get(&(b.dim, b.entity));
        let groups = groups.map(Vec::as_slice).unwrap_or_default();
        if b.dim < dim && groups.is_empty() {
            continue;
        }
        if groups.len() > 1 {
            let all = shared.entry(groups).or_default();
            if !all.contains(&(b.dim, b.entity)) {
                all.push((b.dim, b.entity));
            }
        }
        let tag = groups.first().copied().unwrap_or(0);
        let to = blocks[(dim - b.dim) as usize].entry(b.ty).or_default();
        let mut conn = Vec::with_capacity(b.nodes.len());
        for (i, n) in b.nodes.iter().enumerate() {
            stop.at(i)?;
            match file_index.get(n).map(|&i| new[i]) {
                Some(i) if i >= 0 => conn.push(i),
                _ => {
                    return Err(geometry(format!(
                        "node {n} of a tagged facet is in no cell"
                    )));
                }
            }
        }
        to.tags
            .resize(to.tags.len() + b.nodes.len() / types[&b.ty].2, tag);
        to.conn.extend(conn);
    }
    for (groups, entities) in shared {
        let d = entities[0].0;
        let name = |g: &i32| {
            let name = &names[(dim - d) as usize][&g.to_string()];
            format!("{name} (group {g})")
        };
        let all: Vec<String> = groups.iter().map(name).collect();
        let list: Vec<String> = entities.iter().map(|e| e.1.to_string()).collect();
        let kind = ["point", "curve", "surface", "volume"][d.clamp(0, 3) as usize];
        let m = format!(
            "{kind} {} is in {} physical groups: {}. Only {} counts there; the others do not reach it",
            list.join(", "),
            groups.len(),
            all.join(" and "),
            all[0]
        );
        warn(TWO_GROUPS, m);
    }
    if let Some((n, at)) = twice(&points) {
        warn(
            APART,
            format!(
                "{n} point(s) lie on another point, the first at {at:?}; the parts that touch there share no nodes, so nothing passes from one to the other. In Gmsh, join them with `Coherence;` or BooleanFragments before meshing, unless this is a crack"
            ),
        );
    }
    let left_out: Vec<i32> = (m.entities.iter().filter(|e| e.0 == dim))
        .filter(|e| {
            !m.blocks
                .iter()
                .any(|b| (b.dim, b.entity) == **e && b.count > 0)
        })
        .map(|e| e.1)
        .collect();
    if !left_out.is_empty() {
        let grouped = left_out.iter().any(|e| m.groups.contains_key(&(dim, *e)));
        let kind = ["point", "curve", "surface", "volume"][dim.clamp(0, 3) as usize];
        let (s, is, has) = match left_out.len() {
            1 => ("", "is", "has"),
            _ => ("s", "are", "have"),
        };
        let list: Vec<String> = left_out.iter().map(i32::to_string).collect();
        let why = match grouped || m.groups.is_empty() {
            true => format!("{has} no cells"),
            false => format!("{is} in no physical group and {has} no cells"),
        };
        warn(
            NO_CELLS,
            format!(
                "{kind}{s} {} {why}: the mesh is only a part of the model. Once a file has a physical group, Gmsh saves only what is in one; add the {kind}{s} to a Physical {}",
                list.join(", "),
                ["Point", "Curve", "Surface", "Volume"][dim.clamp(0, 3) as usize],
            ),
        );
    }
    // Coordinates that are 0 everywhere do not count, nor what rounding
    // leaves of a 0.
    let range = |a: usize| {
        let x = points.iter().skip(a).step_by(3);
        x.fold((f64::INFINITY, f64::NEG_INFINITY), |r, x| {
            (r.0.min(*x), r.1.max(*x))
        })
    };
    let ranges = [0, 1, 2].map(range);
    let size = ranges.iter().map(|r| r.1 - r.0).fold(0.0, f64::max);
    for a in dim as usize..3 {
        let (lo, hi) = ranges[a];
        if lo.abs().max(hi.abs()) <= FLAT * size {
            points.iter_mut().skip(a).step_by(3).for_each(|x| *x = 0.0);
        } else if hi - lo <= FLAT * size {
            let axis = ["x", "y", "z"][a];
            warn(
                OFF_PLANE,
                format!(
                    "all points have {axis} = {lo}, so this is a mesh of {dim}D cells in space, where a vector has {} components; move it to {axis} = 0 for a {dim}D problem",
                    a + 1
                ),
            );
        }
    }
    let used = |a: usize| points.iter().skip(a).step_by(3).any(|x| *x != 0.0);
    let gdim = dim.max((0..3).rev().find(|a| used(*a)).map_or(1, |a| a as i32 + 1));
    let list = |b: &BTreeMap<i32, Block>| -> Vec<Value> {
        b.keys()
            .map(|t| json!({"cell_type": types[t].0, "order": types[t].1}))
            .collect()
    };
    // Facets whose number cells have too, with another name.
    let [mut names, mut facet_names] = names;
    facet_names.retain(|id, name| {
        let new = !names.contains_key(id);
        if new {
            names.insert(id.clone(), name.clone());
        }
        !new && names[id] != *name
    });
    let mut meta = json!({
        "dim": dim, "gdim": gdim, "node_ordering": "gmsh",
        "cell_blocks": list(&blocks[0]), "facet_blocks": list(&blocks[1]), "tag_names": names,
    });
    if !facet_names.is_empty() {
        meta["facet_tag_names"] = json!(facet_names);
    }
    let mut out = Out::new("Mesh", meta).f64("points", &[points.len() / 3, 3], Some(unit), points);
    let [cells, facets] = blocks;
    for (kind, tags, list) in [("blocks", "cell_tags", cells), ("facets", "tags", facets)] {
        for (i, (ty, b)) in list.into_iter().enumerate() {
            let shape = [b.tags.len(), types[&ty].2];
            out = out
                .i32(&format!("{kind}/{i}/connectivity"), &shape, b.conn)
                .i32(&format!("{kind}/{i}/{tags}"), &shape[..1], b.tags);
        }
    }
    Ok(out)
}

/// An entity in more than one physical group.
const TWO_GROUPS: ErrorCode = ErrorCode("fem.ref.gmsh.two_groups");
/// Parts that touch without common nodes.
const APART: ErrorCode = ErrorCode("fem.ref.gmsh.apart");
/// A part of the model without cells.
const NO_CELLS: ErrorCode = ErrorCode("fem.ref.gmsh.no_cells");
/// A flat mesh beside the plane.
const OFF_PLANE: ErrorCode = ErrorCode("fem.ref.gmsh.off_plane");
/// A coordinate smaller than this part of the mesh is 0.
const FLAT: f64 = 1e-12;

/// How many points lie on an earlier one, and where the first of them is.
fn twice(points: &[f64]) -> Option<(usize, [f64; 3])> {
    let mut all: Vec<[f64; 3]> = points.chunks_exact(3).map(|x| [x[0], x[1], x[2]]).collect();
    let size = points.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-12 * size;
    all.sort_by(|a, b| {
        let by = |k: usize| a[k].total_cmp(&b[k]);
        by(0).then(by(1)).then(by(2))
    });
    let mut found = all
        .windows(2)
        .filter(|w| (0..3).all(|k| near(w[0][k], w[1][k])));
    let first = found.next()?[1];
    Some((1 + found.count(), first))
}

/// `count`: the cells of the highest dimension by type, and the nodes.
fn count(m: &Msh) -> Value {
    let types = types();
    let dim = m.blocks.iter().map(|b| b.dim).max().unwrap_or(0);
    let mut cells: BTreeMap<&str, usize> = BTreeMap::new();
    for b in m.blocks.iter().filter(|b| b.dim == dim) {
        *cells.entry(&types[&b.ty].0).or_default() += b.count;
    }
    json!({"cells": cells, "nodes": m.num_nodes})
}

impl Module for Gmsh {
    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        match operation {
            "generate" => self.read(cx, Need::All),
            "count" => self.read(cx, Need::Counts),
            "check" => self.read(cx, Need::Nodes).or_else(|e| {
                if e.code.as_str() == codes::RUNTIME_CANCELLED.as_str() {
                    return Err(e);
                }
                let p = json!({"at": "geometry.files", "message": e.message, "hint": e.hint});
                Ok(Reply::new().value("problems", json!([p])))
            }),
            _ => Err(fem_module_rt::no_operation(operation)),
        }
    }
}

impl Gmsh {
    fn read(&mut self, cx: &mut Cx<'_>, need: Need) -> Res<Reply> {
        let g = cx.param("geometry");
        for k in g.as_object().into_iter().flatten().map(|e| e.0) {
            if !["files", "unit"].contains(&k.as_str()) {
                return Err(geometry(format!(
                    "[geometry] {k}: unknown key; gmsh reads files and unit"
                )));
            }
        }
        let files = g["files"].as_array().map(Vec::as_slice).unwrap_or_default();
        let [Value::String(file)] = files else {
            return Err(geometry(
                "[geometry] files: name one mesh file, such as files = [\"part.msh\"]",
            ));
        };
        // Metres, unless the problem has no units.
        let own = match cx.param("length_unit").as_str() {
            Some("1") => "1",
            _ => "m",
        };
        let unit = g["unit"].as_str().unwrap_or(own);
        unit.parse::<Unit>()
            .map_err(|e| geometry(format!("[geometry] unit {unit:?}: {e}")))?;
        let wrong = |e: String| geometry(format!("{file}: {e}"));
        let data = std::fs::read(file).map_err(|e| wrong(e.to_string()))?;
        let types = types();
        let stop = cx.stop();
        let nodes_of = |t| types.get(&t).map(|t| t.2);
        let m = msh::parse(&data, need, &nodes_of, &|| stop.check().is_err());
        stop.check()?;
        let m = m.map_err(wrong)?;
        match need {
            Need::Counts => return Ok(Reply::new().value("count", count(&m))),
            Need::Nodes => {
                let mesh = preview(&m, dimension(&m)?, unit);
                return Ok(Reply::new()
                    .value("problems", json!([]))
                    .value("mesh", mesh));
            }
            Need::All => {}
        }
        let mut said = Vec::new();
        let out = build(&m, unit, &mut |c, w| said.push((c, w)), stop)?;
        let reply = Reply::new().output("mesh", out);
        let all = said.into_iter();
        Ok(all.fold(reply, |r, (code, w)| r.warning(code, w)))
    }
}

fem_module_rt::export_module!(Gmsh);

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use fem_module_rt::testing::{Answer, Loaded};

    /// Two triangles of the unit square and its left and right sides. Node
    /// 9 belongs to no cell; the square's group has the number of `left`.
    const SQUARE: &str = r#"$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
3
1 1 "left"
1 2 "right side"
2 1 "plate"
$EndPhysicalNames
$Entities
0 3 1 0
1 0 0 0 0 1 0 1 1 0
2 1 0 0 1 1 0 1 2 0
3 0 0 0 1 0 0 0 0
1 0 0 0 1 1 0 1 1 0
$EndEntities
$Nodes
2 5 1 9
0 1 0 1
9
0.5 0.5 0
2 1 0 4
1
2
3
4
0 0 0
1 0 0
1 1 0
0 1 0
$EndNodes
$Comments
nothing $Nodes here
$EndComments
$Elements
4 5 1 5
1 1 1 1
1 4 1
1 2 1 1
2 2 3
1 3 1 1
3 1 2
2 1 2 2
4 1 2 3
5 1 3 4
$EndElements
"#;

    /// The same file in binary.
    fn binary() -> Vec<u8> {
        let mut out = b"$MeshFormat\n4.1 1 8\n".to_vec();
        out.extend(1i32.to_le_bytes());
        out.extend(b"\n$EndMeshFormat\n");
        let names = SQUARE.find("$PhysicalNames").unwrap()..SQUARE.find("$Entities").unwrap();
        out.extend(SQUARE[names].bytes());
        // i = int, s = size_t, d = double.
        let mut put = |name: &str, kinds: &str| {
            let (a, b) = (format!("${name}\n"), format!("$End{name}"));
            let body = SQUARE.split_once(&a).unwrap().1.split_once(&b).unwrap().0;
            out.extend(a.bytes());
            for (w, k) in body.split_whitespace().zip(kinds.chars()) {
                match k {
                    'i' => out.extend(w.parse::<i32>().unwrap().to_le_bytes()),
                    's' => out.extend(w.parse::<u64>().unwrap().to_le_bytes()),
                    _ => out.extend(w.parse::<f64>().unwrap().to_le_bytes()),
                }
            }
            assert_eq!(body.split_whitespace().count(), kinds.len());
            out.extend(format!("\n{b}\n").bytes());
        };
        let e = "iddddddsis";
        put("Entities", &format!("ssss{e}{e}iddddddss{e}"));
        put("Nodes", "ssssiiissdddiiisssssdddddddddddd");
        let line = "iiissss";
        put("Elements", &format!("ssss{line}{line}{line}iiisssssssss"));
        out
    }

    fn read(data: &[u8], geometry: Value) -> Res<Answer> {
        read_with(data, geometry, false)
    }

    fn read_with(data: &[u8], geometry: Value, cancelled: bool) -> Res<Answer> {
        let dir = std::env::temp_dir().join(format!("fem-gmsh-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Tests run side by side, some on the same text.
        static FILES: AtomicU32 = AtomicU32::new(0);
        let n = FILES.fetch_add(1, Ordering::Relaxed);
        let file = dir.join(format!("{n}.msh"));
        std::fs::write(&file, data).unwrap();
        let mut g = geometry;
        g["files"] = json!([file]);
        let mut m = Loaded::<Gmsh>::new(json!({})).unwrap();
        m.cancelled = cancelled;
        let g_ = g.as_object_mut().unwrap();
        let op = ["count", "check"]
            .into_iter()
            .find(|o| g_.remove(*o).is_some());
        let op = op.unwrap_or("generate");
        let r = m.run(op, json!({ "geometry": g }), vec![]);
        std::fs::remove_file(&file).unwrap();
        r
    }

    #[test]
    fn a_file_is_counted_without_reading_the_mesh() {
        for data in [SQUARE.as_bytes().to_vec(), binary()] {
            let r = read(&data, json!({"count": true})).unwrap();
            let want = json!({"cells": {"tri": 2}, "nodes": 5});
            assert_eq!(r.json["count"], want);
        }
        let cut = &SQUARE[..SQUARE.len() - 30];
        assert!(read(cut.as_bytes(), json!({"count": true})).is_err());
    }

    #[test]
    fn text_and_binary_files_give_the_same_mesh() {
        for data in [SQUARE.as_bytes().to_vec(), binary()] {
            let r = read(&data, json!({"unit": "mm"})).unwrap();
            let m = r.output("mesh");
            let meta = m.meta();
            assert_eq!((&meta["dim"], &meta["gdim"]), (&json!(2), &json!(2)));
            assert_eq!(meta["node_ordering"], "gmsh");
            assert_eq!(meta["tag_names"], json!({"1": "plate", "2": "right side"}));
            assert_eq!(meta["facet_tag_names"], json!({"1": "left"}));
            assert_eq!(m.unit("points"), Some("mm"));
            assert_eq!(m.shape("points").unwrap(), [4, 3]);
            assert_eq!(m.i32("blocks/0/connectivity").unwrap(), [0, 1, 2, 0, 2, 3]);
            assert_eq!(m.i32("blocks/0/cell_tags").unwrap(), [1, 1]);
            // The untagged bottom side is left out.
            assert_eq!(m.i32("facets/0/connectivity").unwrap(), [3, 0, 1, 2]);
            assert_eq!(m.i32("facets/0/tags").unwrap(), [1, 2]);
        }
    }

    /// `text` in format 4.2: every curve and surface ends with a list of
    /// embedded entities, pairs of a dimension and a number.
    fn as_42(text: &str) -> String {
        let text = text.replace("4.1 0 8", "4.2 0 8");
        let (a, rest) = text.split_once("0 3 1 0\n").unwrap();
        let (b, c) = rest.split_once("$EndEntities").unwrap();
        let mut lines: Vec<String> = b.lines().map(|l| format!("{l} 0")).collect();
        *lines.last_mut().unwrap() = b.lines().last().unwrap().to_string() + " 2 0 9 1 7";
        format!("{a}0 3 1 0\n{}\n$EndEntities{c}", lines.join("\n"))
    }

    #[test]
    fn format_42_gives_the_same_mesh() {
        let (a, b) = (SQUARE.to_string(), as_42(SQUARE));
        let of = |t: &str| {
            let r = read(t.as_bytes(), json!({})).unwrap();
            let m = r.output("mesh");
            let facets = m.i32("facets/0/tags").unwrap().to_vec();
            let cells = m.i32("blocks/0/connectivity").unwrap().to_vec();
            (m.meta().clone(), facets, cells)
        };
        assert_eq!(of(&a), of(&b));
    }

    /// Files written by Gmsh 5.0, a rectangle with a disk in it.
    #[test]
    fn files_of_gmsh_5() {
        for file in ["plate42.msh", "plate42_binary.msh"] {
            let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/");
            let r = read(&std::fs::read(format!("{dir}{file}")).unwrap(), json!({}));
            let r = r.unwrap();
            let names = r.output("mesh").meta()["tag_names"].clone();
            assert_eq!(names, json!({"1": "a", "2": "all", "3": "c"}), "{file}");
        }
    }

    /// `ds(12)` in a problem file is over the physical curve 12.
    #[test]
    fn tags_are_the_numbers_of_the_physical_groups() {
        let t = SQUARE.replace("1 1 \"left\"", "1 12 \"left\"");
        let t = t.replace("2 1 \"plate\"", "2 40 \"plate\"");
        let t = t.replace("1 0 0 0 1 1 0 1 1 0\n$End", "1 0 0 0 1 1 0 1 40 0\n$End");
        let t = t.replace("1 0 0 0 0 1 0 1 1 0", "1 0 0 0 0 1 0 1 12 0");
        let r = read(t.as_bytes(), json!({})).unwrap();
        let m = r.output("mesh");
        let names = json!({"2": "right side", "12": "left", "40": "plate"});
        assert_eq!(m.meta()["tag_names"], names);
        assert_eq!(m.meta().get("facet_tag_names"), None);
        assert_eq!(m.i32("facets/0/tags").unwrap(), [12, 2]);
        assert_eq!(m.i32("blocks/0/cell_tags").unwrap(), [40, 40]);
        // The 3-node triangle has the name that the box mesher gives it.
        assert_eq!(m.meta()["cell_blocks"][0]["cell_type"], "tri");
    }

    /// Only one tag fits a cell: the user hears of the group that lost it.
    #[test]
    fn an_entity_in_two_groups_is_a_warning() {
        let two = SQUARE.replace("1 0 0 0 1 1 0 1 1 0\n$End", "1 0 0 0 1 1 0 2 1 7 0\n$End");
        let r = read(two.as_bytes(), json!({})).unwrap();
        let w = r.json["warnings"].as_array().unwrap();
        assert_eq!(w.len(), 1, "{w:?}");
        assert_eq!(w[0]["code"], "fem.ref.gmsh.two_groups");
        let m = w[0]["message"].as_str().unwrap();
        for part in [
            "surface 1",
            "\"plate\" (group 1)",
            "\"cells_7\" (group 7)",
            "Only \"plate\"",
        ] {
            assert!(m.contains(part), "{m}");
        }
        let r = read(SQUARE.as_bytes(), json!({})).unwrap();
        assert!(r.json.get("warnings").is_none());
    }

    #[test]
    fn a_check_tells_what_the_mesh_will_have() {
        for data in [SQUARE.as_bytes().to_vec(), binary()] {
            let r = read(&data, json!({"check": true, "unit": "mm"})).unwrap();
            assert_eq!(r.json["problems"], json!([]));
            let want = json!({
                "dim": 2, "gdim": 2, "length_unit": "mm", "cell_types": ["tri"],
                "tags": {"cells": {"1": "plate"},
                         "facets": {"1": "left", "2": "right side"}, "unused": {}, "smaller": {}},
                "tag_sizes": {"cells": {"1": {"count": 2}},
                              "facets": {"1": {"count": 1, "size": 1.0},
                                         "2": {"count": 1, "size": 1.0}}},
                "bounds": [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
            });
            assert_eq!(r.json["mesh"], want);
        }
        // The second group of the only surface has no cell.
        let two = SQUARE.replace("1 0 0 0 1 1 0 1 1 0\n$End", "1 0 0 0 1 1 0 2 1 7 0\n$End");
        let r = read(two.as_bytes(), json!({"check": true})).unwrap();
        assert_eq!(r.json["mesh"]["tags"]["unused"], json!({"7": "cells_7"}));
        let r = read(b"solid part", json!({"check": true})).unwrap();
        let p = &r.json["problems"][0];
        assert_eq!(p["at"], "geometry.files");
        assert!(p["message"].as_str().unwrap().contains("not a Gmsh file"));
    }

    #[test]
    fn a_plate_without_a_physical_surface_is_an_error() {
        let (head, tail) = SQUARE.split_once("2 1 2 2\n").unwrap();
        let tail = tail.split_once("5 1 3 4\n").unwrap().1;
        let lines = format!("{head}{tail}").replace("4 5 1 5\n", "3 3 1 3\n");
        let e = read(lines.as_bytes(), json!({})).unwrap_err();
        assert!(e.message.contains("no cells on them"), "{}", e.message);
        assert!(e.hint.unwrap().contains("Physical Surface"));
        let r = read(lines.as_bytes(), json!({"check": true})).unwrap();
        assert_eq!(r.json["problems"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn broken_files_are_errors() {
        let old = SQUARE.replace("4.1 0 8", "2.2 0 8");
        let cut = &SQUARE[..SQUARE.find("5 1 3 4").unwrap()];
        let huge = SQUARE.replace("2 1 2 2\n", "2 1 2 99999999999\n");
        let missing = SQUARE.replace("5 1 3 4", "5 1 3 77");
        let odd = SQUARE.replace("2 1 2 2\n", "2 1 999 2\n");
        for (text, why) in [
            (old.as_str(), "msh41"),
            (cut, "does not fit"),
            (&huge, "does not fit"),
            (&missing, "node 77"),
            (&odd, "type 999"),
            ("solid part", "not a Gmsh file"),
        ] {
            let e = read(text.as_bytes(), json!({})).unwrap_err();
            assert!(e.message.contains(why), "{}", e.message);
        }
        assert!(read(SQUARE.as_bytes(), json!({"units": "m"})).is_err());
    }

    #[test]
    fn a_cancelled_call_ends() {
        let e = read_with(SQUARE.as_bytes(), json!({}), true);
        assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
    }
}
