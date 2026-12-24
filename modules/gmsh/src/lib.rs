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
//! dimension lower become facet tags; both keep their names. Node numbers
//! stay in Gmsh's order, which the kernel converts (D-017).

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

mod msh;

use std::collections::{BTreeMap, HashMap};

use fem_mesh::{OrderingTable, RefCellRegistry};
use fem_module_rt::{Cx, ErrorObject, Module, Out, Reply, Res, Stop, codes, fail};
use fem_units::Unit;
use msh::Msh;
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

/// Turns the file into a `Mesh`; `warn` hears about what was simplified.
fn build(m: &Msh, unit: &str, warn: &mut dyn FnMut(String), stop: Stop<'_>) -> Res<Out> {
    let types = types();
    let dim = m.blocks.iter().map(|b| b.dim).max().unwrap_or(0);
    if dim < 1 {
        return Err(geometry("the file has no cells"));
    }
    // Physical numbers repeat between dimensions, tags must not.
    let mut ids: BTreeMap<(i32, i32), i32> = BTreeMap::new();
    let mut names = serde_json::Map::new();
    for d in [dim - 1, dim] {
        let groups = m.groups.iter().filter(|(k, _)| k.0 == d);
        let mut all: Vec<i32> = groups.flat_map(|(_, g)| g.clone()).collect();
        all.sort_unstable();
        all.dedup();
        for g in all {
            let id = ids.len() as i32 + 1;
            ids.insert((d, g), id);
            let name = m.names.get(&(d, g)).cloned();
            let name = name.unwrap_or_else(|| match d == dim {
                true => format!("cells_{g}"),
                false => format!("facets_{g}"),
            });
            names.insert(id.to_string(), json!(name));
        }
    }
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
            warn(format!(
                "entity {} of dimension {} is in {} physical groups; only the first one counts",
                b.entity,
                b.dim,
                groups.len()
            ));
        }
        let tag = groups.first().map_or(0, |g| ids[&(b.dim, *g)]);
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
    // Coordinates that are 0 everywhere do not count.
    let used = |a: usize| points.iter().skip(a).step_by(3).any(|x| *x != 0.0);
    let gdim = dim.max((0..3).rev().find(|a| used(*a)).map_or(1, |a| a as i32 + 1));
    let list = |b: &BTreeMap<i32, Block>| -> Vec<Value> {
        b.keys()
            .map(|t| json!({"cell_type": types[t].0, "order": types[t].1}))
            .collect()
    };
    let meta = json!({
        "dim": dim, "gdim": gdim, "node_ordering": "gmsh",
        "cell_blocks": list(&blocks[0]), "facet_blocks": list(&blocks[1]), "tag_names": names,
    });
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
        if !["generate", "count"].contains(&operation) {
            return Err(fem_module_rt::no_operation(operation));
        }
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
        let unit = g["unit"].as_str().unwrap_or("1");
        unit.parse::<Unit>()
            .map_err(|e| geometry(format!("[geometry] unit {unit:?}: {e}")))?;
        let wrong = |e: String| geometry(format!("{file}: {e}"));
        let data = std::fs::read(file).map_err(|e| wrong(e.to_string()))?;
        let types = types();
        let stop = cx.stop();
        let nodes_of = |t| types.get(&t).map(|t| t.2);
        let m = msh::parse(&data, operation == "count", &nodes_of, &|| {
            stop.check().is_err()
        });
        stop.check()?;
        let m = m.map_err(wrong)?;
        if operation == "count" {
            return Ok(Reply::new().value("count", count(&m)));
        }
        let out = build(&m, unit, &mut |w| cx.warn(&w), stop)?;
        Ok(Reply::new().output("mesh", out))
    }
}

fem_module_rt::export_module!(Gmsh);

#[cfg(test)]
mod tests {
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
        let file = dir.join(format!("{:p}-{cancelled}.msh", data));
        std::fs::write(&file, data).unwrap();
        let mut g = geometry;
        g["files"] = json!([file]);
        let mut m = Loaded::<Gmsh>::new(json!({})).unwrap();
        m.cancelled = cancelled;
        let op = match g["count"].take() == true {
            true => "count",
            false => "generate",
        };
        g.as_object_mut().unwrap().remove("count");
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
            assert_eq!(
                meta["tag_names"],
                json!({"1": "left", "2": "right side", "3": "plate"})
            );
            assert_eq!(m.unit("points"), Some("mm"));
            assert_eq!(m.shape("points").unwrap(), [4, 3]);
            assert_eq!(m.i32("blocks/0/connectivity").unwrap(), [0, 1, 2, 0, 2, 3]);
            assert_eq!(m.i32("blocks/0/cell_tags").unwrap(), [3, 3]);
            // The untagged bottom side is left out.
            assert_eq!(m.i32("facets/0/connectivity").unwrap(), [3, 0, 1, 2]);
            assert_eq!(m.i32("facets/0/tags").unwrap(), [1, 2]);
        }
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
