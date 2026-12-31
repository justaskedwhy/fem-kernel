//! `fem.ref.box_mesher`: structured meshes of squares, rectangles, cubes
//! and boxes from the problem file's `[geometry]` table.
//!
//! ```toml
//! [geometry]
//! shape = "rectangle"
//! size = ["1 m", "0.5 m"]
//! tags = { left = "x = 0", right = "x = 1 m" }
//!
//! [mesher]
//! use = "fem.ref.box_mesher@^1"
//! params = { cells = [64, 32], cell = "quad" }
//! ```
//!
//! Without `tags` the sides are called left, right, bottom, top, back and
//! front (x, y, z; low side first).

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

use fem_mesh::{CellTypeId, RefCellRegistry};
use fem_module_rt::{Cx, ErrorObject, Module, Out, Reply, Res, Stop, bad_param, codes, fail};
use fem_units::Unit;
use serde_json::{Map, Value, json};

const SIDES: [[&str; 2]; 3] = [["left", "right"], ["bottom", "top"], ["back", "front"]];

/// The module.
#[derive(Debug, Default)]
pub struct BoxMesher {
    params: Value,
}

fn geometry(msg: impl Into<String>) -> ErrorObject {
    fail(codes::MESHER_GEOMETRY_INVALID, msg)
}

/// A length: `"1 m"`, `{ value, units }` or a bare number.
fn length(v: &Value, what: &str) -> Res<(f64, Option<Unit>)> {
    let bad = |why: String| geometry(format!("[geometry] {what}: {why}"));
    let unit = |s: &str| {
        s.parse::<Unit>()
            .map_err(|e| bad(format!("unit {s:?}: {e}")))
    };
    match v {
        Value::Number(n) => Ok((n.as_f64().unwrap_or(f64::NAN), None)),
        Value::String(s) => {
            let s = s.trim();
            let (n, u) = s.split_once(char::is_whitespace).unwrap_or((s, ""));
            let x = n
                .parse()
                .map_err(|_| bad(format!("{s:?} is not a length such as \"1 m\"")))?;
            Ok((
                x,
                if u.is_empty() {
                    None
                } else {
                    Some(unit(u.trim())?)
                },
            ))
        }
        Value::Object(m) => {
            let x = m.get("value").and_then(Value::as_f64);
            let u = m.get("units").and_then(Value::as_str);
            match (x, u) {
                (Some(x), Some(u)) => Ok((x, Some(unit(u)?))),
                _ => Err(bad("needs value and units".into())),
            }
        }
        _ => Err(bad(format!("{v} is not a length"))),
    }
}

/// A box, its unit and the name of each side.
#[derive(Debug, Clone, PartialEq)]
struct Shape {
    dim: usize,
    origin: [f64; 3],
    size: [f64; 3],
    unit: Unit,
    /// Tag name of the low and high side of each axis.
    sides: [[Option<String>; 2]; 3],
}

impl Shape {
    fn read(g: &Map<String, Value>) -> Res<Shape> {
        for k in g.keys() {
            if !["shape", "size", "origin", "tags"].contains(&k.as_str()) {
                return Err(geometry(format!(
                    "[geometry] {k}: unknown key; box_mesher reads shape, size, origin and tags"
                )));
            }
        }
        let shape = g.get("shape").and_then(Value::as_str).unwrap_or_default();
        let dim = match shape {
            "square" | "rectangle" => 2,
            "cube" | "box" => 3,
            _ => {
                return Err(geometry(format!(
                    "[geometry] shape {shape:?}: box_mesher makes square, rectangle, cube and box"
                )));
            }
        };
        let mut units: Vec<Unit> = Vec::new();
        let mut read = |v: &Value, what: &str, zero_ok: bool| -> Res<f64> {
            let (mut x, u) = length(v, what)?;
            match u {
                // All lengths in the unit of the first one.
                Some(u) => match units.first().filter(|f| **f != u && f.dim == u.dim) {
                    Some(f) => {
                        let by = u.scale.div(f.scale);
                        x = by
                            .map_err(|e| geometry(format!("[geometry] {what}: {e}")))?
                            .apply(x);
                    }
                    None => units.push(u),
                },
                None if x == 0.0 && zero_ok => {}
                None => units.push(Unit::ONE),
            }
            if !x.is_finite() {
                return Err(geometry(format!("[geometry] {what} is not finite")));
            }
            Ok(x)
        };
        let equal = matches!(shape, "square" | "cube");
        let mut size = [1.0; 3];
        match g.get("size") {
            None if equal => units_default(&mut read)?,
            None => return Err(geometry(format!("[geometry] {shape} needs a size"))),
            Some(Value::Array(a)) => {
                if a.len() != dim {
                    return Err(geometry(format!(
                        "[geometry] size has {} entries, a {shape} needs {dim}",
                        a.len()
                    )));
                }
                for (i, v) in a.iter().enumerate() {
                    size[i] = read(v, &format!("size[{i}]"), false)?;
                }
                if equal && size[..dim].iter().any(|s| *s != size[0]) {
                    return Err(geometry(format!("[geometry] a {shape} has equal sides")));
                }
            }
            Some(v) if equal => size = [read(v, "size", false)?; 3],
            Some(_) => {
                return Err(geometry(format!(
                    "[geometry] size of a {shape} is a list of {dim} lengths"
                )));
            }
        }
        if size[..dim].iter().any(|s| *s <= 0.0) {
            return Err(geometry("[geometry] size must be positive"));
        }
        let mut origin = [0.0; 3];
        match g.get("origin") {
            None => {}
            Some(Value::Array(a)) if a.len() == dim => {
                for (i, v) in a.iter().enumerate() {
                    origin[i] = read(v, &format!("origin[{i}]"), true)?;
                }
            }
            Some(_) => {
                return Err(geometry(format!(
                    "[geometry] origin is a list of {dim} lengths"
                )));
            }
        }
        let mut sides: [[Option<String>; 2]; 3] = Default::default();
        match g.get("tags") {
            None => {
                for d in 0..dim {
                    sides[d] = SIDES[d].map(|s| Some(s.to_string()));
                }
            }
            Some(Value::Object(m)) => {
                for (name, v) in m {
                    let planes: Vec<&str> = match v {
                        Value::String(s) => vec![s],
                        Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
                        _ => vec![],
                    };
                    if planes.is_empty() {
                        return Err(geometry(format!(
                            "[geometry] tags.{name}: write a side such as \"x = 0\", or a list of them"
                        )));
                    }
                    for p in planes {
                        let what = format!("tags.{name}");
                        let (axis, at) = p.split_once('=').ok_or_else(|| {
                            geometry(format!(
                                "[geometry] {what}: {p:?} is not a side such as \"x = 0\""
                            ))
                        })?;
                        let d = ["x", "y", "z"][..dim]
                            .iter()
                            .position(|a| *a == axis.trim())
                            .ok_or_else(|| {
                                geometry(format!("[geometry] {what}: no axis {:?}", axis.trim()))
                            })?;
                        let x = read(&json!(at.trim()), &what, true)?;
                        let near = |y: f64| (x - y).abs() <= 1e-9 * size[d];
                        let side = if near(origin[d]) {
                            0
                        } else if near(origin[d] + size[d]) {
                            1
                        } else {
                            return Err(geometry(format!(
                                "[geometry] {what}: {p:?} is not a side of the {shape}"
                            )));
                        };
                        if let Some(o) = &sides[d][side] {
                            return Err(geometry(format!(
                                "[geometry] tags {o} and {name} name the same side {p:?}"
                            )));
                        }
                        sides[d][side] = Some(name.clone());
                    }
                }
            }
            Some(_) => return Err(geometry("[geometry] tags is a table of name = side")),
        }
        let unit = units.first().copied().unwrap_or(Unit::ONE);
        if let Some(u) = units.iter().find(|u| **u != unit) {
            return Err(geometry(format!(
                "[geometry] mixes the units {} and {}",
                unit.canonical(),
                u.canonical()
            )));
        }
        Ok(Shape {
            dim,
            origin,
            size,
            unit,
            sides,
        })
    }
}

impl Shape {
    /// The names of the sides; the tag of the first is 1.
    fn names(&self) -> Vec<&String> {
        let mut names: Vec<&String> = self.sides.iter().flatten().flatten().collect();
        names.sort();
        names.dedup();
        names
    }

    /// What `check` says of the mesh.
    fn preview(&self, cell: CellTypeId, cells: [usize; 3]) -> Value {
        // The facets of each name and their length or area.
        let mut sizes: Map<String, Value> = Map::new();
        for (k, name) in self.names().into_iter().enumerate() {
            let (mut count, mut size) = (0, 0.0);
            for (d, side) in self.sides.iter().enumerate() {
                let n = side.iter().filter(|s| s.as_ref() == Some(name)).count();
                let across = || (0..self.dim).filter(|a| *a != d);
                // Tetrahedra split each square into two triangles.
                let split = if cell == CellTypeId::TET { 2 } else { 1 };
                count += n * split * across().map(|a| cells[a]).product::<usize>();
                size += n as f64 * across().map(|a| self.size[a]).product::<f64>();
            }
            sizes.insert((k + 1).to_string(), json!({"count": count, "size": size}));
        }
        let tags = self.names().into_iter().enumerate();
        let tags: Map<String, Value> = tags.map(|(k, n)| ((k + 1).to_string(), json!(n))).collect();
        let end = |d: usize| {
            if d < self.dim {
                self.origin[d] + self.size[d]
            } else {
                0.0
            }
        };
        json!({
            "dim": self.dim, "gdim": self.dim, "length_unit": self.unit.canonical(),
            "cell_types": [RefCellRegistry::builtin().get(cell).name],
            "tags": {"cells": {}, "facets": tags, "unused": {}},
            "tag_sizes": {"facets": sizes},
            "bounds": [self.origin, [end(0), end(1), end(2)]],
        })
    }
}

/// A square or cube without size is the unit one, dimensionless.
fn units_default(read: &mut impl FnMut(&Value, &str, bool) -> Res<f64>) -> Res<()> {
    read(&json!(1.0), "size", false).map(|_| ())
}

/// Corners (as offsets 0 or 1) of the cells one grid box is split into.
fn split(cell: CellTypeId) -> Vec<Vec<[usize; 3]>> {
    let corner = |k: usize| [k & 1, (k >> 1) & 1, (k >> 2) & 1];
    match cell {
        CellTypeId::QUAD => vec![(0..4).map(corner).collect()],
        CellTypeId::HEX => vec![(0..8).map(corner).collect()],
        CellTypeId::TRI => vec![
            vec![[0, 0, 0], [1, 0, 0], [1, 1, 0]],
            vec![[0, 0, 0], [1, 1, 0], [0, 1, 0]],
        ],
        // Six tets around the main diagonal, one per order of the axes.
        _ => [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1],
            [0, 2, 1],
            [1, 0, 2],
            [2, 1, 0],
        ]
        .iter()
        .enumerate()
        .map(|(k, axes)| {
            let mut p = [0usize; 3];
            let mut v = vec![p];
            for &a in axes {
                p[a] = 1;
                v.push(p);
            }
            // The last three axis orders are odd: swap two corners so
            // every tet has a positive volume.
            if k >= 3 {
                v.swap(1, 2);
            }
            v
        })
        .collect(),
    }
}

/// Meshes `shape`; `cells` per axis, `order` 1 or 2.
fn mesh(
    shape: &Shape,
    cells: [usize; 3],
    cell: CellTypeId,
    order: usize,
    stop: Stop<'_>,
) -> Res<Out> {
    let dim = shape.dim;
    let reg = RefCellRegistry::builtin();
    let rc = reg.get(cell);
    let layout = rc.layout(order as u8).expect("orders 1 and 2 are built in");
    // Nodes sit on a grid with `order` steps per cell.
    let n: Vec<usize> = (0..3)
        .map(|d| if d < dim { order * cells[d] + 1 } else { 1 })
        .collect();
    let total = n.iter().product::<usize>();
    if total > i32::MAX as usize {
        return Err(geometry(format!(
            "{total} nodes are more than a mesh object can index"
        )));
    }
    let id = |p: [usize; 3]| (p[0] + n[0] * (p[1] + n[1] * p[2])) as i32;
    let mut points = Vec::with_capacity(3 * total);
    for k in 0..n[2] {
        for j in 0..n[1] {
            stop.check()?;
            for i in 0..n[0] {
                for (d, g) in [i, j, k].into_iter().enumerate() {
                    points.push(if d < dim {
                        shape.origin[d] + shape.size[d] * g as f64 / (n[d] - 1) as f64
                    } else {
                        0.0
                    });
                }
            }
        }
    }
    // Node offsets inside one grid box, for each cell of the split. The
    // reference map of these cells is affine (simplices) or the identity.
    let place = |corners: &[[usize; 3]], x: &[f64; 3], d: usize, simplex: bool| -> usize {
        let v = |i: usize| corners[i][d] as f64;
        let y = if simplex {
            v(0) + (1..corners.len())
                .map(|i| x[i - 1] * (v(i) - v(0)))
                .sum::<f64>()
        } else {
            x[d]
        };
        (y * order as f64).round() as usize
    };
    let simplex = matches!(cell, CellTypeId::TRI | CellTypeId::TET);
    let parts: Vec<Vec<[usize; 3]>> = split(cell)
        .iter()
        .map(|c| {
            layout
                .points
                .iter()
                .map(|x| [0, 1, 2].map(|d| place(c, x, d, simplex)))
                .collect()
        })
        .collect();
    let nk = if dim == 3 { cells[2] } else { 1 };
    let boxes = cells[0] * cells[1] * nk;
    let mut conn = Vec::with_capacity(boxes * parts.len() * layout.len());
    for k in 0..nk {
        for j in 0..cells[1] {
            stop.check()?;
            for i in 0..cells[0] {
                let base = [i * order, j * order, k * order];
                for p in &parts {
                    conn.extend(p.iter().map(|o| id([0, 1, 2].map(|d| base[d] + o[d]))));
                }
            }
        }
    }
    let nc = boxes * parts.len();
    // Boundary facets: the facets of the split that lie on a side.
    let facet_type = match (dim, simplex) {
        (2, _) => CellTypeId::LINE,
        (_, true) => CellTypeId::TRI,
        _ => CellTypeId::QUAD,
    };
    let fl = reg.get(facet_type).layout(order as u8).expect("built in");
    let names = shape.names();
    let (mut fconn, mut ftags) = (Vec::new(), Vec::new());
    for d in 0..dim {
        for (side, name) in shape.sides[d].iter().enumerate() {
            let Some(name) = name else {
                continue;
            };
            let tag = names.iter().position(|x| *x == name).expect("listed") as i32 + 1;
            // Facets of one grid box on this side, as node offsets.
            let mut facets: Vec<Vec<[usize; 3]>> = Vec::new();
            for c in split(cell) {
                for f in &rc.entities[dim - 2] {
                    let v: Vec<[usize; 3]> = f.iter().map(|&i| c[i as usize]).collect();
                    if v.iter().all(|p| p[d] == side) {
                        facets.push(
                            fl.points
                                .iter()
                                .map(|x| {
                                    [0, 1, 2].map(|a| {
                                        let y: f64 = match facet_type {
                                            // Corners a, b, c, d in tensor order.
                                            CellTypeId::QUAD => (0..4)
                                                .map(|i| {
                                                    let w0 = [1.0 - x[0], x[0]][i & 1];
                                                    let w1 = [1.0 - x[1], x[1]][i >> 1];
                                                    w0 * w1 * v[i][a] as f64
                                                })
                                                .sum(),
                                            _ => {
                                                let v0 = v[0][a] as f64;
                                                v0 + (1..v.len())
                                                    .map(|i| x[i - 1] * (v[i][a] as f64 - v0))
                                                    .sum::<f64>()
                                            }
                                        };
                                        (y * order as f64).round() as usize
                                    })
                                })
                                .collect(),
                        );
                    }
                }
            }
            let range = |a: usize| {
                if a == d {
                    let k = side * (cells[a] - 1);
                    k..k + 1
                } else if a < dim {
                    0..cells[a]
                } else {
                    0..1
                }
            };
            for k in range(2) {
                for j in range(1) {
                    stop.check()?;
                    for i in range(0) {
                        let base = [i * order, j * order, k * order];
                        for f in &facets {
                            fconn.extend(f.iter().map(|o| id([0, 1, 2].map(|a| base[a] + o[a]))));
                            ftags.push(tag);
                        }
                    }
                }
            }
        }
    }
    let tag_names: Map<String, Value> = names
        .iter()
        .enumerate()
        .map(|(i, n)| ((i + 1).to_string(), json!(n)))
        .collect();
    // The number of nodes is part of the name above order 1.
    let block = |t: CellTypeId, nodes: usize| {
        let name = match order {
            1 => reg.get(t).name.clone(),
            _ => format!("{}{nodes}", reg.get(t).name),
        };
        json!({"cell_type": name, "order": order})
    };
    let meta = json!({
        "dim": dim,
        "gdim": dim,
        "node_ordering": "pxf-1",
        "cell_blocks": [block(cell, layout.len())],
        "facet_blocks": if ftags.is_empty() { json!([]) } else { json!([block(facet_type, fl.len())]) },
        "tag_names": tag_names,
    });
    let unit = shape.unit.canonical().to_string();
    let mut out = Out::new("Mesh", meta)
        .f64("points", &[total, 3], Some(&unit), points)
        .i32("blocks/0/connectivity", &[nc, layout.len()], conn)
        .i32("blocks/0/cell_tags", &[nc], vec![0; nc]);
    if !ftags.is_empty() {
        out = out
            .i32("facets/0/connectivity", &[ftags.len(), fl.len()], fconn)
            .i32("facets/0/tags", &[ftags.len()], ftags);
    }
    Ok(out)
}

impl BoxMesher {
    /// The shape, the cells along each axis, their type and their order.
    fn read(&self, g: &Map<String, Value>) -> Res<(Shape, [usize; 3], CellTypeId, usize)> {
        let shape = Shape::read(g)?;
        let dim = shape.dim;
        let p = &self.params;
        let count = |v: &Value| v.as_u64().filter(|n| *n > 0).map(|n| n as usize);
        let cells = match &p["cells"] {
            Value::Array(a) if a.len() == dim => {
                let mut c = [1; 3];
                for (i, v) in a.iter().enumerate() {
                    c[i] = count(v).ok_or_else(|| bad_param("cells", "counts must be positive"))?;
                }
                c
            }
            Value::Array(a) => {
                return Err(bad_param(
                    "cells",
                    format!("{} counts for a {dim}D shape, which needs {dim}", a.len()),
                ));
            }
            v => [count(v).ok_or_else(|| bad_param("cells", "a positive count is required"))?; 3],
        };
        let cell = match (p["cell"].as_str(), dim) {
            (None, 2) | (Some("quad" | "quad4"), 2) => CellTypeId::QUAD,
            (None, _) | (Some("hex" | "hex8"), 3) => CellTypeId::HEX,
            (Some("tri" | "tri3"), 2) => CellTypeId::TRI,
            (Some("tet" | "tet4"), 3) => CellTypeId::TET,
            (Some(c), _) => {
                let fits = if dim == 2 {
                    "tri or quad"
                } else {
                    "tet or hex"
                };
                return Err(bad_param(
                    "cell",
                    format!("{c} does not fit a {dim}D shape; take {fits}"),
                ));
            }
        };
        let order = p["order"].as_u64().unwrap_or(1) as usize;
        if !(1..=2).contains(&order) {
            return Err(bad_param("order", "1 or 2"));
        }
        Ok((shape, cells, cell, order))
    }
}

impl Module for BoxMesher {
    fn configure(&mut self, params: &Value) -> Res<()> {
        self.params = params.clone();
        Ok(())
    }

    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        let empty = Map::new();
        let g = cx.param("geometry").as_object().unwrap_or(&empty);
        match operation {
            "generate" => {
                let (shape, cells, cell, order) = self.read(g)?;
                let mesh = mesh(&shape, cells, cell, order, cx.stop())?;
                Ok(Reply::new().output("mesh", mesh))
            }
            "check" => {
                let e = match self.read(g) {
                    Ok((shape, cells, cell, _)) => {
                        let mesh = shape.preview(cell, cells);
                        return Ok(Reply::new()
                            .value("problems", json!([]))
                            .value("mesh", mesh));
                    }
                    Err(e) => e,
                };
                let found = {
                    // The message names the place first: "params.cell: ...".
                    let m = e.message.as_str();
                    let (at, m) = match m.strip_prefix("params.").and_then(|r| r.split_once(": ")) {
                        Some((key, m)) => (format!("params.{key}"), m),
                        None => ("geometry".into(), m),
                    };
                    json!({"at": at, "message": m, "hint": e.hint})
                };
                Ok(Reply::new().value("problems", json!([found])))
            }
            _ => Err(fem_module_rt::no_operation(operation)),
        }
    }
}

fem_module_rt::export_module!(BoxMesher);

#[cfg(test)]
mod tests {
    use super::*;
    use fem_module_rt::testing::{Answer, Loaded};

    fn run(geometry: Value, params: Value) -> Res<Answer> {
        Loaded::<BoxMesher>::new(params)?.run("generate", json!({"geometry": geometry}), vec![])
    }

    /// Signed volume of a cell from its vertices (affine cells).
    fn volume(a: &Answer, dim: usize, simplex: bool) -> f64 {
        let m = a.output("mesh");
        let x = m.f64("points").unwrap();
        let c = m.i32("blocks/0/connectivity").unwrap();
        let k = m.shape("blocks/0/connectivity").unwrap()[1];
        let reg = RefCellRegistry::builtin();
        let (id, order, _) = reg
            .resolve(m.meta()["cell_blocks"][0]["cell_type"].as_str().unwrap())
            .unwrap();
        let vn = &reg.get(id).layout(order).unwrap().vertex_nodes;
        c.chunks(k)
            .map(|c| {
                let p = |i: usize| {
                    let n = c[vn[i] as usize] as usize;
                    [x[3 * n], x[3 * n + 1], x[3 * n + 2]]
                };
                let axes = if simplex { [1, 2, 3] } else { [1, 2, 4] };
                let o = p(0);
                let e: Vec<[f64; 3]> = axes[..dim]
                    .iter()
                    .map(|&i| [0, 1, 2].map(|d| p(i)[d] - o[d]))
                    .collect();
                let det = if dim == 2 {
                    e[0][0] * e[1][1] - e[0][1] * e[1][0]
                } else {
                    let c = [
                        e[1][1] * e[2][2] - e[1][2] * e[2][1],
                        e[1][2] * e[2][0] - e[1][0] * e[2][2],
                        e[1][0] * e[2][1] - e[1][1] * e[2][0],
                    ];
                    (0..3).map(|d| e[0][d] * c[d]).sum()
                };
                assert!(det > 0.0, "inverted cell");
                det / match (simplex, dim) {
                    (false, _) => 1.0,
                    (_, 2) => 2.0,
                    _ => 6.0,
                }
            })
            .sum()
    }

    #[test]
    fn every_cell_type_and_order_fills_the_box() {
        for (cell, dim, per) in [("tri", 2, 2), ("quad", 2, 1), ("tet", 3, 6), ("hex", 3, 1)] {
            for order in [1usize, 2] {
                let g = if dim == 2 {
                    json!({"shape": "rectangle", "size": ["2 m", "0.5 m"], "origin": ["1 m", 0]})
                } else {
                    json!({"shape": "box", "size": ["2 m", "0.5 m", "3 m"]})
                };
                let cells = json!([3, 2, 4].as_slice()[..dim]);
                let a = run(g, json!({"cells": cells, "cell": cell, "order": order})).unwrap();
                let m = a.output("mesh");
                let boxes: usize = [3, 2, 4][..dim].iter().product();
                let nodes: usize = [3, 2, 4][..dim].iter().map(|c| order * c + 1).product();
                assert_eq!(m.shape("points").unwrap(), [nodes, 3]);
                assert_eq!(m.unit("points"), Some("m"));
                let conn = m.i32("blocks/0/connectivity").unwrap();
                assert_eq!(m.shape("blocks/0/connectivity").unwrap()[0], boxes * per);
                let mut used: Vec<i32> = conn.to_vec();
                used.sort_unstable();
                used.dedup();
                assert_eq!(used.len(), nodes, "every node belongs to a cell");
                let want = if dim == 2 { 1.0 } else { 3.0 };
                let v = volume(&a, dim, per > 1);
                assert!((v - want).abs() < 1e-12, "{cell}{order}: {v}");
                // Facets: every side's nodes lie on the side.
                let nf = m.shape("facets/0/connectivity").unwrap().to_vec();
                let sides = if dim == 2 {
                    2 * (3 + 2)
                } else {
                    2 * (3 * 2 + 3 * 4 + 2 * 4) * if per > 1 { 2 } else { 1 }
                };
                assert_eq!(nf[0], sides);
                let names = &m.meta()["tag_names"];
                let x = m.f64("points").unwrap();
                for (f, t) in m
                    .i32("facets/0/connectivity")
                    .unwrap()
                    .chunks(nf[1])
                    .zip(m.i32("facets/0/tags").unwrap())
                {
                    let name = names[t.to_string()].as_str().unwrap();
                    let d = SIDES.iter().position(|s| s.contains(&name)).unwrap();
                    let c: Vec<f64> = f.iter().map(|n| x[3 * *n as usize + d]).collect();
                    assert!(c.iter().all(|v| (v - c[0]).abs() < 1e-14), "{name}: {c:?}");
                }
            }
        }
    }

    #[test]
    fn the_kernel_accepts_the_mesh() {
        // Named tags, and quadratic nodes at the midpoints.
        let a = run(
            json!({"shape": "square", "tags": {"wall": ["x = 0", "x = 1"], "lid": "y = 1"}}),
            json!({"cells": 2, "cell": "tri", "order": 2}),
        )
        .unwrap();
        let m = a.output("mesh");
        assert_eq!(m.unit("points"), Some("1"));
        assert_eq!(m.meta()["tag_names"], json!({"1": "lid", "2": "wall"}));
        assert_eq!(m.i32("facets/0/tags").unwrap().len(), 6);
    }

    #[test]
    fn bad_geometry_is_explained() {
        let e = |g: Value, w: &str| {
            let e = run(g, json!({"cells": 2})).unwrap_err();
            assert_eq!(e.code.as_str(), codes::MESHER_GEOMETRY_INVALID.0);
            assert!(e.message.contains(w), "{w:?} not in {}", e.message);
        };
        e(json!({"shape": "ball"}), "square, rectangle");
        e(json!({"shape": "square", "sizes": 1}), "unknown key");
        e(json!({"shape": "rectangle"}), "needs a size");
        e(
            json!({"shape": "rectangle", "size": ["1 m", "1 s"]}),
            "mixes the units",
        );
        e(json!({"shape": "square", "size": "-1 m"}), "positive");
        e(
            json!({"shape": "square", "tags": {"a": "x = 0.5"}}),
            "not a side",
        );
        e(
            json!({"shape": "square", "tags": {"a": "x = 0", "b": "x = 0"}}),
            "same side",
        );
        let e = run(json!({"shape": "cube"}), json!({"cells": [2, 2]})).unwrap_err();
        assert!(
            e.message.contains("2 counts for a 3D shape"),
            "{}",
            e.message
        );
    }

    #[test]
    fn says_without_a_mesh_what_does_not_fit() {
        let check = |g: Value, p: Value| {
            let mut m = Loaded::<BoxMesher>::new(p).unwrap();
            let r = m.run("check", json!({ "geometry": g }), vec![]).unwrap();
            let l = r.json["problems"].as_array().unwrap().clone();
            let of = |x: &Value| {
                let at = x["at"].as_str().unwrap_or_default();
                format!("{at}: {}", x["message"].as_str().unwrap())
            };
            l.iter().map(of).collect::<Vec<_>>()
        };
        let cube = json!({"shape": "cube"});
        assert!(check(cube.clone(), json!({"cells": 2, "cell": "tet"})).is_empty());
        let l = check(cube.clone(), json!({"cells": 2, "cell": "quad"}));
        assert_eq!(
            l,
            ["params.cell: quad does not fit a 3D shape; take tet or hex"]
        );
        let l = check(
            json!({"shape": "square"}),
            json!({"cells": 2, "cell": "hex"}),
        );
        assert_eq!(
            l,
            ["params.cell: hex does not fit a 2D shape; take tri or quad"]
        );
        let l = check(cube, json!({"cells": [2, 2]}));
        assert!(l.len() == 1 && l[0].starts_with("params.cells: "), "{l:?}");
        let l = check(
            json!({"shape": "square", "size": "-1 m"}),
            json!({"cells": 2}),
        );
        assert!(l.len() == 1 && l[0].contains("positive"), "{l:?}");
    }

    #[test]
    fn a_cancelled_call_ends() {
        let mut m = Loaded::<BoxMesher>::new(json!({"cells": [4, 4]})).unwrap();
        m.cancelled = true;
        let g = json!({"shape": "square", "size": "1 m"});
        let e = m.run("generate", json!({ "geometry": g }), vec![]);
        assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
    }
}
