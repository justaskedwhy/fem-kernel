//! `fem.ref.refine`: uniform refinement. Every cell is split into 2, 4 or
//! 8 cells of the same type, tags are kept, and the `parent` CellMap gives
//! the coarse cell of every new one (D-097).
//!
//! New points are found by where they sit between the parent's vertices, so
//! neighbouring cells share them without comparing coordinates. Curved
//! (order 2) cells are split along their own geometry map.
//!
//! With an `indicator`, the error of every cell, only some cells are
//! split: the fewest that have the share `theta` of the squared error
//! (Doerfler's marking), and those that would otherwise get a neighbour
//! more than one split finer. The rest meet the new cells in hanging
//! faces (D-078). That works for cells with straight sides (order 1).
//!
//! New points lie on the cells they come from, so a rough sphere stays
//! rough however fine its cells. With `sphere` every point of a surface mesh
//! is moved to the sphere, along the line through its centre.

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

mod local;

use std::collections::HashMap;

use fem_mesh::{CellTypeId, NodeLayout, RefCellRegistry};
use fem_module_rt::{Cx, ErrorObject, Module, Obj, Out, Reply, Res, Stop, bad_param, codes, fail};
use serde_json::{Value, json};

/// The module.
#[derive(Debug, Default)]
pub struct Refine {
    levels: usize,
    theta: f64,
    sphere: Option<Sphere>,
}

/// The surface a mesh stands for.
#[derive(Debug, Clone, Copy)]
struct Sphere {
    center: [f64; 3],
    radius: f64,
}

impl Sphere {
    fn read(v: &Value) -> Res<Option<Sphere>> {
        if v.is_null() {
            return Ok(None);
        }
        let mut center = [0.0; 3];
        if !v["center"].is_null() {
            let c = v["center"].as_array().filter(|c| c.len() == 3);
            for (k, x) in center.iter_mut().enumerate() {
                let c = c.and_then(|c| c[k].as_f64());
                *x = c.ok_or_else(|| bad_param("sphere.center", "three numbers are required"))?;
            }
        }
        let radius = v["radius"].as_f64().filter(|r| *r > 0.0);
        let radius = radius.ok_or_else(|| bad_param("sphere.radius", "a positive number"))?;
        Ok(Some(Sphere { center, radius }))
    }

    fn pull(&self, points: &mut [f64]) -> Res<()> {
        for x in points.chunks_exact_mut(3) {
            let d = [0, 1, 2].map(|k| x[k] - self.center[k]);
            let r = d.iter().map(|d| d * d).sum::<f64>().sqrt();
            if r < 1e-6 * self.radius {
                return Err(bad_param(
                    "sphere.center",
                    "the mesh has a point there, which has no place on the sphere",
                ));
            }
            for k in 0..3 {
                x[k] = self.center[k] + d[k] * (self.radius / r);
            }
        }
        Ok(())
    }
}

fn unsupported(msg: String) -> ErrorObject {
    fail(codes::MODULE_NOT_IMPLEMENTED, msg)
}

/// A block of cells or facets with its tags.
#[derive(Clone, Debug)]
struct Block {
    cell: CellTypeId,
    order: u8,
    meta: Value,
    nodes: usize,
    conn: Vec<i32>,
    tags: Option<Vec<i32>>,
}

#[derive(Clone, Debug)]
struct Grid {
    points: Vec<f64>,
    unit: Option<String>,
    cells: Vec<Block>,
    facets: Vec<Block>,
    meta: Value,
}

fn blocks(
    m: &Obj<'_>,
    reg: &RefCellRegistry,
    key: &str,
    prefix: &str,
    tag: &str,
) -> Res<Vec<Block>> {
    let mut v = Vec::new();
    for (i, b) in m.meta()[key].as_array().into_iter().flatten().enumerate() {
        let name = b["cell_type"].as_str().unwrap_or_default();
        let conn = format!("{prefix}/{i}/connectivity");
        let known = [
            CellTypeId::POINT,
            CellTypeId::LINE,
            CellTypeId::TRI,
            CellTypeId::QUAD,
            CellTypeId::TET,
            CellTypeId::HEX,
        ];
        let (cell, _, _) = reg
            .resolve(name)
            .ok()
            .filter(|(id, _, _)| known.contains(id) && m.has(&conn))
            .ok_or_else(|| unsupported(format!("refine cannot split {name} cells")))?;
        let nodes = m.shape(&conn)?[1];
        let order = reg.get(cell).order_with_nodes(nodes).unwrap_or(1);
        if order > 2 {
            return Err(unsupported(format!(
                "refine handles geometry of order 1 and 2, not {order}"
            )));
        }
        let t = format!("{prefix}/{i}/{tag}");
        v.push(Block {
            cell,
            order,
            meta: b.clone(),
            nodes,
            conn: m.i32(&conn)?.to_vec(),
            tags: if m.has(&t) {
                Some(m.i32(&t)?.to_vec())
            } else {
                None
            },
        });
    }
    Ok(v)
}

/// Weights of the vertices at a reference point: multilinear on lines,
/// quads and hexes, barycentric on simplices.
fn vertex_weights(cell: CellTypeId, x: &[f64; 3]) -> Vec<f64> {
    let l = |k: usize, bit: usize| if bit == 0 { 1.0 - x[k] } else { x[k] };
    match cell {
        CellTypeId::POINT => vec![1.0],
        CellTypeId::LINE => vec![l(0, 0), l(0, 1)],
        CellTypeId::TRI => vec![1.0 - x[0] - x[1], x[0], x[1]],
        CellTypeId::TET => vec![1.0 - x[0] - x[1] - x[2], x[0], x[1], x[2]],
        CellTypeId::QUAD => (0..4).map(|i| l(0, i & 1) * l(1, i >> 1)).collect(),
        _ => (0..8)
            .map(|i| l(0, i & 1) * l(1, (i >> 1) & 1) * l(2, i >> 2))
            .collect(),
    }
}

/// The parent's geometry basis (order 1 or 2) at a reference point, in
/// pxf-1 node order.
fn shape(cell: CellTypeId, layout: &NodeLayout, x: &[f64; 3]) -> Vec<f64> {
    let line = |y: f64, node: f64| {
        if layout.order == 1 {
            if node < 0.5 { 1.0 - y } else { y }
        } else if node < 0.25 {
            (1.0 - y) * (1.0 - 2.0 * y)
        } else if node > 0.75 {
            y * (2.0 * y - 1.0)
        } else {
            4.0 * y * (1.0 - y)
        }
    };
    let dim = match cell {
        CellTypeId::POINT => 0,
        CellTypeId::LINE => 1,
        CellTypeId::QUAD => 2,
        _ => 3,
    };
    layout
        .points
        .iter()
        .map(|n| match cell {
            CellTypeId::TRI | CellTypeId::TET => {
                let (at, w) = (vertex_weights(cell, n), vertex_weights(cell, x));
                let on: Vec<usize> = (0..at.len()).filter(|&i| at[i] > 0.0).collect();
                match (layout.order, on.as_slice()) {
                    (1, [i]) => w[*i],
                    (_, [i]) => w[*i] * (2.0 * w[*i] - 1.0),
                    (_, [i, j]) => 4.0 * w[*i] * w[*j],
                    _ => unreachable!("order 2 nodes sit on vertices and edges"),
                }
            }
            _ => (0..dim).map(|d| line(x[d], n[d])).product(),
        })
        .collect()
}

/// Vertices of the children, in the parent's reference cell. A tet's inner
/// octahedron can be cut along any of its three diagonals: one set each.
fn children(cell: CellTypeId) -> Vec<Vec<Vec<[f64; 3]>>> {
    let tensor = |dim: usize| -> Vec<Vec<[f64; 3]>> {
        (0..1usize << dim)
            .map(|c| {
                (0..1usize << dim)
                    .map(|v| {
                        [0, 1, 2].map(|d| {
                            if d < dim {
                                0.5 * (((c >> d) & 1) + ((v >> d) & 1)) as f64
                            } else {
                                0.0
                            }
                        })
                    })
                    .collect()
            })
            .collect()
    };
    let mid = |v: &[[f64; 3]], i: usize, j: usize| [0, 1, 2].map(|d| 0.5 * (v[i][d] + v[j][d]));
    match cell {
        CellTypeId::POINT => vec![vec![vec![[0.0; 3]]]],
        CellTypeId::LINE => vec![tensor(1)],
        CellTypeId::QUAD => vec![tensor(2)],
        CellTypeId::HEX => vec![tensor(3)],
        CellTypeId::TRI => {
            let v = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
            let (a, b, c) = (mid(&v, 0, 1), mid(&v, 0, 2), mid(&v, 1, 2));
            vec![vec![
                vec![v[0], a, b],
                vec![a, v[1], c],
                vec![b, c, v[2]],
                vec![c, b, a],
            ]]
        }
        _ => {
            let v = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let corners: Vec<Vec<[f64; 3]>> = (0..4)
                .map(|i| {
                    (0..4)
                        .map(|j| if i == j { v[i] } else { mid(&v, i, j) })
                        .collect()
                })
                .collect();
            // Diagonal (p, q) and the four other midpoints around it.
            [
                [(0, 1), (2, 3), (0, 2), (1, 2), (1, 3), (0, 3)],
                [(0, 2), (1, 3), (0, 1), (1, 2), (2, 3), (0, 3)],
                [(0, 3), (1, 2), (0, 1), (1, 3), (2, 3), (0, 2)],
            ]
            .iter()
            .map(|e| {
                let m: Vec<[f64; 3]> = e.iter().map(|&(i, j)| mid(&v, i, j)).collect();
                let mut out = corners.clone();
                for r in 0..4 {
                    let mut t = vec![m[0], m[1], m[2 + r], m[2 + (r + 1) % 4]];
                    if det(&t) < 0.0 {
                        t.swap(2, 3);
                    }
                    out.push(t);
                }
                out
            })
            .collect()
        }
    }
}

fn det(t: &[[f64; 3]]) -> f64 {
    let e = [1, 2, 3].map(|i| [0, 1, 2].map(|d| t[i][d] - t[0][d]));
    e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1])
        - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0])
        + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0])
}

/// One way to split a cell: every child's nodes in the parent's cell.
struct Split {
    /// Per child node: parent vertex weights in 1/64, and the geometry basis.
    nodes: Vec<(Vec<u8>, Vec<f64>)>,
    /// Ends of the inner diagonal (tets), as geometry bases.
    diagonal: Option<[Vec<f64>; 2]>,
}

fn splits(cell: CellTypeId, layout: &NodeLayout) -> Vec<Split> {
    children(cell)
        .into_iter()
        .map(|kids| {
            let diagonal = (cell == CellTypeId::TET).then(|| {
                [
                    shape(cell, layout, &kids[4][0]),
                    shape(cell, layout, &kids[4][1]),
                ]
            });
            let nodes = kids
                .iter()
                .flat_map(|v| {
                    layout.points.iter().map(move |x| {
                        let w = vertex_weights(cell, x);
                        let at =
                            [0, 1, 2].map(|d| v.iter().zip(&w).map(|(p, w)| p[d] * w).sum::<f64>());
                        let key = vertex_weights(cell, &at)
                            .iter()
                            .map(|w| (w * 64.0).round() as u8)
                            .collect();
                        (key, shape(cell, layout, &at))
                    })
                })
                .collect();
            Split { nodes, diagonal }
        })
        .collect()
}

/// Points by the vertices they lie between: (vertex, weight in 1/64).
type Points = HashMap<Vec<(i32, u8)>, i32>;

fn key(vertices: &[i32], weights: &[u8]) -> Vec<(i32, u8)> {
    let mut k: Vec<(i32, u8)> = vertices
        .iter()
        .zip(weights)
        .filter(|(_, w)| **w > 0)
        .map(|(v, w)| (*v, *w))
        .collect();
    k.sort_unstable();
    k
}

fn split_block(
    b: &Block,
    reg: &RefCellRegistry,
    points: &mut Vec<f64>,
    known: &mut Points,
    chosen: &dyn Fn(usize) -> bool,
    stop: Stop<'_>,
) -> Res<(Block, Vec<i32>)> {
    let layout = reg.get(b.cell).layout(b.order).expect("orders 1 and 2");
    let own: Vec<Vec<u8>> = layout
        .points
        .iter()
        .map(|x| {
            vertex_weights(b.cell, x)
                .iter()
                .map(|w| (w * 64.0).round() as u8)
                .collect()
        })
        .collect();
    let ways = splits(b.cell, layout);
    let kids = ways[0].nodes.len() / b.nodes;
    let mut conn = Vec::with_capacity(b.conn.len() * kids);
    let mut parent = Vec::with_capacity(b.conn.len() / b.nodes * kids);
    for (i, c) in b.conn.chunks(b.nodes).enumerate() {
        stop.at(i)?;
        let vs: Vec<i32> = layout.vertex_nodes.iter().map(|&n| c[n as usize]).collect();
        for (n, w) in c.iter().zip(&own) {
            known.entry(key(&vs, w)).or_insert(*n);
        }
        if !chosen(i) {
            conn.extend(c);
            parent.push(i as i32);
            continue;
        }
        parent.extend(std::iter::repeat_n(i as i32, kids));
        let at = |points: &[f64], phi: &[f64]| {
            [0, 1, 2].map(|d| {
                c.iter()
                    .zip(phi)
                    .map(|(n, p)| points[3 * *n as usize + d] * p)
                    .sum::<f64>()
            })
        };
        // Tets: the shortest inner diagonal gives the best shapes.
        let way = ways
            .iter()
            .min_by(|a, b| {
                let len = |s: &Split| {
                    s.diagonal.as_ref().map_or(0.0, |[p, q]| {
                        let (p, q) = (at(points, p), at(points, q));
                        (0..3).map(|d| (p[d] - q[d]).powi(2)).sum::<f64>()
                    })
                };
                let (x, y) = (len(a), len(b));
                // Equal up to rounding: keep the first.
                if (x - y).abs() <= 1e-12 * (x + y) {
                    std::cmp::Ordering::Equal
                } else {
                    x.total_cmp(&y)
                }
            })
            .expect("at least one way");
        for (w, phi) in &way.nodes {
            let id = match known.get(&key(&vs, w)) {
                Some(id) => *id,
                None => {
                    let id = (points.len() / 3) as i32;
                    points.extend(at(points, phi));
                    known.insert(key(&vs, w), id);
                    id
                }
            };
            conn.push(id);
        }
    }
    let tags = b.tags.as_ref();
    let tags = tags.map(|t| parent.iter().map(|&p| t[p as usize]).collect());
    Ok((
        Block {
            conn,
            tags,
            ..b.clone()
        },
        parent,
    ))
}

/// One level: the finer grid and the parent of each of its cells. Without
/// `chosen` every cell is split.
fn refine(
    g: &Grid,
    reg: &RefCellRegistry,
    chosen: Option<Vec<bool>>,
    stop: Stop<'_>,
) -> Res<(Grid, Vec<i32>)> {
    let mut points = g.points.clone();
    let mut known = Points::new();
    let some = chosen.is_some() || g.meta["hanging_faces"] == json!(true);
    let step = match some {
        true => Some(local::Step::new(g, reg, chosen, &mut known, stop)?),
        false => None,
    };
    let mut parent = Vec::new();
    let mut first = 0usize;
    let mut cells = Vec::new();
    for b in &g.cells {
        let n = b.conn.len() / b.nodes;
        let of = |i: usize| step.as_ref().is_none_or(|s| s.cells[first + i]);
        let (b, from) = split_block(b, reg, &mut points, &mut known, &of, stop)?;
        parent.extend(from.iter().map(|c| c + first as i32));
        first += n;
        cells.push(b);
    }
    let facets = g
        .facets
        .iter()
        .map(|b| {
            let of = |i: usize| step.as_ref().is_none_or(|s| s.facet(b, reg, i));
            split_block(b, reg, &mut points, &mut known, &of, stop).map(|b| b.0)
        })
        .collect::<Res<_>>()?;
    if points.len() / 3 > i32::MAX as usize {
        return Err(unsupported(
            "the refined mesh has more than 2^31 - 1 points".into(),
        ));
    }
    let mut meta = g.meta.clone();
    if let Some(s) = &step {
        meta["hanging_faces"] = json!(s.hangs(g, reg, &known));
    }
    Ok((
        Grid {
            points,
            unit: g.unit.clone(),
            cells,
            facets,
            meta,
        },
        parent,
    ))
}

fn p_number(params: &Value, key: &str, default: f64) -> Res<f64> {
    match &params[key] {
        Value::Null => Ok(default),
        v => v
            .as_f64()
            .ok_or_else(|| bad_param(key, "a number is required")),
    }
}

impl Module for Refine {
    fn configure(&mut self, params: &Value) -> Res<()> {
        self.levels = match &params["levels"] {
            Value::Null => 1,
            v => v
                .as_u64()
                .ok_or_else(|| bad_param("levels", "a count is required"))?
                as usize,
        };
        self.theta = p_number(params, "theta", 0.5)?;
        self.sphere = Sphere::read(&params["sphere"])?;
        Ok(())
    }

    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        if operation != "apply" {
            return Err(fem_module_rt::no_operation(operation));
        }
        let m = cx.input("mesh")?;
        let reg = RefCellRegistry::builtin();
        let mut g = Grid {
            points: m.f64("points")?.to_vec(),
            unit: m.unit("points").map(str::to_string),
            cells: blocks(m, &reg, "cell_blocks", "blocks", "cell_tags")?,
            facets: blocks(m, &reg, "facet_blocks", "facets", "tags")?,
            meta: m.meta().clone(),
        };
        if let Some(s) = &self.sphere {
            if (&g.meta["dim"], &g.meta["gdim"]) != (&json!(2), &json!(3)) {
                let m = format!(
                    "is for a surface in space, and the cells of this mesh are {}D in {}D",
                    g.meta["dim"], g.meta["gdim"]
                );
                return Err(bad_param("sphere", m));
            }
            s.pull(&mut g.points)?;
        }
        let coarse: usize = g.cells.iter().map(|b| b.conn.len() / b.nodes).sum();
        let mut parent: Vec<i32> = (0..coarse as i32).collect();
        let indicator = cx.input_opt("indicator");
        let marks = match indicator {
            Some(i) => {
                let v = i.f64("values")?;
                if v.len() != coarse {
                    let m = format!("{} indicators for {coarse} cells", v.len());
                    return Err(fail(codes::HOST_PORT_TYPE, m));
                }
                Some(local::mark(v, self.theta))
            }
            None => None,
        };
        let levels = if marks.is_some() { 1 } else { self.levels };
        for _ in 0..levels {
            let (finer, p) = refine(&g, &reg, marks.clone(), cx.stop())?;
            parent = p.iter().map(|&c| parent[c as usize]).collect();
            g = finer;
            if let Some(s) = &self.sphere {
                s.pull(&mut g.points)?;
            }
        }
        let list = |b: &[Block]| b.iter().map(|b| b.meta.clone()).collect::<Vec<_>>();
        let mut meta = g.meta.clone();
        meta["cell_blocks"] = json!(list(&g.cells));
        meta["facet_blocks"] = json!(list(&g.facets));
        let n = g.points.len() / 3;
        let mut out = Out::new("Mesh", meta).f64("points", &[n, 3], g.unit.as_deref(), g.points);
        for (blocks, prefix, tag) in [
            (g.cells, "blocks", "cell_tags"),
            (g.facets, "facets", "tags"),
        ] {
            for (i, b) in blocks.into_iter().enumerate() {
                let n = b.conn.len() / b.nodes;
                out = out.i32(&format!("{prefix}/{i}/connectivity"), &[n, b.nodes], b.conn);
                if let Some(t) = b.tags {
                    out = out.i32(&format!("{prefix}/{i}/{tag}"), &[n], t);
                }
            }
        }
        let map =
            Out::new("CellMap", json!({"kind": "refine"})).i32("parent", &[parent.len()], parent);
        Ok(Reply::new().output("mesh", out).output("parent", map))
    }
}

fem_module_rt::export_module!(Refine);

#[cfg(test)]
mod tests {
    use super::*;
    use fem_module_rt::testing::{Answer, Loaded};

    /// One cell with the nodes of its reference cell, mapped by `f`.
    fn one(cell: CellTypeId, order: u8, f: impl Fn([f64; 3]) -> [f64; 3]) -> Out {
        let dim = RefCellRegistry::builtin().get(cell).dim;
        one_in(dim, cell, order, f)
    }

    /// The same in a space of dimension `gdim`.
    fn one_in(gdim: u8, cell: CellTypeId, order: u8, f: impl Fn([f64; 3]) -> [f64; 3]) -> Out {
        let reg = RefCellRegistry::builtin();
        let c = reg.get(cell);
        let l = c.layout(order).unwrap();
        let pts: Vec<f64> = l.points.iter().flat_map(|x| f(*x)).collect();
        let n = l.len();
        Out::new(
            "Mesh",
            json!({"dim": c.dim, "gdim": gdim, "node_ordering": "pxf-1",
                "cell_blocks": [{"cell_type": format!("{}{n}", c.name), "order": order}]}),
        )
        .f64("points", &[n, 3], Some("m"), pts)
        .i32("blocks/0/connectivity", &[1, n], (0..n as i32).collect())
        .i32("blocks/0/cell_tags", &[1], vec![7])
    }

    fn apply(levels: usize, mesh: Out) -> Answer {
        Loaded::<Refine>::new(json!({"levels": levels}))
            .unwrap()
            .run("apply", json!({}), vec![("mesh", mesh)])
            .unwrap()
    }

    #[test]
    fn points_are_shared_and_children_know_their_parent() {
        for (cell, dim, simplex) in [
            (CellTypeId::LINE, 1u32, false),
            (CellTypeId::TRI, 2, true),
            (CellTypeId::QUAD, 2, false),
            (CellTypeId::TET, 3, true),
            (CellTypeId::HEX, 3, false),
        ] {
            for order in [1u8, 2] {
                let a = apply(2, one(cell, order, |x| x));
                let m = a.output("mesh");
                let cells = 4usize.pow(dim);
                assert_eq!(m.shape("blocks/0/connectivity").unwrap()[0], cells);
                // Lattice points of a refined simplex or tensor cell.
                let s = 4 * order as usize;
                let want = match (simplex, dim) {
                    (true, 2) => (s + 1) * (s + 2) / 2,
                    (true, _) => (s + 1) * (s + 2) * (s + 3) / 6,
                    _ => (s + 1).pow(dim),
                };
                assert_eq!(
                    m.shape("points").unwrap()[0],
                    want,
                    "{cell:?} order {order}"
                );
                assert_eq!(m.i32("blocks/0/cell_tags").unwrap(), vec![7; cells]);
                assert_eq!(a.output("parent").i32("parent").unwrap(), vec![0; cells]);
                // Positive volumes that add up.
                if cell == CellTypeId::TET {
                    let x = m.f64("points").unwrap();
                    let k = m.shape("blocks/0/connectivity").unwrap()[1];
                    let v: f64 = m
                        .i32("blocks/0/connectivity")
                        .unwrap()
                        .chunks(k)
                        .map(|c| {
                            let t: Vec<[f64; 3]> = c[..4]
                                .iter()
                                .map(|&n| [0, 1, 2].map(|d| x[3 * n as usize + d]))
                                .collect();
                            assert!(det(&t) > 0.0);
                            det(&t)
                        })
                        .sum();
                    assert!((v - 1.0).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn curved_cells_are_split_along_their_map() {
        // A quadratic map is reproduced exactly at every new point.
        let f = |x: [f64; 3]| [x[0] + 0.1 * x[1] * x[1], x[1], 0.0];
        let a = apply(1, one(CellTypeId::QUAD, 2, f));
        let m = a.output("mesh");
        for p in m.f64("points").unwrap().chunks(3) {
            let s = p[1] * 4.0;
            assert!((s - s.round()).abs() < 1e-12);
            let r = (p[0] - 0.1 * p[1] * p[1]) * 4.0;
            assert!((r - r.round()).abs() < 1e-12);
        }
    }

    #[test]
    fn the_points_of_a_surface_move_to_its_sphere() {
        // One side of the cube around the unit sphere, moved by (1, 0, 0).
        let f = |x: [f64; 3]| [2.0 * x[0], 2.0 * x[1] - 1.0, 1.0];
        let run = |radius: f64, order: u8, gdim: u8| {
            let m = one_in(gdim, CellTypeId::QUAD, order, f);
            let sphere = json!({"center": [1, 0, 0], "radius": radius});
            Loaded::<Refine>::new(json!({"levels": 2, "sphere": sphere}))?.run(
                "apply",
                json!({}),
                vec![("mesh", m)],
            )
        };
        for order in [1, 2] {
            let a = run(2.0, order, 3).unwrap();
            let m = a.output("mesh");
            assert_eq!(m.shape("blocks/0/connectivity").unwrap()[0], 16);
            for x in m.f64("points").unwrap().chunks(3) {
                let r = ((x[0] - 1.0).powi(2) + x[1] * x[1] + x[2] * x[2]).sqrt();
                assert!((r - 2.0).abs() < 1e-14, "{x:?}");
            }
        }
        let e = run(2.0, 1, 2).unwrap_err();
        assert!(e.message.contains("2D in 2D"), "{}", e.message);
        assert!(run(0.0, 1, 3).is_err());
    }

    #[test]
    fn wedges_are_refused() {
        let e = Loaded::<Refine>::new(json!({}))
            .unwrap()
            .run(
                "apply",
                json!({}),
                vec![("mesh", one(CellTypeId::WEDGE, 1, |x| x))],
            )
            .unwrap_err();
        assert!(e.message.contains("wedge"), "{}", e.message);
    }

    #[test]
    fn a_cancelled_call_ends() {
        let mut m = Loaded::<Refine>::new(json!({})).unwrap();
        m.cancelled = true;
        let mesh = one(CellTypeId::QUAD, 1, |x| x);
        let e = m.run("apply", json!({}), vec![("mesh", mesh)]);
        assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
    }

    /// `n` cells along every axis of the unit square or cube.
    fn grid(cell: CellTypeId, n: usize) -> Out {
        let reg = RefCellRegistry::builtin();
        let c = reg.get(cell);
        let dim = usize::from(c.dim);
        let at = |p: [usize; 3]| (p[0] + (n + 1) * (p[1] + (n + 1) * p[2])) as i32;
        let deep = if dim == 3 { n } else { 0 };
        let mut pts = Vec::new();
        for k in 0..=deep {
            for j in 0..=n {
                for i in 0..=n {
                    pts.extend([i, j, k].map(|x| x as f64 / n as f64));
                }
            }
        }
        // The corners of a box, and the cells it is cut into.
        let cut: &[&[usize]] = match cell {
            CellTypeId::TRI => &[&[0, 1, 3], &[0, 3, 2]],
            CellTypeId::QUAD => &[&[0, 1, 2, 3]],
            CellTypeId::TET => &[
                &[0, 1, 3, 7],
                &[0, 5, 1, 7],
                &[0, 3, 2, 7],
                &[0, 2, 6, 7],
                &[0, 4, 5, 7],
                &[0, 6, 4, 7],
            ],
            _ => &[&[0, 1, 2, 3, 4, 5, 6, 7]],
        };
        let mut conn = Vec::new();
        for k in 0..deep.max(1) {
            for j in 0..n {
                for i in 0..n {
                    let corner = |v: usize| at([i + (v & 1), j + (v >> 1 & 1), k + (v >> 2)]);
                    conn.extend(cut.iter().flat_map(|c| c.iter().map(|&v| corner(v))));
                }
            }
        }
        let k = c.vertices.len();
        Out::new(
            "Mesh",
            json!({"dim": dim, "gdim": dim, "node_ordering": "pxf-1",
                "cell_blocks": [{"cell_type": c.name, "order": 1}]}),
        )
        .f64("points", &[pts.len() / 3, 3], Some("m"), pts)
        .i32("blocks/0/connectivity", &[conn.len() / k, k], conn)
    }

    /// Splits the cells next to the origin again and again. No point comes
    /// twice, and the volume stays.
    #[test]
    fn local_steps_stay_graded_and_share_their_points() {
        for (cell, steps) in [
            (CellTypeId::TRI, 5),
            (CellTypeId::QUAD, 5),
            (CellTypeId::TET, 3),
            (CellTypeId::HEX, 3),
        ] {
            let reg = RefCellRegistry::builtin();
            let mut mesh = grid(cell, 2);
            let mut m = Loaded::<Refine>::new(json!({"theta": 1.0})).unwrap();
            let mut cells = 0;
            for _ in 0..steps {
                let first = Loaded::<Refine>::new(json!({"levels": 0})).unwrap();
                let a = { first }
                    .run("apply", json!({}), vec![("mesh", mesh)])
                    .unwrap();
                let o = a.output("mesh");
                let conn = o.i32("blocks/0/connectivity").unwrap().to_vec();
                let pts = o.f64("points").unwrap().to_vec();
                let k = reg.get(cell).vertices.len();
                // The cells with a vertex at the origin.
                let near = |c: &[i32]| c.iter().any(|&v| pts[3 * v as usize..][..3] == [0.0; 3]);
                let e: Vec<f64> = conn.chunks(k).map(|c| f64::from(near(c))).collect();
                let n = e.len();
                let again = || {
                    Out::new("Mesh", o.meta().clone())
                        .f64("points", &[pts.len() / 3, 3], Some("m"), pts.clone())
                        .i32("blocks/0/connectivity", &[n, k], conn.clone())
                };
                let i = Out::new("Field", json!({"location": "cell"}));
                let i = i.f64("values", &[n], Some("1"), e.clone());
                let a = m
                    .run(
                        "apply",
                        json!({}),
                        vec![("mesh", again()), ("indicator", i)],
                    )
                    .unwrap();
                let o = a.output("mesh");
                let conn = o.i32("blocks/0/connectivity").unwrap().to_vec();
                let pts = o.f64("points").unwrap().to_vec();
                let parent = a.output("parent").i32("parent").unwrap().to_vec();
                assert_eq!(parent.len(), conn.len() / k);
                assert!(o.meta()["hanging_faces"] == json!(true), "{cell:?}");
                let mut seen = std::collections::HashSet::new();
                for p in pts.chunks(3) {
                    let bits = [p[0], p[1], p[2]].map(|x| (x * 4096.0).round() as i64);
                    assert!(seen.insert(bits), "{cell:?}: two points at {p:?}");
                }
                let size = |c: &[i32]| {
                    let x = |v: i32, d: usize| pts[3 * v as usize + d];
                    let spread = |d: usize| {
                        let it = || c.iter().map(|&v| x(v, d));
                        it().fold(0.0, f64::max) - it().fold(1.0, f64::min)
                    };
                    spread(0)
                };
                let area: f64 = conn
                    .chunks(k)
                    .map(|c| size(c).powi(i32::from(reg.get(cell).dim)))
                    .sum();
                let share = match cell {
                    CellTypeId::TRI => 2.0,
                    CellTypeId::TET => 6.0,
                    _ => 1.0,
                };
                assert!((area - share).abs() < 1e-12, "{cell:?}: {area}");
                assert!(conn.len() / k > cells);
                cells = conn.len() / k;
                mesh = Out::new("Mesh", o.meta().clone())
                    .f64("points", &[pts.len() / 3, 3], Some("m"), pts)
                    .i32("blocks/0/connectivity", &[conn.len() / k, k], conn);
            }
        }
    }

    #[test]
    fn the_fewest_cells_with_the_share_are_chosen() {
        let e = [1.0, 3.0, 2.0, 3.0, 0.0];
        let on = |theta| -> Vec<usize> {
            let m = local::mark(&e, theta);
            (0..5).filter(|&i| m[i]).collect()
        };
        assert_eq!(on(0.3), [1, 3]);
        assert_eq!(on(0.8), [1, 2, 3]);
        assert_eq!(on(1.0), [0, 1, 2, 3]);
        assert!(!local::mark(&[0.0; 3], 0.5).contains(&true));
    }
}
