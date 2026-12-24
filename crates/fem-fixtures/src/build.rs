//! How the meshes of the pack are made. `tools/fixtures` writes what these
//! functions give into `data/meshes`; suites that need the same domain with
//! smaller cells call [`square`] and [`cube`] themselves.

use std::collections::BTreeMap;

use fem_mesh::{CellTypeId, RefCell, RefCellRegistry};
use fem_pxf::{DType, PxfBuilder, PxfObject, Result, types};
use fem_shm::Allocator;
use fem_units::Unit;
use serde_json::{Value, json};

/// Cells of one block.
#[derive(Clone, Debug, PartialEq)]
pub enum Cells {
    /// Cells of one type and order, nodes in pxf-1 order.
    Fixed {
        /// `tri`, `quad`, ...
        cell: String,
        /// Order of the geometry.
        order: u8,
        /// Nodes, cell after cell.
        conn: Vec<i32>,
    },
    /// Polygons, each a ring of points.
    Poly {
        /// Where each ring starts.
        offsets: Vec<i64>,
        /// The rings.
        vertices: Vec<i32>,
    },
}

/// A mesh in plain numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct Raw {
    /// Dimension of the cells.
    pub dim: u8,
    /// Dimension of the space around them.
    pub gdim: u8,
    /// Points, padded to three coordinates.
    pub points: Vec<[f64; 3]>,
    /// Cells.
    pub blocks: Vec<Cells>,
    /// Boundary facets by cell name (`line3`): nodes and tags.
    pub facets: BTreeMap<String, (Vec<i32>, Vec<i32>)>,
    /// Name of tag 1, 2, ...
    pub tags: Vec<String>,
    /// It has hanging nodes.
    pub hanging: bool,
}

/// The names of the sides of the unit square and cube.
pub const SIDES: [&str; 6] = ["left", "right", "bottom", "top", "back", "front"];

/// Name with node count, as a `Mesh` object calls its cells.
fn name(cell: &RefCell, order: u8) -> String {
    let nodes = cell.layout(order).map_or(1, |l| l.len());
    format!("{}{nodes}", cell.name)
}

/// The place of a reference point after vertex `v[0]` went to `at[0]` and
/// the unit steps along the axes to the next ones.
fn affine(at: &[[f64; 3]; 4], x: &[f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| {
        at[0][i]
            + (0..3)
                .map(|a| x[a] * (at[a + 1][i] - at[0][i]))
                .sum::<f64>()
    })
}

fn near(a: &[f64; 3], b: &[f64; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9)
}

/// The ways to put a cell onto itself, as node orders of its order `p`:
/// node `i` of the turned cell is node `map[i]` of the old one. With
/// `mirrored` also those that turn it inside out.
pub fn symmetries(cell: &RefCell, p: u8, mirrored: bool) -> Vec<Vec<usize>> {
    let v = &cell.vertices;
    let (dim, n) = (usize::from(cell.dim), v.len());
    let Some(layout) = cell.layout(p) else {
        return vec![];
    };
    let mut out = Vec::new();
    for k in 0..n.pow(dim as u32 + 1) {
        let mut at = [[0.0; 3]; 4];
        let mut rest = k;
        for x in at.iter_mut().take(dim + 1) {
            *x = v[rest % n];
            rest /= n;
        }
        for a in dim + 1..4 {
            at[a] = at[0];
            at[a][a - 1] += 1.0;
        }
        let e = |a: usize, i: usize| at[a + 1][i] - at[0][i];
        let det = e(0, 0) * (e(1, 1) * e(2, 2) - e(1, 2) * e(2, 1))
            - e(0, 1) * (e(1, 0) * e(2, 2) - e(1, 2) * e(2, 0))
            + e(0, 2) * (e(1, 0) * e(2, 1) - e(1, 1) * e(2, 0));
        if det.abs() < 0.5 || (det < 0.0 && !mirrored) {
            continue;
        }
        let of = |x: &[f64; 3]| {
            let y = affine(&at, x);
            layout.points.iter().position(|z| near(z, &y))
        };
        let corners = v.iter().all(|x| {
            let y = affine(&at, x);
            v.iter().any(|z| near(z, &y))
        });
        if let (true, Some(map)) = (corners, layout.points.iter().map(of).collect()) {
            out.push(map);
        }
    }
    // The cell as it is comes first.
    out.sort();
    out
}

impl Raw {
    /// The mesh as a `Mesh` object in shared memory.
    pub fn object(&self, alloc: &Allocator) -> Result<PxfObject> {
        let reg = RefCellRegistry::builtin();
        let blocks: Vec<Value> = self
            .blocks
            .iter()
            .map(|b| match b {
                Cells::Fixed { cell, order, .. } => {
                    let c = reg.resolve(cell).map(|(id, ..)| reg.get(id).clone());
                    let n = c.map_or(cell.clone(), |c| name(&c, *order));
                    json!({"cell_type": n, "order": order})
                }
                Cells::Poly { .. } => json!({"cell_type": "polygon"}),
            })
            .collect();
        let order = |n: &str| reg.resolve(n).map_or(1, |r| r.1);
        let facets = self.facets.keys();
        let facets = facets.map(|n| json!({"cell_type": n, "order": order(n)}));
        let tags = self.tags.iter().enumerate();
        let tags = tags.map(|(i, n)| ((i + 1).to_string(), json!(n)));
        let meta = json!({
            "dim": self.dim, "gdim": self.gdim, "node_ordering": "pxf-1",
            "cell_blocks": blocks, "facet_blocks": facets.collect::<Vec<_>>(),
            "tag_names": tags.collect::<serde_json::Map<_, _>>(),
            "hanging_faces": self.hanging,
        });
        let mut b = PxfBuilder::of::<types::Mesh>(alloc, meta).shared();
        let n = self.points.len();
        let points = b.array("points", DType::F64, &[n, 3], Some(Unit::ONE))?;
        let mut ints: Vec<(fem_pxf::Slot, &[i32])> = Vec::new();
        let mut longs: Vec<(fem_pxf::Slot, &[i64])> = Vec::new();
        for (i, c) in self.blocks.iter().enumerate() {
            let at = |x: &str| format!("blocks/{i}/{x}");
            match c {
                Cells::Fixed { cell, order, conn } => {
                    let k = reg.resolve(cell).ok();
                    let k = k.and_then(|(id, ..)| Some(reg.get(id).layout(*order)?.len()));
                    let k = k.unwrap_or(1);
                    let s = b.array(&at("connectivity"), DType::I32, &[conn.len() / k, k], None)?;
                    ints.push((s, conn));
                }
                Cells::Poly { offsets, vertices } => {
                    let s = b.array(&at("offsets"), DType::I64, &[offsets.len()], None)?;
                    longs.push((s, offsets));
                    let s = b.array(&at("vertices"), DType::I32, &[vertices.len()], None)?;
                    ints.push((s, vertices));
                }
            }
        }
        for (i, (conn, tags)) in self.facets.values().enumerate() {
            let shape = [tags.len(), conn.len() / tags.len().max(1)];
            let path = |x: &str| format!("facets/{i}/{x}");
            let s = b.array(&path("connectivity"), DType::I32, &shape, None)?;
            ints.push((s, conn));
            let s = b.array(&path("tags"), DType::I32, &[tags.len()], None)?;
            ints.push((s, tags));
        }
        let flat: Vec<f64> = self.points.iter().flatten().copied().collect();
        b.fill_from(points, &flat)?;
        for (s, v) in ints {
            b.fill_from(s, v)?;
        }
        for (s, v) in longs {
            b.fill_from(s, v)?;
        }
        b.finish()
    }

    /// Reads a `Mesh` object of the pack back into numbers.
    pub fn from_object(o: &PxfObject) -> Result<Raw> {
        let m = o.meta();
        let small = |k: &str| m[k].as_u64().unwrap_or(0) as u8;
        let ints = |p: &str| o.array(p)?.to_vec::<i32>();
        let mut blocks = Vec::new();
        for (i, b) in m["cell_blocks"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let n = b["cell_type"].as_str().unwrap_or_default();
            blocks.push(match n {
                "polygon" => Cells::Poly {
                    offsets: o.array(&format!("blocks/{i}/offsets"))?.to_vec()?,
                    vertices: ints(&format!("blocks/{i}/vertices"))?,
                },
                _ => Cells::Fixed {
                    cell: n.trim_end_matches(|c: char| c.is_ascii_digit()).into(),
                    order: b["order"].as_u64().unwrap_or(1) as u8,
                    conn: ints(&format!("blocks/{i}/connectivity"))?,
                },
            });
        }
        let mut facets = BTreeMap::new();
        for (i, b) in m["facet_blocks"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let n = b["cell_type"].as_str().unwrap_or_default().to_string();
            let conn = ints(&format!("facets/{i}/connectivity"))?;
            facets.insert(n, (conn, ints(&format!("facets/{i}/tags"))?));
        }
        let points: Vec<f64> = o.array("points")?.to_vec()?;
        let names = m["tag_names"].as_object();
        let mut tags: Vec<(i32, String)> = names
            .into_iter()
            .flatten()
            .filter_map(|(k, v)| Some((k.parse().ok()?, v.as_str()?.to_string())))
            .collect();
        tags.sort();
        Ok(Raw {
            dim: small("dim"),
            gdim: small("gdim"),
            points: points.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect(),
            blocks,
            facets,
            tags: tags.into_iter().map(|t| t.1).collect(),
            hanging: m["hanging_faces"].as_bool().unwrap_or(false),
        })
    }

    /// How many ways [`Raw::oriented`] turns the cells before it repeats.
    pub fn orientations(&self) -> usize {
        let reg = RefCellRegistry::builtin();
        let of = |b: &Cells| match b {
            Cells::Fixed { cell, .. } => match reg.resolve(cell) {
                Ok((id, ..)) => symmetries(reg.get(id), 1, self.gdim > self.dim).len(),
                Err(_) => 1,
            },
            Cells::Poly { offsets, .. } => offsets
                .windows(2)
                .map(|w| (w[1] - w[0]) as usize)
                .max()
                .unwrap_or(1),
        };
        self.blocks.iter().map(of).max().unwrap_or(1)
    }

    /// The same mesh with its cells turned: cell `c` by symmetry `k + c` of
    /// its reference cell, so neighbours meet in every way over all `k`
    /// (D-024). For odd `k` the points are also numbered from the end.
    pub fn oriented(&self, k: usize) -> Raw {
        let reg = RefCellRegistry::builtin();
        let mut m = self.clone();
        for b in &mut m.blocks {
            match b {
                Cells::Fixed { cell, order, conn } => {
                    let Ok((id, ..)) = reg.resolve(cell) else {
                        continue;
                    };
                    let all = symmetries(reg.get(id), *order, self.gdim > self.dim);
                    let n = all[0].len();
                    for (c, nodes) in conn.chunks_exact_mut(n).enumerate() {
                        let old = nodes.to_vec();
                        let map = if k == 0 {
                            &all[0]
                        } else {
                            &all[(k + c) % all.len()]
                        };
                        for (to, from) in nodes.iter_mut().zip(map) {
                            *to = old[*from];
                        }
                    }
                }
                Cells::Poly { offsets, vertices } => {
                    for (c, w) in offsets.windows(2).enumerate() {
                        let ring = &mut vertices[w[0] as usize..w[1] as usize];
                        let by = if k == 0 { 0 } else { (k + c) % ring.len() };
                        ring.rotate_left(by);
                    }
                }
            }
        }
        if k % 2 == 1 {
            let last = m.points.len() as i32 - 1;
            m.points.reverse();
            let lists = m.blocks.iter_mut().map(|b| match b {
                Cells::Fixed { conn, .. } => conn,
                Cells::Poly { vertices, .. } => vertices,
            });
            let facets = m.facets.values_mut().map(|f| &mut f.0);
            for v in lists.chain(facets).flatten() {
                *v = last - *v;
            }
        }
        m
    }

    /// Finds the facets of only one cell and tags them with `tag`, which
    /// gets their middle; those without a tag are left out.
    fn bounded(mut self, names: &[&str], tag: impl Fn([f64; 3]) -> Option<usize>) -> Raw {
        let reg = RefCellRegistry::builtin();
        let mut seen: BTreeMap<Vec<i32>, (usize, String, Vec<i32>)> = BTreeMap::new();
        let mut see = |corners: Vec<i32>, name: String, nodes: Vec<i32>| {
            let mut key = corners;
            key.sort();
            seen.entry(key).or_insert((0, name, nodes)).0 += 1;
        };
        for b in &self.blocks {
            match b {
                Cells::Fixed { cell, order, conn } => {
                    let Ok((id, ..)) = reg.resolve(cell) else {
                        continue;
                    };
                    let cell = reg.get(id);
                    let layout = cell.layout(*order).expect("a built-in order");
                    let ends: Vec<Vec<usize>> = match cell.dim {
                        1 => vec![vec![0], vec![1]],
                        d => {
                            let of = |e: &[u8]| e.iter().map(|v| usize::from(*v)).collect();
                            cell.sub_entities(d - 1).iter().map(|e| of(e)).collect()
                        }
                    };
                    for nodes in conn.chunks_exact(layout.len()) {
                        for f in &ends {
                            let ty = match (cell.dim, f.len()) {
                                (1, _) => CellTypeId::POINT,
                                (2, _) => CellTypeId::LINE,
                                (_, 3) => CellTypeId::TRI,
                                _ => CellTypeId::QUAD,
                            };
                            let ty = reg.get(ty);
                            let at = |i: usize| cell.vertices[f[i.min(f.len() - 1)]];
                            let frame = [at(0), at(1), at(2), at(0)];
                            let on = |x: &[f64; 3]| {
                                let y = affine(&frame, x);
                                let k = layout.points.iter().position(|z| near(z, &y));
                                nodes[k.expect("a node of the cell")]
                            };
                            let all = match ty.layout(*order) {
                                Some(l) => l.points.iter().map(on).collect(),
                                None => vec![on(&[0.0; 3])],
                            };
                            let corner = |v: &usize| on_vertex(layout, nodes, *v);
                            see(f.iter().map(corner).collect(), name(ty, *order), all);
                        }
                    }
                }
                Cells::Poly { offsets, vertices } => {
                    for w in offsets.windows(2) {
                        let ring = &vertices[w[0] as usize..w[1] as usize];
                        for i in 0..ring.len() {
                            let e = vec![ring[i], ring[(i + 1) % ring.len()]];
                            see(e.clone(), "line2".into(), e);
                        }
                    }
                }
            }
        }
        self.tags = names.iter().map(|n| n.to_string()).collect();
        for (corners, (_, name, nodes)) in seen.into_iter().filter(|(_, f)| f.0 == 1) {
            let sum = |i: usize| {
                corners
                    .iter()
                    .map(|v| self.points[*v as usize][i])
                    .sum::<f64>()
            };
            let mid = [0, 1, 2].map(|i| sum(i) / corners.len() as f64);
            if let Some(t) = tag(mid) {
                let f = self.facets.entry(name).or_default();
                f.0.extend(nodes);
                f.1.push(t as i32 + 1);
            }
        }
        self
    }
}

fn on_vertex(layout: &fem_mesh::NodeLayout, nodes: &[i32], v: usize) -> i32 {
    nodes[usize::from(layout.vertex_nodes[v])]
}

/// The side of the unit box a point lies on.
fn side(dim: usize) -> impl Fn([f64; 3]) -> Option<usize> {
    move |x| {
        let on = |a: usize| {
            let at = |y: f64| (x[a] - y).abs() < 1e-9;
            match (at(0.0), at(1.0)) {
                (true, _) => Some(2 * a),
                (_, true) => Some(2 * a + 1),
                _ => None,
            }
        };
        (0..dim).find_map(on)
    }
}

/// Moves the points inside the unit box, not those on its sides.
fn bend(dim: usize, x: [f64; 3]) -> [f64; 3] {
    let bump: f64 = (0..dim).map(|a| 4.0 * x[a] * (1.0 - x[a])).product();
    let by = [0.11, -0.07, 0.05];
    [0, 1, 2].map(|a| if a < dim { x[a] + by[a] * bump } else { x[a] })
}

/// Cuts every box of an `n^dim` grid of the unit box into cells, given by
/// their corners: grid points, or the middle of the box.
fn grid(dim: usize, n: usize, distorted: bool, mut cut: impl FnMut(&Box8) -> Cut) -> Raw {
    let m = if dim == 3 { n } else { 0 };
    let side_of = |v: usize| v as f64 / n as f64;
    let mut points = Vec::new();
    for k in 0..=m {
        for j in 0..=n {
            for i in 0..=n {
                let z = if dim == 3 { side_of(k) } else { 0.0 };
                points.push([side_of(i), side_of(j), z]);
            }
        }
    }
    let mut blocks: BTreeMap<&'static str, Vec<i32>> = BTreeMap::new();
    for k in 0..m.max(1) {
        for j in 0..n {
            for i in 0..n {
                let id = |c: usize| {
                    let (i, j, k) = (i + (c & 1), j + (c >> 1 & 1), k + (c >> 2));
                    (i + (n + 1) * (j + (n + 1) * k)) as i32
                };
                let b = Box8 {
                    at: [i, j, k],
                    corners: std::array::from_fn(|c| if c < 1 << dim { id(c) } else { 0 }),
                    middle: points.len() as i32,
                };
                let c = cut(&b);
                if c.middle {
                    points.push([i, j, k].map(|v| (v as f64 + 0.5) / n as f64));
                }
                for (cell, v) in c.cells {
                    blocks.entry(cell).or_default().extend(v);
                }
            }
        }
    }
    if distorted {
        points.iter_mut().for_each(|x| *x = bend(dim, *x));
    }
    let raw = Raw {
        dim: dim as u8,
        gdim: dim as u8,
        points,
        blocks: blocks
            .into_iter()
            .map(|(cell, conn)| Cells::Fixed {
                cell: cell.into(),
                order: 1,
                conn,
            })
            .collect(),
        facets: BTreeMap::new(),
        tags: vec![],
        hanging: false,
    };
    raw.bounded(&SIDES[..2 * dim], side(dim))
}

struct Box8 {
    at: [usize; 3],
    /// Lexicographic, like the vertices of a hex.
    corners: [i32; 8],
    /// The number the middle point would get.
    middle: i32,
}

#[derive(Default)]
struct Cut {
    cells: Vec<(&'static str, Vec<i32>)>,
    middle: bool,
}

/// The unit square with `n * n` boxes of `tri` or `quad` cells.
pub fn square(cell: &str, n: usize, distorted: bool) -> Raw {
    let tri = cell == "tri";
    grid(2, n, distorted, |b| {
        let c = b.corners;
        let cells = match tri {
            true => vec![
                ("tri", vec![c[0], c[1], c[3]]),
                ("tri", vec![c[0], c[3], c[2]]),
            ],
            false => vec![("quad", c[..4].to_vec())],
        };
        Cut {
            cells,
            middle: false,
        }
    })
}

/// The faces of a box: corners in tensor order, and whether the normal of
/// that order points inwards.
const FACES: [([usize; 4], bool); 6] = [
    ([0, 1, 2, 3], true),
    ([4, 5, 6, 7], false),
    ([0, 1, 4, 5], false),
    ([2, 3, 6, 7], true),
    ([0, 2, 4, 6], true),
    ([1, 3, 5, 7], false),
];

/// The unit cube with `n^3` boxes of `tet`, `hex`, `wedge` or `pyramid`
/// cells; `mixed` has hexes below, tets above and pyramids between them.
pub fn cube(cell: &str, n: usize, distorted: bool) -> Raw {
    let half = n / 2;
    grid(3, n, distorted, |b| {
        let c = b.corners;
        let of = |v: &[usize]| v.iter().map(|i| c[*i]).collect::<Vec<i32>>();
        let mut out = Cut::default();
        // A pyramid from each face to the middle, or two tets.
        let mut fan = |pyramid: &dyn Fn(usize) -> bool| {
            out.middle = true;
            for (f, (v, inward)) in FACES.iter().enumerate() {
                let v = match inward {
                    true => *v,
                    false => [v[1], v[0], v[3], v[2]],
                };
                let v = v.map(|i| c[i]);
                if pyramid(f) {
                    let base = [v[0], v[1], v[2], v[3], b.middle];
                    out.cells.push(("pyramid", base.to_vec()));
                    continue;
                }
                // Both boxes at a face cut it from its lowest corner.
                let low = (0..4).min_by_key(|i| v[*i]).unwrap_or(0);
                let halves = match low {
                    0 | 3 => [[0, 1, 3], [0, 3, 2]],
                    _ => [[0, 1, 2], [1, 3, 2]],
                };
                for t in halves {
                    let t = t.map(|i| v[i]);
                    out.cells.push(("tet", vec![t[0], t[1], t[2], b.middle]));
                }
            }
        };
        match cell {
            "hex" => out.cells.push(("hex", c.to_vec())),
            "wedge" => {
                out.cells.push(("wedge", of(&[0, 1, 3, 4, 5, 7])));
                out.cells.push(("wedge", of(&[0, 3, 2, 4, 7, 6])));
            }
            "pyramid" => fan(&|_| true),
            "mixed" if b.at[2] < half => out.cells.push(("hex", c.to_vec())),
            "mixed" => fan(&|f| f == 0 && b.at[2] == half),
            // Around the main diagonal, one per order of the axes.
            _ => {
                let turns = [[1, 3], [2, 6], [4, 5], [3, 2], [5, 1], [6, 4]];
                let tets = turns.map(|[a, b]| ("tet", of(&[0, a, b, 7])));
                out.cells.extend(tets);
            }
        }
        out
    })
}

/// The unit square in quads, where one of four is cut into four smaller
/// ones: two of its sides have a hanging node (D-078).
pub fn hanging() -> Raw {
    let mut points: Vec<[f64; 3]> = Vec::new();
    let mut conn = Vec::new();
    let mut quad = |x: f64, y: f64, h: f64| {
        for c in 0..4 {
            let p = [x + h * f64::from(c & 1), y + h * f64::from(c >> 1), 0.0];
            let known = points.iter().position(|q| near(q, &p));
            let id = known.unwrap_or_else(|| {
                points.push(p);
                points.len() - 1
            });
            conn.push(id as i32);
        }
    };
    quad(0.0, 0.0, 0.5);
    quad(0.5, 0.0, 0.5);
    quad(0.0, 0.5, 0.5);
    for (i, j) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        quad(0.5 + 0.25 * f64::from(i), 0.5 + 0.25 * f64::from(j), 0.25);
    }
    let raw = Raw {
        dim: 2,
        gdim: 2,
        points,
        blocks: vec![Cells::Fixed {
            cell: "quad".into(),
            order: 1,
            conn,
        }],
        facets: BTreeMap::new(),
        tags: vec![],
        hanging: true,
    };
    raw.bounded(&SIDES[..4], side(2))
}

/// A quarter of the ring between the radii 1 and 2, in six-node triangles
/// (P2): the points are on circles, the edges between them parabolas.
pub fn annulus(n: usize) -> Raw {
    let (nr, nt) = (2 * n, 4 * n);
    let id = |i: usize, j: usize| (i + (nr + 1) * j) as i32;
    let mut points = Vec::new();
    for j in 0..=nt {
        let a = std::f64::consts::FRAC_PI_2 * j as f64 / nt as f64;
        // The axes exactly.
        let (s, c) = match j {
            0 => (0.0, 1.0),
            j if j == nt => (1.0, 0.0),
            _ => a.sin_cos(),
        };
        points.extend((0..=nr).map(|i| {
            let r = 1.0 + i as f64 / nr as f64;
            [r * c, r * s, 0.0]
        }));
    }
    let reg = RefCellRegistry::builtin();
    let layout = reg.get(CellTypeId::TRI).layout(2).expect("built in");
    let mut conn = Vec::new();
    for j in (0..nt).step_by(2) {
        for i in (0..nr).step_by(2) {
            for t in [[[0, 0], [2, 0], [2, 2]], [[0, 0], [2, 2], [0, 2]]] {
                conn.extend(layout.points.iter().map(|x| {
                    let w = [1.0 - x[0] - x[1], x[0], x[1]];
                    let at = |a: usize| (0..3).map(|v| w[v] * f64::from(t[v][a])).sum::<f64>();
                    id(i + at(0).round() as usize, j + at(1).round() as usize)
                }));
            }
        }
    }
    let raw = Raw {
        dim: 2,
        gdim: 2,
        points,
        blocks: vec![Cells::Fixed {
            cell: "tri".into(),
            order: 2,
            conn,
        }],
        facets: BTreeMap::new(),
        tags: vec![],
        hanging: false,
    };
    raw.bounded(&["inner", "outer", "bottom", "left"], |x| {
        let r = x[0].hypot(x[1]);
        Some(match (x[0].abs() < 1e-9, x[1].abs() < 1e-9) {
            (_, true) => 2,
            (true, _) => 3,
            _ if r < 1.5 => 0,
            _ => 1,
        })
    })
}

/// A quarter of a cylinder of radius 1 and height 1, as `n * n` flat quads
/// in space.
pub fn shell(n: usize) -> Raw {
    let mut m = square("quad", n, false);
    for p in &mut m.points {
        let (s, c) = (std::f64::consts::FRAC_PI_2 * p[0]).sin_cos();
        *p = [c, s, p[1]];
    }
    m.gdim = 3;
    m.facets.clear();
    m.bounded(&["left", "right", "bottom", "top"], |x| {
        Some(match () {
            () if x[1].abs() < 1e-9 => 0,
            () if x[0].abs() < 1e-9 => 1,
            () if x[2].abs() < 1e-9 => 2,
            () => 3,
        })
    })
}

/// The unit square as a brick wall of `n` rows: polygons with up to six
/// corners, some of them on a straight side (D-021).
pub fn bricks(n: usize) -> Raw {
    // Where the joints of a row are, in halves of a brick.
    let joints = |row: usize| -> Vec<usize> {
        let mut v = vec![0];
        v.extend((0..n).map(|b| 2 * b + 2 - row % 2).filter(|j| *j < 2 * n));
        v.push(2 * n);
        v.dedup();
        v
    };
    // The points on the line under row `j`.
    let line = |j: usize| -> Vec<usize> {
        let mut v = Vec::new();
        if j > 0 {
            v.extend(joints(j - 1));
        }
        if j < n {
            v.extend(joints(j));
        }
        v.sort();
        v.dedup();
        v
    };
    let mut points = Vec::new();
    let mut id = BTreeMap::new();
    for j in 0..=n {
        for i in line(j) {
            id.insert((i, j), points.len() as i32);
            let x = i as f64 / (2 * n) as f64;
            points.push([x, j as f64 / n as f64, 0.0]);
        }
    }
    let (mut offsets, mut vertices) = (vec![0], Vec::new());
    for j in 0..n {
        for w in joints(j).windows(2) {
            let on = |l: usize| line(l).into_iter().filter(|i| (w[0]..=w[1]).contains(i));
            vertices.extend(on(j).map(|i| id[&(i, j)]));
            let above: Vec<usize> = on(j + 1).collect();
            vertices.extend(above.iter().rev().map(|i| id[&(*i, j + 1)]));
            offsets.push(vertices.len() as i64);
        }
    }
    let raw = Raw {
        dim: 2,
        gdim: 2,
        points,
        blocks: vec![Cells::Poly { offsets, vertices }],
        facets: BTreeMap::new(),
        tags: vec![],
        hanging: false,
    };
    raw.bounded(&SIDES[..4], side(2))
}

/// One turn of a helix of radius 1 and rise 1, as `n` straight lines.
pub fn wire(n: usize) -> Raw {
    let points = (0..=n).map(|i| {
        let s = i as f64 / n as f64;
        let (y, x) = (2.0 * std::f64::consts::PI * s).sin_cos();
        [x, y, s]
    });
    let raw = Raw {
        dim: 1,
        gdim: 3,
        points: points.collect(),
        blocks: vec![Cells::Fixed {
            cell: "line".into(),
            order: 1,
            conn: (0..n as i32).flat_map(|i| [i, i + 1]).collect(),
        }],
        facets: BTreeMap::new(),
        tags: vec![],
        hanging: false,
    };
    raw.bounded(&["start", "end"], |x| Some(usize::from(x[2] > 0.5)))
}
