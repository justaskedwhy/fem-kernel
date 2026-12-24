//! Reference cells (D-042): the built-in ones, module-registered ones from
//! a `RefCell/1.0` descriptor, and the pxf-1 node layout of each order.
//!
//! Local numbering conventions (pxf-1, D-017):
//!
//! - Quads, hexes and wedges are tensor products. Their vertices are
//!   numbered lexicographically, x fastest: a quad's vertices are
//!   (0,0), (1,0), (0,1), (1,1). A wedge is a triangle times a line: vertices
//!   0, 1, 2 at z = 0 and 3, 4, 5 at z = 1.
//! - Triangles and tetrahedra are hierarchical: vertices first, then edge
//!   nodes edge by edge, then face nodes, then interior nodes.
//! - A cell's edges are listed as sorted vertex pairs, in sorted order; its
//!   faces as vertex lists, in sorted order. A 4-vertex face is written in
//!   tensor order (a, b, c, d with a->b the first axis and a->c the second),
//!   so walking around it goes a, b, d, c.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};

use serde::Deserialize;
use smallvec::SmallVec;

use crate::{MeshError, Result, polygon};

/// Small id for a reference cell type: index into the registry.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, PartialOrd, Ord)]
pub struct CellTypeId(pub u16);

impl CellTypeId {
    /// A point (0D).
    pub const POINT: CellTypeId = CellTypeId(0);
    /// A line segment [0, 1].
    pub const LINE: CellTypeId = CellTypeId(1);
    /// The triangle (0,0), (1,0), (0,1).
    pub const TRI: CellTypeId = CellTypeId(2);
    /// The square [0, 1]^2.
    pub const QUAD: CellTypeId = CellTypeId(3);
    /// The unit tetrahedron.
    pub const TET: CellTypeId = CellTypeId(4);
    /// The cube [0, 1]^3.
    pub const HEX: CellTypeId = CellTypeId(5);
    /// Triangle times [0, 1].
    pub const WEDGE: CellTypeId = CellTypeId(6);
    /// Square base [0, 1]^2 with apex (0, 0, 1).
    pub const PYRAMID: CellTypeId = CellTypeId(7);
}

/// How a shared edge or face reports its orientation to elements (D-024).
#[derive(Copy, Clone, Eq, PartialEq, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrientRule {
    /// Edges: reversed when the cell lists them high-to-low. Faces: the
    /// code is `2 * r + s`, where `r` is the position of the lowest global
    /// vertex walking around the face and `s` is 1 when the next vertex is
    /// larger than the previous one.
    #[default]
    LowestVertex,
}

/// The pxf-1 nodes of one polynomial order of a cell.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeLayout {
    /// Polynomial order.
    pub order: u8,
    /// Reference coordinates of every node, in pxf-1 order.
    pub points: Vec<[f64; 3]>,
    /// For every node: entity dimension and local entity number.
    pub entity: Vec<(u8, u16)>,
    /// Node number of each vertex.
    pub vertex_nodes: Vec<u16>,
    /// Per dimension, per local entity: its nodes in pxf-1 order.
    pub entity_nodes: [Vec<Vec<u16>>; 4],
}

impl NodeLayout {
    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// True for a layout without nodes (never for a valid cell).
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

/// A reference cell, built in or from a `RefCell/1.0` descriptor.
#[derive(Clone, Debug)]
pub struct RefCell {
    /// `"hex"`, `"wedge"`, `"org.example.pyramid5"`.
    pub name: String,
    /// Topological dimension.
    pub dim: u8,
    /// Reference coordinates of the vertices.
    pub vertices: Vec<[f64; 3]>,
    /// Edges, faces and 3D cells as local vertex lists: `entities[d - 1]`
    /// holds the entities of dimension `d`, and the one of dimension `dim`
    /// is the cell itself.
    pub entities: [Vec<SmallVec<[u8; 8]>>; 3],
    /// Orientation rule (D-024).
    pub orient: OrientRule,
    /// pxf-1 node layout per order: `orders[p - 1]` is order `p`.
    pub orders: Vec<NodeLayout>,
    /// Permutation from VTK node order to pxf-1, for registered cells.
    pub vtk_map: Option<Vec<u16>>,
    /// Permutation from Gmsh node order to pxf-1, for registered cells.
    pub gmsh_map: Option<Vec<u16>>,
    /// The built-in cell a registered one has the shape of.
    pub like: Option<Like>,
    /// Module that has quadrature rules for this cell (D-042).
    pub quadrature: Option<String>,
}

/// A registered cell that is a built-in one under another name, perhaps
/// with its vertices in another order.
#[derive(Clone, Debug, PartialEq)]
pub struct Like {
    /// The built-in cell.
    pub cell: String,
    /// `vertices[v]`: the registered cell's number for its vertex `v`.
    pub vertices: Vec<u16>,
}

/// Highest Lagrange order with a built-in node layout.
pub const MAX_ORDER: u8 = 8;

type Ent = SmallVec<[u8; 8]>;

fn ents(lists: &[&[u8]]) -> Vec<Ent> {
    lists.iter().map(|l| Ent::from_slice(l)).collect()
}

impl RefCell {
    /// Local vertex lists of the sub-entities of dimension `d` (`d` below
    /// the cell's dimension), or the cell itself for `d == dim`.
    pub fn sub_entities(&self, d: u8) -> &[Ent] {
        match d {
            1..=3 => &self.entities[d as usize - 1],
            _ => &[],
        }
    }

    /// Number of sub-entities of dimension `d` (vertices for `d = 0`).
    pub fn count(&self, d: u8) -> usize {
        if d == 0 {
            self.vertices.len()
        } else {
            self.sub_entities(d).len()
        }
    }

    /// The built-in cell with this shape, which gives the polynomials and
    /// the quadrature; the cell's own name when there is none.
    pub fn shape(&self) -> &str {
        self.like.as_ref().map_or(&self.name, |l| &l.cell)
    }

    /// Finds the built-in cell with the same vertices, edges and faces.
    fn find_like(&self, builtin: &RefCellRegistry) -> Option<Like> {
        let same = |c: &Arc<RefCell>| -> Option<Like> {
            if c.dim != self.dim || c.num_vertices() != self.num_vertices() {
                return None;
            }
            let own = |x: &[f64; 3]| self.vertices.iter().position(|y| dist(x, y) < 1e-12);
            let vertices: Vec<u16> = c
                .vertices
                .iter()
                .map(|x| own(x).map(|i| i as u16))
                .collect::<Option<_>>()?;
            // The same sets of vertices in every dimension.
            let sets = |r: &RefCell, d: u8, to: &dyn Fn(u8) -> u16| {
                let set = |e: &Ent| e.iter().map(|v| to(*v)).collect();
                let all = r.sub_entities(d).iter().map(set);
                all.collect::<BTreeSet<BTreeSet<u16>>>()
            };
            let renamed = |v: u8| vertices[v as usize];
            let equal = (1..self.dim).all(|d| sets(c, d, &renamed) == sets(self, d, &u16::from));
            equal.then(|| Like {
                cell: c.name.clone(),
                vertices: vertices.clone(),
            })
        };
        builtin.cells.iter().find_map(same)
    }

    /// Number of vertices.
    pub fn num_vertices(&self) -> usize {
        self.vertices.len()
    }

    /// The node layout of order `p`, if this cell has one.
    pub fn layout(&self, order: u8) -> Option<&NodeLayout> {
        (order >= 1)
            .then(|| self.orders.get(order as usize - 1))
            .flatten()
    }

    /// Order whose layout has `nodes` nodes.
    pub fn order_with_nodes(&self, nodes: usize) -> Option<u8> {
        self.orders
            .iter()
            .find(|l| l.len() == nodes)
            .map(|l| l.order)
    }

    fn builtin(
        name: &str,
        dim: u8,
        vertices: Vec<[f64; 3]>,
        edges: &[&[u8]],
        faces: &[&[u8]],
    ) -> RefCell {
        let n = vertices.len() as u8;
        let all: Vec<u8> = (0..n).collect();
        let mut entities: [Vec<Ent>; 3] = [ents(edges), ents(faces), vec![]];
        if dim >= 1 {
            entities[dim as usize - 1] = vec![Ent::from_slice(&all)];
        }
        let mut cell = RefCell {
            name: name.to_string(),
            dim,
            vertices,
            entities,
            orient: OrientRule::LowestVertex,
            orders: Vec::new(),
            vtk_map: None,
            gmsh_map: None,
            like: None,
            quadrature: None,
        };
        let max = if name == "point" { 1 } else { MAX_ORDER };
        cell.orders = (1..=max).map(|p| cell.make_layout(p)).collect();
        cell
    }

    /// Builds a cell from a `RefCell/1.0` descriptor (an object or its meta)
    /// and runs the descriptor checks: entity closure, Euler
    /// characteristic, maps are permutations (D-042).
    pub fn from_descriptor(desc: &serde_json::Value) -> Result<RefCell> {
        #[derive(Deserialize)]
        struct Entities {
            #[serde(default)]
            edges: Vec<Vec<u8>>,
            #[serde(default)]
            faces: Vec<Vec<u8>>,
        }
        #[derive(Deserialize)]
        struct Desc {
            name: String,
            dim: u8,
            vertices: Vec<Vec<f64>>,
            entities: Entities,
            #[serde(default)]
            orient: OrientRule,
            #[serde(default)]
            vtk_map: Option<Vec<u16>>,
            #[serde(default)]
            gmsh_map: Option<Vec<u16>>,
            #[serde(default)]
            quadrature: Option<String>,
        }
        let name = desc
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("<unnamed>")
            .to_string();
        let bad = |check: String| MeshError::RefCellInvalid {
            name: name.clone(),
            check,
        };
        let d: Desc =
            serde_json::from_value(desc.clone()).map_err(|e| bad(format!("descriptor: {e}")))?;
        if d.dim > 3 {
            return Err(bad("dimension above 3".into()));
        }
        let nv = d.vertices.len();
        if !(1..=64).contains(&nv) {
            return Err(bad(format!("{nv} vertices (1 to 64 allowed)")));
        }
        let mut vertices = Vec::with_capacity(nv);
        for v in &d.vertices {
            if v.len() != d.dim.max(1) as usize {
                return Err(bad(format!(
                    "vertex {v:?} has {} coordinates, expected {}",
                    v.len(),
                    d.dim
                )));
            }
            let mut p = [0.0; 3];
            p[..v.len()].copy_from_slice(v);
            vertices.push(p);
        }
        for (what, lists) in [("edge", &d.entities.edges), ("face", &d.entities.faces)] {
            for l in lists.iter() {
                if l.iter().any(|&v| v as usize >= nv) {
                    return Err(bad(format!(
                        "{what} {l:?} names a vertex that does not exist"
                    )));
                }
                let mut s = l.clone();
                s.sort_unstable();
                s.dedup();
                if s.len() != l.len() {
                    return Err(bad(format!("{what} {l:?} repeats a vertex")));
                }
            }
        }
        // Entity closure: every face's sides are edges.
        let edge_set: std::collections::HashSet<(u8, u8)> = d
            .entities
            .edges
            .iter()
            .map(|e| (e[0].min(e[1]), e[0].max(e[1])))
            .collect();
        if edge_set.len() != d.entities.edges.len() {
            return Err(bad("an edge is listed twice".into()));
        }
        for f in &d.entities.faces {
            for (a, b) in face_sides(f) {
                if !edge_set.contains(&(a.min(b), a.max(b))) {
                    return Err(bad(format!(
                        "entity closure: side ({a}, {b}) of face {f:?} is not an edge"
                    )));
                }
            }
        }
        // Euler characteristic of a ball: V - E + F - C = 1.
        let (e, f) = (d.entities.edges.len() as i64, d.entities.faces.len() as i64);
        let chi = match d.dim {
            0 => nv as i64,
            1 => nv as i64 - 1,
            2 => nv as i64 - e + 1 - f,
            _ => nv as i64 - e + f - 1,
        };
        if chi != 1 {
            return Err(bad(format!(
                "Euler characteristic V - E + F - C = {chi}, expected 1"
            )));
        }
        for (what, m) in [("vtk_map", &d.vtk_map), ("gmsh_map", &d.gmsh_map)] {
            if let Some(m) = m {
                let mut s = m.clone();
                s.sort_unstable();
                if s != (0..nv as u16).collect::<Vec<_>>() {
                    return Err(bad(format!("{what} is not a permutation of 0..{nv}")));
                }
            }
        }
        let sort = |v: Vec<Vec<u8>>| -> Vec<Ent> {
            let mut out: Vec<Ent> = v
                .into_iter()
                .map(|mut l| {
                    if l.len() == 2 {
                        l.sort_unstable();
                    }
                    Ent::from_vec(l)
                })
                .collect();
            out.sort();
            out
        };
        let all: Vec<u8> = (0..nv as u8).collect();
        let mut entities = [sort(d.entities.edges), sort(d.entities.faces), vec![]];
        if d.dim >= 1 {
            entities[d.dim as usize - 1] = vec![Ent::from_slice(&all)];
        }
        let mut cell = RefCell {
            name: d.name,
            dim: d.dim,
            vertices,
            entities,
            orient: d.orient,
            orders: Vec::new(),
            vtk_map: d.vtk_map,
            gmsh_map: d.gmsh_map,
            like: None,
            quadrature: d.quadrature,
        };
        cell.like = cell.find_like(&RefCellRegistry::builtin());
        cell.orders = vec![cell.vertex_layout()];
        // Elements of higher order need the nodes of the shape.
        if cell.like.is_some() {
            cell.orders.extend(
                (2..=MAX_ORDER)
                    .map(|p| cell.make_layout(p))
                    .collect::<Vec<_>>(),
            );
        }
        Ok(cell)
    }

    /// A cell whose only nodes are its vertices.
    pub(crate) fn of_vertices(
        name: String,
        dim: u8,
        vertices: Vec<[f64; 3]>,
        entities: [Vec<Ent>; 3],
    ) -> RefCell {
        let mut cell = RefCell {
            name,
            dim,
            vertices,
            entities,
            orient: OrientRule::LowestVertex,
            orders: Vec::new(),
            vtk_map: None,
            gmsh_map: None,
            like: None,
            quadrature: None,
        };
        cell.orders = vec![cell.vertex_layout()];
        cell
    }

    /// The nodes of a registered cell in a mesh are its vertices.
    fn vertex_layout(&self) -> NodeLayout {
        let nv = self.vertices.len();
        let mut layout = NodeLayout {
            order: 1,
            points: self.vertices.clone(),
            entity: (0..nv as u16).map(|v| (0, v)).collect(),
            vertex_nodes: (0..nv as u16).collect(),
            entity_nodes: Default::default(),
        };
        layout.entity_nodes[0] = (0..nv as u16).map(|v| vec![v]).collect();
        for dd in 1..=self.dim {
            layout.entity_nodes[dd as usize] = vec![Vec::new(); self.count(dd)];
        }
        layout
    }

    /// Generates the pxf-1 layout of order `p` for the shape of a built-in
    /// cell.
    fn make_layout(&self, p: u8) -> NodeLayout {
        let pts = match self.shape() {
            "point" => vec![[0.0; 3]],
            "line" | "quad" | "hex" => tensor_points(self.dim, p),
            "wedge" => {
                let mut out = Vec::new();
                for k in 0..=p {
                    for [x, y, _] in tri_lex(p) {
                        out.push([x, y, f64::from(k) / f64::from(p)]);
                    }
                }
                out
            }
            "pyramid" => {
                // Layers in z from the base up, each a square grid that
                // shrinks towards the apex, i fastest (the wedge's layered
                // tensor order).
                let pf = f64::from(p);
                let mut out = Vec::new();
                for k in 0..=p {
                    for j in 0..=p - k {
                        for i in 0..=p - k {
                            out.push([f64::from(i) / pf, f64::from(j) / pf, f64::from(k) / pf]);
                        }
                    }
                }
                out
            }
            _ => self.hierarchical_points(p),
        };
        self.classify_all(p, pts)
    }

    fn hierarchical_points(&self, p: u8) -> Vec<[f64; 3]> {
        let pf = f64::from(p);
        let mut out = self.vertices.clone();
        let lerp = |a: [f64; 3], b: [f64; 3], t: f64| -> [f64; 3] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };
        for e in &self.entities[0] {
            let (a, b) = (self.vertices[e[0] as usize], self.vertices[e[1] as usize]);
            for i in 1..p {
                out.push(lerp(a, b, f64::from(i) / pf));
            }
        }
        let tri_interior = |a: [f64; 3], b: [f64; 3], c: [f64; 3], out: &mut Vec<[f64; 3]>| {
            for j in 1..p {
                for i in 1..p {
                    if i + j < p {
                        let (s, t) = (f64::from(i) / pf, f64::from(j) / pf);
                        out.push([
                            a[0] + (b[0] - a[0]) * s + (c[0] - a[0]) * t,
                            a[1] + (b[1] - a[1]) * s + (c[1] - a[1]) * t,
                            a[2] + (b[2] - a[2]) * s + (c[2] - a[2]) * t,
                        ]);
                    }
                }
            }
        };
        if self.dim == 2 {
            tri_interior(
                self.vertices[0],
                self.vertices[1],
                self.vertices[2],
                &mut out,
            );
        } else if self.dim == 3 {
            for f in &self.entities[1] {
                let v = |i: usize| self.vertices[f[i] as usize];
                tri_interior(v(0), v(1), v(2), &mut out);
            }
            for k in 1..p {
                for j in 1..p {
                    for i in 1..p {
                        if i + j + k < p {
                            out.push([f64::from(i) / pf, f64::from(j) / pf, f64::from(k) / pf]);
                        }
                    }
                }
            }
        }
        out
    }

    /// Assigns every node to the smallest entity that contains it.
    fn classify_all(&self, p: u8, points: Vec<[f64; 3]>) -> NodeLayout {
        let mut entity_nodes: [Vec<Vec<u16>>; 4] = Default::default();
        for d in 0..=self.dim {
            entity_nodes[d as usize] = vec![Vec::new(); self.count(d)];
        }
        let mut entity = Vec::with_capacity(points.len());
        let mut vertex_nodes = vec![0u16; self.vertices.len()];
        for (n, x) in points.iter().enumerate() {
            let (d, i) = self.classify(x);
            entity.push((d, i));
            entity_nodes[d as usize][i as usize].push(n as u16);
            if d == 0 {
                vertex_nodes[i as usize] = n as u16;
            }
        }
        NodeLayout {
            order: p,
            points,
            entity,
            vertex_nodes,
            entity_nodes,
        }
    }

    fn classify(&self, x: &[f64; 3]) -> (u8, u16) {
        const TOL: f64 = 1e-10;
        for (i, v) in self.vertices.iter().enumerate() {
            if dist(x, v) < TOL {
                return (0, i as u16);
            }
        }
        if self.dim >= 2 {
            for (i, e) in self.entities[0].iter().enumerate() {
                let (a, b) = (&self.vertices[e[0] as usize], &self.vertices[e[1] as usize]);
                if (dist(a, x) + dist(x, b) - dist(a, b)).abs() < TOL {
                    return (1, i as u16);
                }
            }
        }
        if self.dim == 3 {
            for (i, f) in self.entities[1].iter().enumerate() {
                let v = |k: usize| &self.vertices[f[k] as usize];
                let inside = if f.len() == 3 {
                    in_triangle(x, v(0), v(1), v(2))
                } else {
                    in_triangle(x, v(0), v(1), v(3)) || in_triangle(x, v(0), v(3), v(2))
                };
                if inside {
                    return (2, i as u16);
                }
            }
        }
        (self.dim, 0)
    }
}

/// The sides of a face, walking around it (4-vertex faces in tensor order).
pub(crate) fn face_sides(f: &[u8]) -> Vec<(u8, u8)> {
    let ring: Vec<u8> = if f.len() == 4 {
        vec![f[0], f[1], f[3], f[2]]
    } else {
        f.to_vec()
    };
    (0..ring.len())
        .map(|i| (ring[i], ring[(i + 1) % ring.len()]))
        .collect()
}

fn dist(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// True if `x` lies in the closed triangle `abc` (in 3D, on its plane).
fn in_triangle(x: &[f64; 3], a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> bool {
    const TOL: f64 = 1e-10;
    let n = cross(sub(b, a), sub(c, a));
    let nn = dot(n, n);
    if nn == 0.0 || dot(sub(x, a), n).abs() > TOL * nn.sqrt() {
        return false;
    }
    let w1 = dot(cross(sub(b, x), sub(c, x)), n) / nn;
    let w2 = dot(cross(sub(c, x), sub(a, x)), n) / nn;
    let w3 = 1.0 - w1 - w2;
    w1 >= -TOL && w2 >= -TOL && w3 >= -TOL
}

fn tensor_points(dim: u8, p: u8) -> Vec<[f64; 3]> {
    let pf = f64::from(p);
    let n = p as usize + 1;
    let count = n.pow(dim as u32);
    (0..count)
        .map(|idx| {
            let mut x = [0.0; 3];
            let mut r = idx;
            for c in x.iter_mut().take(dim as usize) {
                *c = (r % n) as f64 / pf;
                r /= n;
            }
            x
        })
        .collect()
}

/// Triangle nodes of order p in lexicographic order (y outer, x inner).
fn tri_lex(p: u8) -> Vec<[f64; 3]> {
    let pf = f64::from(p);
    let mut out = Vec::new();
    for j in 0..=p {
        for i in 0..=(p - j) {
            out.push([f64::from(i) / pf, f64::from(j) / pf, 0.0]);
        }
    }
    out
}

/// All reference cells the kernel knows: the built-in ones and those
/// modules registered.
#[derive(Clone, Debug)]
pub struct RefCellRegistry {
    cells: Vec<Arc<RefCell>>,
    by_name: HashMap<String, CellTypeId>,
}

/// Names accepted for the built-in cells, besides their own.
const ALIASES: &[(&str, &str)] = &[
    ("vertex", "point"),
    ("triangle", "tri"),
    ("quadrilateral", "quad"),
    ("tetra", "tet"),
    ("tetrahedron", "tet"),
    ("hexahedron", "hex"),
    ("prism", "wedge"),
];

impl RefCellRegistry {
    /// point, line, tri, quad, tet, hex, wedge, pyramid, and the polygons
    /// (see [`crate::polygon`]).
    pub fn builtin() -> RefCellRegistry {
        static ONCE: OnceLock<RefCellRegistry> = OnceLock::new();
        ONCE.get_or_init(RefCellRegistry::make).clone()
    }

    fn make() -> RefCellRegistry {
        let z = [0.0; 3];
        let cells = vec![
            RefCell::builtin("point", 0, vec![z], &[], &[]),
            RefCell::builtin("line", 1, vec![[0., 0., 0.], [1., 0., 0.]], &[], &[]),
            RefCell::builtin(
                "tri",
                2,
                vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                &[&[0, 1], &[0, 2], &[1, 2]],
                &[],
            ),
            RefCell::builtin(
                "quad",
                2,
                vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]],
                &[&[0, 1], &[0, 2], &[1, 3], &[2, 3]],
                &[],
            ),
            RefCell::builtin(
                "tet",
                3,
                vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                &[&[0, 1], &[0, 2], &[0, 3], &[1, 2], &[1, 3], &[2, 3]],
                &[&[0, 1, 2], &[0, 1, 3], &[0, 2, 3], &[1, 2, 3]],
            ),
            RefCell::builtin(
                "hex",
                3,
                (0..8)
                    .map(|i| {
                        [
                            f64::from(i & 1),
                            f64::from((i >> 1) & 1),
                            f64::from((i >> 2) & 1),
                        ]
                    })
                    .collect(),
                &[
                    &[0, 1],
                    &[0, 2],
                    &[0, 4],
                    &[1, 3],
                    &[1, 5],
                    &[2, 3],
                    &[2, 6],
                    &[3, 7],
                    &[4, 5],
                    &[4, 6],
                    &[5, 7],
                    &[6, 7],
                ],
                &[
                    &[0, 1, 2, 3],
                    &[0, 1, 4, 5],
                    &[0, 2, 4, 6],
                    &[1, 3, 5, 7],
                    &[2, 3, 6, 7],
                    &[4, 5, 6, 7],
                ],
            ),
            RefCell::builtin(
                "wedge",
                3,
                vec![
                    [0., 0., 0.],
                    [1., 0., 0.],
                    [0., 1., 0.],
                    [0., 0., 1.],
                    [1., 0., 1.],
                    [0., 1., 1.],
                ],
                &[
                    &[0, 1],
                    &[0, 2],
                    &[0, 3],
                    &[1, 2],
                    &[1, 4],
                    &[2, 5],
                    &[3, 4],
                    &[3, 5],
                    &[4, 5],
                ],
                &[
                    &[0, 1, 2],
                    &[0, 1, 3, 4],
                    &[0, 2, 3, 5],
                    &[1, 2, 4, 5],
                    &[3, 4, 5],
                ],
            ),
            RefCell::builtin(
                "pyramid",
                3,
                vec![
                    [0., 0., 0.],
                    [1., 0., 0.],
                    [0., 1., 0.],
                    [1., 1., 0.],
                    [0., 0., 1.],
                ],
                &[
                    &[0, 1],
                    &[0, 2],
                    &[0, 4],
                    &[1, 3],
                    &[1, 4],
                    &[2, 3],
                    &[2, 4],
                    &[3, 4],
                ],
                &[
                    &[0, 1, 2, 3],
                    &[0, 1, 4],
                    &[0, 2, 4],
                    &[1, 3, 4],
                    &[2, 3, 4],
                ],
            ),
        ];
        let mut cells = cells;
        cells.extend((3..=polygon::MAX_SIDES).map(polygon::refcell));
        let by_name = cells
            .iter()
            .enumerate()
            .map(|(i, c)| (c.name.clone(), CellTypeId(i as u16)))
            .collect();
        RefCellRegistry {
            cells: cells.into_iter().map(Arc::new).collect(),
            by_name,
        }
    }

    /// Adds a module-registered cell (already checked by
    /// [`RefCell::from_descriptor`]). Its name must be new.
    pub fn with(mut self, cell: RefCell) -> Result<RefCellRegistry> {
        if self.lookup_base(&cell.name).is_some() {
            return Err(MeshError::RefCellInvalid {
                name: cell.name,
                check: "a cell with this name is already registered".into(),
            });
        }
        let id = CellTypeId(self.cells.len() as u16);
        self.by_name.insert(cell.name.clone(), id);
        self.cells.push(Arc::new(cell));
        Ok(self)
    }

    /// The cell with this id.
    pub fn get(&self, id: CellTypeId) -> &Arc<RefCell> {
        &self.cells[id.0 as usize]
    }

    /// Number of registered cells.
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    /// Never true: the built-in cells are always there.
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    fn lookup_base(&self, name: &str) -> Option<CellTypeId> {
        let base = ALIASES
            .iter()
            .find(|(a, _)| *a == name)
            .map(|(_, b)| *b)
            .unwrap_or(name);
        self.by_name.get(base).copied()
    }

    /// Resolves a mesh cell-type name such as `quad9`, `tri6`, `hex8` or
    /// `org.example.pyramid5` to the cell, its order and its node count.
    pub fn resolve(&self, name: &str) -> Result<(CellTypeId, u8, usize)> {
        if let Some(id) = self.by_name.get(name).copied().filter(|id| id.0 >= 8) {
            return Ok((id, 1, self.get(id).num_vertices()));
        }
        let digits = name.trim_start_matches(|c: char| !c.is_ascii_digit());
        let base = &name[..name.len() - digits.len()];
        let unknown = |hint: Option<String>| MeshError::UnknownCellType {
            name: name.to_string(),
            hint,
        };
        let id = self.lookup_base(base).ok_or_else(|| {
            let names = self.by_name.keys().map(String::as_str);
            let names: Vec<&str> = names.filter(|n| polygon::sides(n).is_none()).collect();
            unknown(did_you_mean(base, &names).map(|n| format!("did you mean `{n}`?")))
        })?;
        let cell = self.get(id);
        let nodes: usize = if digits.is_empty() {
            cell.num_vertices()
        } else {
            digits.parse().map_err(|_| unknown(None))?
        };
        let order = cell.order_with_nodes(nodes).ok_or_else(|| {
            if matches!(name, "quad8" | "hex20") {
                return MeshError::NotSupported(
                    "serendipity cells are not supported yet; use quad9 or hex27".into(),
                );
            }
            let m = format!("no pxf-1 layout of `{}` has {nodes} nodes", cell.name);
            unknown(Some(m))
        })?;
        Ok((id, order, nodes))
    }
}

fn did_you_mean<'a>(word: &str, names: &[&'a str]) -> Option<&'a str> {
    let d = |a: &str, b: &str| -> usize {
        let b: Vec<char> = b.chars().collect();
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        for (i, ca) in a.chars().enumerate() {
            let mut cur = vec![i + 1];
            for (j, cb) in b.iter().enumerate() {
                cur.push(
                    (prev[j] + usize::from(ca != *cb))
                        .min(prev[j + 1] + 1)
                        .min(cur[j] + 1),
                );
            }
            prev = cur;
        }
        prev[b.len()]
    };
    names
        .iter()
        .map(|n| (d(word, n), *n))
        .filter(|(dist, _)| *dist <= 2)
        .min()
        .map(|(_, n)| n)
}
