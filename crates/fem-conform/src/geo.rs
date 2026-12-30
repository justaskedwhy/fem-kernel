//! Geometry of small meshes, worked out from their arrays alone: facets,
//! measures, and fields at points. None of it comes from the topology or
//! the assembly of the kernel, so the tests do not check a thing with
//! itself.

use std::collections::BTreeMap;
use std::sync::Arc;

use fem_mesh::{CellBlock, Mesh, RefCell, Topology};
use fem_schema::ErrorObject;
use fem_space::{
    BasisTable, BlockElements, Element, FunctionSpace, GeomTable, Lagrange, MapKind, SpaceBuilder,
};
use fem_units::Unit;

use crate::ctx::{R, Rig, contract, csr};

/// A reference point.
pub type Point = [f64; 3];

/// One cell of a mesh.
#[derive(Clone, Debug)]
pub struct Cell {
    /// Its block.
    pub block: usize,
    /// Its place in the block.
    pub local: usize,
    /// Reference cell and order; `None` for a polygon.
    pub kind: Option<(Arc<RefCell>, u8)>,
    /// Its nodes.
    pub nodes: Vec<i32>,
    /// Its vertices among them.
    pub vertices: Vec<i32>,
}

/// The cells of a mesh and its points.
#[derive(Clone, Debug)]
pub struct Geo {
    /// Dimension of the cells.
    pub dim: usize,
    /// Dimension of the space.
    pub gdim: usize,
    /// Points.
    pub points: Vec<Point>,
    /// Cells, block after block.
    pub cells: Vec<Cell>,
    /// It says that it has hanging nodes.
    pub hanging: bool,
    maps: BTreeMap<(String, u8), Arc<Lagrange>>,
}

/// A facet: the cells it belongs to with its number in each.
pub type Facets = BTreeMap<Vec<i32>, Vec<(usize, usize)>>;

fn sub(a: &Point, b: &Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: &Point, b: &Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Length of a vector.
pub fn norm(a: &Point) -> f64 {
    dot(a, a).sqrt()
}

fn cross(a: &Point, b: &Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Distance of two points.
pub fn distance(a: &Point, b: &Point) -> f64 {
    norm(&sub(a, b))
}

impl Geo {
    /// Reads a mesh.
    pub fn new(mesh: &Mesh) -> R<Geo> {
        let points = mesh.points().to_vec::<f64>()?;
        let points = points.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
        let mut cells = Vec::new();
        let mut maps = BTreeMap::new();
        for (block, b) in mesh.blocks().iter().enumerate() {
            match b {
                CellBlock::Fixed {
                    refcell,
                    order,
                    conn,
                    ..
                } => {
                    let Some(layout) = refcell.layout(*order) else {
                        return contract(format!("{} has no order {order}", refcell.name));
                    };
                    if let Ok(l) = Lagrange::on(refcell.clone(), *order) {
                        maps.insert((refcell.name.clone(), *order), Arc::new(l));
                    }
                    let conn = conn.to_vec::<i32>()?;
                    for (local, nodes) in conn.chunks_exact(layout.len()).enumerate() {
                        let vertices = layout.vertex_nodes.iter();
                        cells.push(Cell {
                            block,
                            local,
                            kind: Some((refcell.clone(), *order)),
                            nodes: nodes.to_vec(),
                            vertices: vertices.map(|&v| nodes[v as usize]).collect(),
                        });
                    }
                }
                CellBlock::Poly { offsets, conn, .. } => {
                    let (at, conn) = (offsets.to_vec::<i64>()?, conn.to_vec::<i32>()?);
                    for (local, w) in at.windows(2).enumerate() {
                        let ring = conn[w[0] as usize..w[1] as usize].to_vec();
                        cells.push(Cell {
                            block,
                            local,
                            kind: None,
                            nodes: ring.clone(),
                            vertices: ring,
                        });
                    }
                }
            }
        }
        Ok(Geo {
            dim: mesh.dim as usize,
            gdim: mesh.gdim as usize,
            points,
            cells,
            hanging: mesh.has_hanging_faces(),
            maps,
        })
    }

    /// Largest distance between two corners of the box around the mesh.
    pub fn size(&self) -> f64 {
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for p in &self.points {
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
        distance(&lo, &hi)
    }

    /// The vertices of facet `f` of a cell, in the order of the reference
    /// cell.
    pub fn facet_vertices(&self, cell: &Cell, f: usize) -> Vec<i32> {
        match (&cell.kind, self.dim) {
            (_, 1) => vec![cell.vertices[f]],
            (None, _) => {
                let n = cell.vertices.len();
                vec![cell.vertices[f], cell.vertices[(f + 1) % n]]
            }
            (Some((c, _)), d) => {
                let e = &c.sub_entities(d as u8 - 1)[f];
                e.iter().map(|&v| cell.vertices[v as usize]).collect()
            }
        }
    }

    /// Facets of one cell.
    pub fn facet_count(&self, cell: &Cell) -> usize {
        match (&cell.kind, self.dim) {
            (_, 1) => 2,
            (None, _) => cell.vertices.len(),
            (Some((c, _)), d) => c.count(d as u8 - 1),
        }
    }

    /// Every facet by its sorted vertices.
    pub fn facets(&self) -> Facets {
        let mut m = Facets::new();
        for (c, cell) in self.cells.iter().enumerate() {
            for f in 0..self.facet_count(cell) {
                let mut v = self.facet_vertices(cell, f);
                v.sort_unstable();
                m.entry(v).or_default().push((c, f));
            }
        }
        m
    }

    /// x and dx/dxi of a cell at reference points.
    pub fn map(&self, cell: &Cell, pts: &[Point]) -> R<GeomTable> {
        let lagrange = cell.kind.as_ref().and_then(|(c, p)| {
            let key = (c.name.clone(), *p);
            self.maps.get(&key).cloned()
        });
        let Some(el) = lagrange else {
            return contract("a cell without a map from a reference cell");
        };
        let mut t = BasisTable::default();
        el.tabulate(pts, 1, &mut t)?;
        let (g, d) = (self.gdim, self.dim);
        let mut x = vec![0.0; pts.len() * g];
        let mut j = vec![0.0; pts.len() * g * d];
        for q in 0..pts.len() {
            for (i, &n) in cell.nodes.iter().enumerate() {
                let p = &self.points[n as usize];
                for k in 0..g {
                    x[q * g + k] += t.value(q, i) * p[k];
                    for a in 0..d {
                        j[(q * g + k) * d + a] += t.deriv(q, i, a) * p[k];
                    }
                }
            }
        }
        Ok(GeomTable::from_map(pts.len(), g, d, x, j))
    }

    /// Length, area or volume of a cell, and its smallest Jacobian
    /// determinant at the quadrature points.
    pub fn cell_measure(&self, cell: &Cell) -> R<(f64, f64)> {
        let Some((c, order)) = &cell.kind else {
            let p = |i: usize| self.points[cell.vertices[i % cell.vertices.len()] as usize];
            let mut a = [0.0; 3];
            for i in 1..cell.vertices.len() - 1 {
                let n = cross(&sub(&p(i), &p(0)), &sub(&p(i + 1), &p(0)));
                (0..3).for_each(|k| a[k] += 0.5 * n[k]);
            }
            let signed = if self.gdim == 2 { a[2] } else { norm(&a) };
            return Ok((signed, signed));
        };
        let degree = (*order as usize * self.dim + 2).min(20) as u8;
        let Some(rule) = fem_quadrature::rule(c.shape(), degree) else {
            return contract(format!("no quadrature for {}", c.name));
        };
        let t = self.map(cell, &rule.points)?;
        let sum = rule.weights.iter().zip(&t.detj).map(|(w, d)| w * d).sum();
        Ok((sum, t.detj.iter().copied().fold(f64::INFINITY, f64::min)))
    }

    /// The measure of the whole mesh.
    pub fn measure(&self) -> R<f64> {
        let mut sum = 0.0;
        for c in &self.cells {
            sum += self.cell_measure(c)?.0;
        }
        Ok(sum)
    }

    /// Reference coordinates of the vertices of facet `f` of a cell.
    pub fn facet_corners(&self, cell: &RefCell, f: usize) -> Vec<Point> {
        match cell.dim {
            1 => vec![cell.vertices[f]],
            d => {
                let e = &cell.sub_entities(d - 1)[f];
                e.iter().map(|&v| cell.vertices[v as usize]).collect()
            }
        }
    }

    /// The reference point of `cell` that lies at `x` (Newton).
    pub fn locate(&self, cell: &Cell, x: &Point) -> R<Point> {
        let Some((c, _)) = &cell.kind else {
            return contract("points of polygons are not located");
        };
        let n = c.vertices.len() as f64;
        let mut r = [0.0; 3];
        for v in &c.vertices {
            (0..3).for_each(|i| r[i] += v[i] / n);
        }
        for _ in 0..50 {
            let t = self.map(cell, &[r])?;
            let mut step = 0.0f64;
            for (a, r) in r.iter_mut().enumerate().take(self.dim) {
                let d: f64 = (0..self.gdim)
                    .map(|i| t.jinv[a * self.gdim + i] * (x[i] - t.x[i]))
                    .sum();
                *r += d;
                step = step.max(d.abs());
            }
            if step < 1e-14 {
                break;
            }
        }
        Ok(r)
    }
}

/// A few points inside the convex hull of `corners`.
pub fn inside(corners: &[Point]) -> Vec<Point> {
    let n = corners.len();
    (0..3)
        .map(|k| {
            // Uneven weights, so that no symmetry hides a swap.
            let w: Vec<f64> = (0..n)
                .map(|i| 1.0 + ((i * 2 + k * 3 + 1) % 7) as f64)
                .collect();
            let sum: f64 = w.iter().sum();
            let mut p = [0.0; 3];
            for (c, w) in corners.iter().zip(&w) {
                (0..3).for_each(|i| p[i] += c[i] * w / sum);
            }
            p
        })
        .collect()
}

/// Numbers without a pattern, the same every time.
pub fn numbers(n: usize) -> Vec<f64> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

/// The basis of `el` at `pts` of a cell mapped by `t`:
/// `[(q * ndofs + i) * ncomp + c]` and the number of components.
pub fn mapped_basis(el: &dyn Element, pts: &[Point], t: &GeomTable) -> R<(Vec<f64>, usize)> {
    let mut b = BasisTable::default();
    el.tabulate(pts, 0, &mut b)?;
    let (g, d, m) = (t.gdim, t.dim, b.ncomp);
    if el.mapping() == MapKind::Identity || m != d {
        return Ok((b.values, m));
    }
    let mut out = vec![0.0; pts.len() * b.ndofs * g];
    for q in 0..pts.len() {
        for i in 0..b.ndofs {
            let v = &b.values[(q * b.ndofs + i) * m..][..m];
            for k in 0..g {
                out[(q * b.ndofs + i) * g + k] = (0..d)
                    .map(|a| match el.mapping() {
                        MapKind::CovariantPiola => t.jinv[(q * d + a) * g + k] * v[a],
                        _ => t.j[(q * g + k) * d + a] * v[a] / t.detj[q],
                    })
                    .sum();
            }
        }
    }
    Ok((out, g))
}

/// Values of a field of `space` at reference points of cell `c`, all
/// components of a point together, with the space's own geometry.
pub fn field(space: &FunctionSpace, c: usize, pts: &[Point], u: &[f64]) -> R<Vec<f64>> {
    let starts = space.mesh().block_starts();
    let b = starts.partition_point(|&s| s <= c) - 1;
    let el = &space.elements()[b];
    let local = [(c - starts[b]) as i32];
    let mut t = GeomTable::default();
    space.geometry().eval(b as u16, &local, pts, &mut t)?;
    let (phi, m) = mapped_basis(el.as_ref(), pts, &t)?;
    let bs = space.dofmap().block_size();
    let n = el.ndofs();
    // Rational spaces: sum of w u phi over sum of w phi.
    let weights = space.weights();
    let w = |i: usize| weights.map_or(1.0, |w| w[i / bs]);
    let top: Vec<f64> = u.iter().enumerate().map(|(i, u)| u * w(i)).collect();
    let below: Vec<f64> = (0..u.len()).map(w).collect();
    let global = [c as i32];
    let mut x = space.extractor(b as u16, &global);
    let top = x.coefficients(0, &top)?;
    let below = x.coefficients(0, &below)?;
    let mut out = vec![0.0; pts.len() * bs * m];
    for q in 0..pts.len() {
        for k in 0..bs {
            let scale: f64 = match weights {
                Some(_) => (0..n)
                    .map(|i| phi[(q * n + i) * m] * below[i * bs + k])
                    .sum(),
                None => 1.0,
            };
            for a in 0..m {
                let s: f64 = (0..n)
                    .map(|i| phi[(q * n + i) * m + a] * top[i * bs + k])
                    .sum();
                out[(q * bs + k) * m + a] = s / scale;
            }
        }
    }
    Ok(out)
}

/// How far a reference point is outside its cell; 0 inside.
pub fn outside(shape: &str, p: &Point) -> f64 {
    let [x, y, z] = *p;
    let below = (-x).max(-y).max(-z);
    let above = match shape {
        "tri" => x + y - 1.0,
        "tet" => x + y + z - 1.0,
        "wedge" => (x + y - 1.0).max(z - 1.0),
        "pyramid" => (x + z - 1.0).max(y + z - 1.0),
        _ => x.max(y).max(z) - 1.0,
    };
    below.max(above).max(0.0)
}

/// A space of `elements` numbered by `builder`.
pub fn space(
    rig: &Rig,
    mesh: &Arc<Mesh>,
    elements: BlockElements,
    builder: Arc<dyn SpaceBuilder>,
) -> R<Arc<FunctionSpace>> {
    let topology = Arc::new(Topology::new(mesh.clone()));
    rig.par(move |ctx| {
        FunctionSpace::build(ctx, topology, elements, builder, Unit::ONE)
            .map(Arc::new)
            .map_err(|e| ErrorObject::new(e.code(), e.to_string()))
    })
}

/// Which part of a field its element keeps continuous.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Trace {
    /// All of it.
    Full,
    /// The part along the normal.
    Normal,
    /// The part in the facet.
    Tangential,
}

impl Trace {
    /// By the name of the space, `None` for L2.
    pub fn of(continuity: &str) -> Option<Trace> {
        Some(match continuity {
            "H1" => Trace::Full,
            "Hdiv" => Trace::Normal,
            "Hcurl" => Trace::Tangential,
            _ => return None,
        })
    }
}

/// A unit normal of the facet with these corners.
fn normal(corners: &[Point]) -> Point {
    let a = sub(&corners[1], &corners[0]);
    let n = match corners.get(2) {
        Some(c) => cross(&a, &sub(c, &corners[0])),
        None => [a[1], -a[0], 0.0],
    };
    let l = norm(&n);
    [n[0] / l, n[1] / l, n[2] / l]
}

/// The largest jump of the field `u` between neighbouring cells, taken at a
/// few points of every facet they share, small facets on the large ones of
/// a mesh with hanging nodes included. Zero facets is an error of the test.
pub fn jump(space: &FunctionSpace, u: &[f64], trace: Trace) -> R<Jump> {
    let g = Geo::new(space.mesh())?;
    let mut worst = Jump::default();
    let mut seen = 0;
    for cells in g.facets().values() {
        let (a, f) = cells[0];
        let cell = &g.cells[a];
        let Some((c, _)) = &cell.kind else { continue };
        let corners = g.facet_corners(c, f);
        let pts = inside(&corners);
        let here = field(space, a, &pts, u)?;
        let t = g.map(cell, &pts)?;
        let at = |q: usize| {
            let mut x = [0.0; 3];
            x[..g.gdim].copy_from_slice(&t.x[q * g.gdim..(q + 1) * g.gdim]);
            x
        };
        // The other side: the second cell, or a larger one whose facet
        // holds this one.
        let other = match cells.get(1) {
            Some((b, _)) => Some(*b),
            None if g.hanging => larger(&g, a, &at(0))?,
            None => None,
        };
        let Some(b) = other else { continue };
        let there: Vec<Point> = (0..pts.len())
            // Rounded, so that a module is not asked for the same points
            // again with another last digit.
            .map(|q| {
                let p = g.locate(&g.cells[b], &at(q))?;
                Ok(p.map(|x| (x * 2f64.powi(42)).round() / 2f64.powi(42)))
            })
            .collect::<R<_>>()?;
        let there = field(space, b, &there, u)?;
        seen += 1;
        let vertices = g.facet_vertices(cell, f);
        let vertices: Vec<Point> = vertices.iter().map(|&v| g.points[v as usize]).collect();
        let n = if g.dim > 1 {
            normal(&vertices)
        } else {
            [0.0; 3]
        };
        let m = here.len() / pts.len();
        for q in 0..pts.len() {
            let d: Vec<f64> = (0..m).map(|k| here[q * m + k] - there[q * m + k]).collect();
            let along: f64 = d.iter().zip(&n).map(|(a, b)| a * b).sum();
            let off = match trace {
                Trace::Full => d.iter().fold(0.0, |w: f64, x| w.max(x.abs())),
                Trace::Normal => along.abs(),
                Trace::Tangential => {
                    (d.iter().zip(&n)).fold(0.0, |w: f64, (x, n)| w.max((x - along * n).abs()))
                }
            };
            // Also a jump that is not a number.
            if off > worst.off || (off.is_nan() && !worst.off.is_nan()) {
                worst = Jump {
                    off,
                    at: format!(
                        "{}, and {}: at ({}) the value is {} from the first and {} from the \
                         second, where they have to agree",
                        side(&g, a, f),
                        match cells.get(1) {
                            Some((b, f)) => side(&g, *b, *f),
                            None => format!("cell {b}, which is larger"),
                        },
                        list(&at(q)[..g.gdim]),
                        list(&here[q * m..(q + 1) * m]),
                        list(&there[q * m..(q + 1) * m]),
                    ),
                };
            }
        }
    }
    match seen {
        0 => contract("a test mesh without interior facets"),
        _ => Ok(worst),
    }
}

/// The largest jump between two cells.
#[derive(Clone, Debug, Default)]
pub struct Jump {
    /// How large it is.
    pub off: f64,
    /// The two cells, the edge or face of each, and the values from both.
    pub at: String,
}

fn list(x: &[f64]) -> String {
    let x: Vec<String> = x.iter().map(|x| format!("{x:.4}")).collect();
    x.join(", ")
}

/// Facet `f` of cell `a` in words: its number and vertices in the reference
/// cell, which the order of the dofs follows.
fn side(g: &Geo, a: usize, f: usize) -> String {
    let cell = &g.cells[a];
    let what = ["", "vertex", "edge", "face"][g.dim];
    let Some((c, _)) = cell.kind.as_ref().filter(|_| g.dim > 1) else {
        return format!("cell {a}, {what} {f}");
    };
    let corners = &c.sub_entities(c.dim - 1)[f];
    let corners: Vec<String> = corners.iter().map(|v| v.to_string()).collect();
    format!(
        "cell {a} ({}), {what} {f} from its vertices {}",
        c.name,
        corners.join(", ")
    )
}

/// Another cell with `x` in it.
fn larger(g: &Geo, not: usize, x: &Point) -> R<Option<usize>> {
    for (i, c) in g.cells.iter().enumerate() {
        let Some((r, _)) = c.kind.as_ref().filter(|_| i != not) else {
            continue;
        };
        let p = g.locate(c, x)?;
        if outside(r.shape(), &p) < 1e-10 {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

/// The condition number of a small dense matrix in the 1-norm; infinite
/// when it is singular.
pub fn condition(a: &[Vec<f64>]) -> f64 {
    let n = a.len();
    let m = csr(a);
    let norm1 = |c: &dyn Fn(usize, usize) -> f64| {
        let sums = (0..n).map(|j| (0..n).map(|i| c(i, j).abs()).sum::<f64>());
        sums.fold(0.0, f64::max)
    };
    let mut inverse = Vec::new();
    for j in 0..n {
        let mut e = vec![0.0; n];
        e[j] = 1.0;
        match crate::native::direct(&m, &e) {
            Ok(x) => inverse.push(x),
            Err(_) => return f64::INFINITY,
        }
    }
    norm1(&|i, j| a[i][j]) * norm1(&|i, j| inverse[j][i])
}

/// True when every cell has nodes at its vertices only.
pub fn straight(mesh: &Mesh) -> bool {
    mesh.blocks().iter().all(|b| match b {
        CellBlock::Fixed { refcell, conn, .. } => conn.shape()[1] == refcell.vertices.len(),
        CellBlock::Poly { .. } => true,
    })
}
