//! How large the run will be, before there is a mesh (Check 14).
//!
//! A mesher whose manifest has `x-cells` in its `[geometry]` schema says how
//! its parameters give the number of cells:
//!
//! ```toml
//! [geometry.x-cells]
//! count = "cells"                    # one count, or one per axis
//! cell = "cell"                      # the parameter with the cell type
//! default = { 2 = "quad", 3 = "hex" } # by dimension, without it
//! order = "order"                    # nodes per cell
//! ```
//!
//! Any other mesher may have the operation `count` (capability `counts`),
//! such as one that reads a file. It is called while planning.
//!
//! The counts are those of a box grid whose boxes are cells, or two
//! triangles, or six tetrahedra. The entries of a matrix are the pairs of
//! dofs that share a cell: over all entities of the inside, with changing
//! sign, the squares of the dofs of each (a pair is in the closure of one
//! entity or more, and those add up to one). The boundary is left out. Where
//! values are prescribed the rows are nearly empty; the smallest size that
//! is certain counts only the boxes that touch no side.

use fem_host::{CallSpec, Host};
use serde_json::{Map, Value, json};

use crate::expect::{Study, Vary};
use crate::lower::Forms;
use crate::resolve::{Pipeline, Times};

/// What a run will hold, as far as the problem file tells.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Estimate {
    /// Cells of the mesh, the finest one of a convergence study.
    pub cells: u64,
    /// Unknowns.
    pub dofs: u64,
    /// Entries of the system matrix.
    pub nnz: u64,
    /// Bytes of the mesh.
    pub mesh: u64,
    /// Bytes of the matrices, those a time loop stores included.
    pub matrices: u64,
    /// Bytes of the vectors of the solve.
    pub vectors: u64,
    /// Bytes without which the solve does not start; never too large.
    pub least: u64,
    /// Bytes of the qp_state fields, committed and new values.
    pub points: u64,
    /// Bytes of one kept time step, for a transient problem.
    pub step: Option<u64>,
    /// Bytes of the outputs that wait in memory for results.h5.
    pub outputs: u64,
    /// The linear solver and the bytes it says that it will hold itself.
    pub solver: Option<(String, u64)>,
}

/// Heap of the kernel per entry while it makes the pattern of a matrix and
/// adds up its values, before the solver starts; measured on elasticity.
const ASSEMBLING: u64 = 16;

/// What the program with the reference modules holds in a run of a few cells: it
/// counts in the budget too (D-153). Measured on Linux.
const PROGRAM: u64 = 15 << 20;

/// A cell type in a box grid.
struct Kind {
    /// Entities per box: kind and number, points first.
    parts: &'static [(Shape, u64)],
    /// Its dimension.
    dim: u32,
}

#[derive(Copy, Clone, Debug, PartialEq)]
enum Shape {
    Point,
    Line,
    Tri,
    Quad,
    Tet,
    Hex,
    Wedge,
    Pyramid,
}

impl Shape {
    fn of(cell: &str) -> Option<Shape> {
        Some(match cell {
            "line" => Shape::Line,
            "tri" => Shape::Tri,
            "quad" => Shape::Quad,
            "tet" => Shape::Tet,
            "hex" => Shape::Hex,
            "wedge" => Shape::Wedge,
            "pyramid" => Shape::Pyramid,
            _ => return None,
        })
    }

    fn dim(self) -> u32 {
        match self {
            Shape::Point => 0,
            Shape::Line => 1,
            Shape::Tri | Shape::Quad => 2,
            Shape::Tet | Shape::Hex | Shape::Wedge | Shape::Pyramid => 3,
        }
    }

    /// Lagrange nodes of degree `p` in the entity and on its boundary.
    fn nodes(self, p: u64) -> u64 {
        match self {
            Shape::Point => 1,
            Shape::Line => p + 1,
            Shape::Tri => (p + 1) * (p + 2) / 2,
            Shape::Quad => (p + 1).pow(2),
            Shape::Tet => (p + 1) * (p + 2) * (p + 3) / 6,
            Shape::Hex => (p + 1).pow(3),
            Shape::Wedge => (p + 1).pow(2) * (p + 2) / 2,
            Shape::Pyramid => (p + 1) * (p + 2) * (2 * p + 3) / 6,
        }
    }

    /// Points of the built-in quadrature that is exact for degree `q`.
    fn points(self, q: u64) -> u64 {
        let n = (q + 2).div_ceil(2);
        match self {
            Shape::Point => 1,
            Shape::Line => n,
            Shape::Tri => n * (n + 1),
            Shape::Quad => n.pow(2),
            Shape::Tet => n * (n + 1) * (n + 2),
            Shape::Hex => n.pow(3),
            Shape::Wedge => n.pow(2) * (n + 1),
            Shape::Pyramid => n.pow(2) * (n + 2),
        }
    }

    /// Those not on its boundary.
    fn inside(self, p: u64) -> u64 {
        let (a, b, c) = (
            p.saturating_sub(1),
            p.saturating_sub(2),
            p.saturating_sub(3),
        );
        match (self, p) {
            // Constants sit in the cell.
            (Shape::Point, 0) => 0,
            (Shape::Point, _) => 1,
            (Shape::Line, _) => a,
            (Shape::Tri, _) => a * b / 2,
            (Shape::Quad, _) => a * a,
            (Shape::Tet, _) => a * b * c / 6,
            (Shape::Hex, _) => a.pow(3),
            (Shape::Wedge, _) => a * a * b / 2,
            (Shape::Pyramid, _) => a * b * (2 * p).saturating_sub(3) / 6,
        }
    }
}

impl Kind {
    fn of(cell: &str) -> Option<Kind> {
        use Shape::{Hex, Line, Point, Quad, Tet, Tri};
        let (dim, parts): (u32, &'static [(Shape, u64)]) = match cell {
            "line" | "interval" => (1, &[(Point, 1), (Line, 1)]),
            "tri" => (2, &[(Point, 1), (Line, 3), (Tri, 2)]),
            "quad" => (2, &[(Point, 1), (Line, 2), (Quad, 1)]),
            "tet" => (3, &[(Point, 1), (Line, 7), (Tri, 12), (Tet, 6)]),
            "hex" => (3, &[(Point, 1), (Line, 3), (Quad, 3), (Hex, 1)]),
            _ => return None,
        };
        Some(Kind { parts, dim })
    }

    fn cells(&self) -> (Shape, u64) {
        self.parts[self.parts.len() - 1]
    }

    /// Pairs of a dof of degree `p` and one of degree `q` per box, for
    /// continuous fields.
    fn pairs(&self, p: u64, q: u64) -> u64 {
        let of = |(s, n): &(Shape, u64)| n * s.nodes(p) * s.nodes(q);
        let (mut plus, mut minus) = (0, 0);
        for x in self.parts {
            match (self.dim - x.0.dim()) % 2 {
                0 => plus += of(x),
                _ => minus += of(x),
            }
        }
        plus - minus
    }
}

/// Only the mesh itself can say what a transform makes of it.
fn transformed(pipe: &Pipeline) -> bool {
    let changed = pipe.spans.iter().any(|s| s.replaces("mesh_transform"));
    changed || !pipe.transforms.is_empty()
}

/// The number of cells along each axis, and the cell type and its order.
fn grid(pipe: &Pipeline, study: Option<&Study>, dim: u8) -> Option<Grid> {
    let m = pipe.mesher.as_ref()?;
    if transformed(pipe) {
        return None;
    }
    let x = m.record.manifest.geometry.get("x-cells")?;
    let key = |k: &str| m.params.get(x.get(k)?.as_str()?);
    let count = key("count")?;
    let mut n: Vec<u64> = match count.as_array() {
        Some(l) => l.iter().map(Value::as_u64).collect::<Option<_>>()?,
        None => vec![count.as_u64()?; usize::from(dim)],
    };
    if n.len() != usize::from(dim) {
        return None;
    }
    if let Some(s) = study.filter(|s| s.vary == Vary::Mesh) {
        // Every cell is cut in half along every axis from level to level.
        let more = 1u64.checked_shl(s.levels.saturating_sub(1) as u32)?;
        for k in &mut n {
            *k = k.checked_mul(more)?;
        }
    }
    let cell = match key("cell").and_then(Value::as_str) {
        Some(c) => c,
        None => x.get("default")?.get(dim.to_string())?.as_str()?,
    };
    Some(Grid {
        kind: Kind::of(cell).filter(|k| k.dim == u32::from(dim))?,
        order: key("order").and_then(Value::as_u64).unwrap_or(1),
        n,
    })
}

struct Grid {
    kind: Kind,
    n: Vec<u64>,
    order: u64,
}

impl Grid {
    fn boxes(&self) -> Option<u64> {
        self.n.iter().try_fold(1u64, |a, n| a.checked_mul(*n))
    }

    /// Nodes of degree `p`, the boundary included.
    fn nodes(&self, p: u64) -> Option<u64> {
        let along = |n: &u64| n.checked_mul(p)?.checked_add(1);
        self.n
            .iter()
            .try_fold(1u64, |a, n| a.checked_mul(along(n)?))
    }
}

/// One field: degree, components, one set of dofs per cell or shared ones.
struct Space {
    degree: u64,
    ncomp: u64,
    broken: bool,
}

fn space(pipe: &Pipeline, f: &crate::lower::FieldDef) -> Option<Space> {
    let mut broken = false;
    if let Some(s) = pipe.spaces.get(&f.name) {
        if s.function_space.is_some() {
            return None;
        }
        if let Some(e) = &s.element {
            broken = match e.record.capability("continuity").and_then(Value::as_str) {
                Some("L2") => true,
                Some("H1") | None => false,
                Some(_) => return None,
            };
        }
    }
    Some(Space {
        degree: f.degree.into(),
        ncomp: f.ncomp as u64,
        broken,
    })
}

/// The estimate, when the mesher says how many cells it makes and the spaces
/// are ones whose dofs can be counted.
pub fn estimate(
    host: &Host,
    geometry: &Map<String, Value>,
    length: fem_units::Unit,
    pipe: &Pipeline,
    forms: &Forms,
    study: Option<&Study>,
    dim: u8,
) -> Option<Estimate> {
    if pipe.solver().is_some() {
        return None;
    }
    let spaces: Vec<Space> = forms
        .fields
        .iter()
        .map(|f| space(pipe, f))
        .collect::<Option<_>>()?;
    let mut e = match grid(pipe, study, dim) {
        Some(g) => of_grid(&g, &spaces, forms),
        None => Counted::ask(host, geometry, length, pipe, study)?.estimate(&spaces, forms),
    }?;
    e.vectors = e
        .vectors
        .checked_add(e.dofs.checked_mul(past(pipe, forms))?)?;
    e.solver = solver(host, pipe, forms, dim, &e);
    Some(e)
}

/// Asks the linear solver what it will hold (operation `estimate`,
/// capability `estimates`): most of the memory of a run is there (D-153).
fn solver(
    host: &Host,
    pipe: &Pipeline,
    forms: &Forms,
    dim: u8,
    e: &Estimate,
) -> Option<(String, u64)> {
    let slot = if forms.eigen { "eigen" } else { "default" };
    let u = pipe.linalg.get(slot)?;
    if u.record.capability("estimates") != Some(&true.into()) {
        return None;
    }
    let id = host.start(&u.module_ref, &u.slot, Value::Object(u.params.clone()));
    // What shows only in the run is so in most problems.
    let symmetric = crate::checks::symmetric(forms) != Some(false);
    let ask = CallSpec::run("estimate")
        .param("n", e.dofs.into())
        .param("nnz", e.nnz.into())
        .param("dim", dim.into())
        .param("symmetric", symmetric.into());
    let out = host.call(id.ok()?, ask).ok()?;
    let b = out.result["estimate"]["bytes"].as_u64()?;
    Some((u.record.id.as_str().to_string(), b))
}

/// Bytes per entry of the system matrix, with the matrices that fem-exec
/// stores for a time loop.
fn per_entry(forms: &Forms) -> u64 {
    match forms.stepped() {
        true => 16 + 12 * forms.orders.len() as u64,
        false => 16,
    }
}

/// Bytes of the vectors of a solve per dof, as fem-exec reserves them.
const VECTORS: u64 = 8 * 8;

/// Bytes per dof of the past states, with their derivatives, kept for
/// `output.interpolate`. They may be spilled.
fn past(pipe: &Pipeline, forms: &Forms) -> u64 {
    let states = pipe.interpolate.as_ref().map_or(0, |h| h.states as u64);
    8 * states * forms.states().min(3) as u64
}

/// Bytes of the qp_state fields on `n` cells of a kind: the store keeps the
/// committed values and the new ones.
fn at_points(forms: &Forms, (cell, n): (Shape, u64)) -> u64 {
    let one = forms.points.iter();
    let one = one.map(|p| cell.points(p.degree.into()) * p.ncomp as u64);
    n.saturating_mul(one.sum::<u64>()).saturating_mul(2 * 8)
}

fn of_grid(g: &Grid, spaces: &[Space], forms: &Forms) -> Option<Estimate> {
    let boxes = g.boxes()?;
    let inner =
        g.n.iter()
            .fold(1, |a: u64, n| a.saturating_mul(n.saturating_sub(2)));
    let (cell, per_box) = g.kind.cells();
    let cells = boxes.checked_mul(per_box)?;
    let mut dofs = 0u64;
    for s in spaces {
        let one = match s.broken {
            true => cells.checked_mul(cell.nodes(s.degree))?,
            false => g.nodes(s.degree)?,
        };
        dofs = dofs.checked_add(one.checked_mul(s.ncomp)?)?;
    }
    let block = |a: &Space, b: &Space, boxes: u64| {
        let one = match a.broken || b.broken {
            true => per_box * cell.nodes(a.degree) * cell.nodes(b.degree),
            false => g.kind.pairs(a.degree, b.degree),
        };
        boxes.checked_mul(one * a.ncomp * b.ncomp)
    };
    let (mut nnz, mut surely) = (0u64, 0u64);
    for (i, a) in spaces.iter().enumerate() {
        for (k, b) in spaces.iter().enumerate() {
            nnz = nnz.checked_add(block(a, b, boxes)?)?;
            if i == k {
                // Not every pair of fields is coupled, one block is there.
                surely = surely.max(block(a, a, inner)?);
            }
        }
    }
    let vectors = dofs.checked_mul(VECTORS)?;
    let nodes = g.nodes(g.order)?;
    Some(Estimate {
        cells,
        dofs,
        nnz,
        mesh: nodes * 24 + cells.checked_mul(cell.nodes(g.order) * 4)?,
        matrices: nnz.checked_mul(per_entry(forms))?,
        vectors,
        least: surely.checked_mul(16)?.checked_add(vectors)?,
        points: at_points(forms, (cell, cells)),
        step: forms.stepped().then_some(dofs * 8),
        outputs: 0,
        solver: None,
    })
}

/// A mesh whose mesher counted its cells and nodes (operation `count`).
/// How many edges and faces it has follows from Euler's formula, as if it
/// had no boundary.
#[derive(Debug, PartialEq)]
struct Counted {
    /// Entities by shape, points first.
    parts: Vec<(Shape, u64)>,
    nodes: u64,
    order: u64,
    dim: u32,
}

impl Counted {
    /// Asks the mesher. What goes wrong there does so again when the mesh
    /// is made, with all there is to say about it.
    fn ask(
        host: &Host,
        geometry: &Map<String, Value>,
        length: fem_units::Unit,
        pipe: &Pipeline,
        study: Option<&Study>,
    ) -> Option<Counted> {
        let m = pipe.mesher.as_ref()?;
        if transformed(pipe) || m.record.capability("counts") != Some(&true.into()) {
            return None;
        }
        let id = host.start(&m.module_ref, &m.slot, Value::Object(m.params.clone()));
        let spec = CallSpec::run("count")
            .param("geometry", Value::Object(geometry.clone()))
            .param("length_unit", length.canonical().into());
        let out = host.call(id.ok()?, spec).ok()?;
        let count = &out.result["count"];
        let cells = count["cells"].as_object()?.iter();
        let cells = cells.map(|(k, n)| Some((k.as_str(), n.as_u64()?)));
        let cells: Vec<(&str, u64)> = cells.collect::<Option<_>>()?;
        let levels = study.filter(|s| s.vary == Vary::Mesh);
        let halvings = levels.map_or(0, |s| s.levels.saturating_sub(1) as u32);
        Counted::new(&cells, count["nodes"].as_u64()?, halvings)
    }

    /// From cells by type and nodes, every cell then cut in half along
    /// every axis `halvings` times.
    fn new(cells: &[(&str, u64)], nodes: u64, halvings: u32) -> Option<Counted> {
        let known = fem_mesh::RefCellRegistry::builtin();
        let first = known.resolve(cells.first()?.0).ok()?.0;
        let dim = u32::from(known.get(first).dim);
        let finer = 1u64.checked_shl(dim * halvings)?;
        let (mut own, mut order) = (Vec::new(), 1);
        let (mut tris, mut quads) = (0u64, 0u64);
        for (name, n) in cells {
            let (id, p, _) = known.resolve(name).ok()?;
            let (c, n) = (known.get(id), n.checked_mul(finer)?);
            if u32::from(c.dim) != dim {
                return None;
            }
            order = order.max(u64::from(p));
            own.push((Shape::of(c.shape())?, n));
            // Every facet lies between two cells.
            for f in c.sub_entities((dim as u8).saturating_sub(1)) {
                match f.len() {
                    3 => tris += n,
                    4 => quads += n,
                    _ => {}
                }
            }
        }
        let all: u64 = own.iter().map(|c| c.1).sum();
        let (tris, quads) = (tris / 2, quads / 2);
        let nodes = nodes.checked_mul(finer)?;
        // The nodes that are not points: `V + E (p - 1) + ...` with as many
        // edges as `more` and the points together.
        let more = match dim {
            1 => None,
            2 => Some(all),
            _ => Some((tris + quads).saturating_sub(all)),
        };
        let faces = [(Shape::Tri, tris), (Shape::Quad, quads)];
        let mut points = nodes;
        for (s, n) in faces.iter().chain(&own) {
            points = points.saturating_sub(n * s.inside(order));
        }
        let edges = match more {
            None => 0,
            Some(more) => {
                points = points.saturating_sub(more * (order - 1)) / order;
                points + more
            }
        };
        let mut parts = vec![(Shape::Point, points), (Shape::Line, edges)];
        parts.extend(faces);
        parts.extend(own);
        parts.retain(|p| p.1 > 0);
        Some(Counted {
            parts,
            nodes,
            order,
            dim,
        })
    }

    fn cells(&self) -> impl Iterator<Item = &(Shape, u64)> {
        self.parts.iter().filter(|p| p.0.dim() == self.dim)
    }

    /// Pairs of dofs that share a cell.
    fn pairs(&self, a: &Space, b: &Space) -> Option<u64> {
        let of = |(s, n): &(Shape, u64)| {
            let one = s.nodes(a.degree) * s.nodes(b.degree) * a.ncomp * b.ncomp;
            n.checked_mul(one)
        };
        if a.broken || b.broken {
            return self.cells().try_fold(0u64, |t, c| t.checked_add(of(c)?));
        }
        let (mut plus, mut minus) = (0u64, 0u64);
        for x in &self.parts {
            match (self.dim - x.0.dim()) % 2 {
                0 => plus = plus.checked_add(of(x)?)?,
                _ => minus = minus.checked_add(of(x)?)?,
            }
        }
        Some(plus.saturating_sub(minus))
    }

    fn dofs(&self, s: &Space) -> u64 {
        let one = |n: u64| n * s.ncomp;
        match s.broken {
            true => self.cells().map(|(c, n)| one(n * c.nodes(s.degree))).sum(),
            false => {
                let all = self.parts.iter();
                all.map(|(c, n)| one(n * c.inside(s.degree))).sum()
            }
        }
    }

    fn estimate(&self, spaces: &[Space], forms: &Forms) -> Option<Estimate> {
        let dofs: u64 = spaces.iter().map(|s| self.dofs(s)).sum();
        let mut nnz = 0u64;
        for a in spaces {
            for b in spaces {
                nnz = nnz.checked_add(self.pairs(a, b)?)?;
            }
        }
        let points = self.parts.first().map_or(0, |p| p.1);
        let surely = spaces.iter().filter(|s| !s.broken && s.degree > 0);
        let surely: u64 = surely.map(|s| points * s.ncomp).sum();
        let conn: u64 = self.cells().map(|(c, n)| n * c.nodes(self.order) * 4).sum();
        Some(Estimate {
            cells: self.cells().map(|c| c.1).sum(),
            dofs,
            nnz,
            mesh: self.nodes * 24 + conn,
            matrices: nnz.checked_mul(per_entry(forms))?,
            vectors: dofs * VECTORS,
            // Without the matrix: how large it is at least depends on the
            // boundary.
            least: surely * VECTORS,
            points: self.cells().map(|c| at_points(forms, *c)).sum(),
            step: forms.stepped().then_some(dofs * 8),
            outputs: 0,
            solver: None,
        })
    }
}

/// `n` in words: 950, 12.3 thousand, 1.2 million.
fn count(n: u64) -> String {
    let f = n as f64;
    match n {
        0..10_000 => n.to_string(),
        10_000..1_000_000 => format!("{:.1} thousand", f / 1e3),
        1_000_000..1_000_000_000 => format!("{:.1} million", f / 1e6),
        _ => format!("{:.1} billion", f / 1e9),
    }
}

/// `n` bytes in the unit that suits them.
pub fn bytes(n: u64) -> String {
    let (mut f, mut k) = (n as f64, 0);
    let units = ["B", "KiB", "MiB", "GiB", "TiB"];
    while f >= 1024.0 && k + 1 < units.len() {
        f /= 1024.0;
        k += 1;
    }
    match k {
        0 => format!("{n} B"),
        _ => format!("{f:.1} {}", units[k]),
    }
}

/// A budget with some room for `need` bytes, as `--mem` takes it: `640M`.
/// `None` when the machine has too little memory for it.
pub fn budget_for(need: u64, ram: u64) -> Option<String> {
    let mib = need.saturating_add(need / 4).div_ceil(1 << 20);
    // Two digits are enough.
    let round = 10u64.pow(mib.max(1).ilog10().saturating_sub(1));
    let mib = mib.div_ceil(round) * round;
    let fits = mib.checked_mul(1 << 20)? <= ram / 10 * 9;
    fits.then(|| match mib {
        0..10_000 => format!("{mib}M"),
        _ => format!("{}G", mib.div_ceil(1024)),
    })
}

/// How to get it, for a help text.
pub fn try_budget(need: u64, ram: u64) -> String {
    match budget_for(need, ram) {
        Some(b) => format!(
            "try a budget of {b}, with `--mem {b}` or `budget = \"{b}\"` in [memory]; or take fewer cells or a lower degree"
        ),
        None => format!(
            "take fewer cells or a lower degree: this machine has {} of memory, too little for this run",
            bytes(ram)
        ),
    }
}

impl Estimate {
    /// Counts the outputs that are in memory together: they go to
    /// results.h5 at every checkpoint, or else at the end (D-167). The
    /// writers get every field once more, at the nodes of the mesh.
    pub(crate) fn keep_outputs(&mut self, times: &Times, writers: bool) {
        let whole = times.end - times.start;
        let share = |part: f64| match whole > 0.0 {
            true => (part / whole).clamp(0.0, 1.0),
            false => 1.0,
        };
        let part = match (times.checkpoint_steps, times.checkpoint_every) {
            (Some(n), _) => share(n as f64 * times.dt0),
            (None, Some(dt)) => share(dt),
            (None, None) => 1.0,
        };
        let steps = times.every_steps.filter(|_| times.dt0 > 0.0);
        let of_steps = steps.map_or(0.0, |n| whole / times.dt0 / n.max(1) as f64);
        let count = (times.outputs.len() as f64 + of_steps) * part;
        let one = self.dofs as f64 * 8.0 * if writers { 2.0 } else { 1.0 };
        self.outputs = (count.ceil() * one) as u64;
    }

    /// The outputs go to the disk once the run holds `spill_at` bytes.
    pub fn cap_outputs(&mut self, spill_at: u64) {
        let rest = self.total() - self.outputs;
        self.outputs = self.outputs.min(spill_at.saturating_sub(rest));
    }

    /// Heap of the kernel while a matrix is assembled. It is free again when
    /// the solver starts, so only the larger of the two counts.
    pub fn assembling(&self) -> u64 {
        self.nnz.saturating_mul(ASSEMBLING)
    }

    /// All of it, without the kept time steps.
    pub fn total(&self) -> u64 {
        let solver = self.solver.as_ref().map_or(0, |s| s.1);
        PROGRAM
            .saturating_add(self.mesh)
            .saturating_add(self.points)
            .saturating_add(self.matrices)
            .saturating_add(self.vectors)
            .saturating_add(self.outputs)
            .saturating_add(solver.max(self.assembling()))
    }

    /// For plan.json.
    pub fn json(&self) -> Value {
        json!({
            "cells": self.cells, "dofs": self.dofs, "nnz": self.nnz,
            "total": self.total(), "program": PROGRAM, "points": self.points, "mesh": self.mesh, "matrices": self.matrices,
            "vectors": self.vectors, "outputs": self.outputs, "assembling": self.assembling(), "least": self.least, "per_kept_step": self.step,
            "solver": self.solver.as_ref().map(|s| json!({"module": s.0, "bytes": s.1})),
        })
    }
}

/// The line of `fem check` for the `memory` part of plan.json.
pub fn line(memory: &Value) -> String {
    let budget = memory["budget_bytes"].as_u64().map(bytes);
    let of = budget.map_or(String::new(), |b| format!(" of the budget of {b}"));
    let e = &memory["estimate"];
    let n = |k: &str| e[k].as_u64();
    let Some(((cells, dofs), total)) = n("cells").zip(n("dofs")).zip(n("total")) else {
        return format!(
            "memory: not known before there is a mesh{}",
            of.replacen(" of", ";", 1)
                .replacen("the budget of", "the budget is", 1)
        );
    };
    let part = |k: &str| bytes(n(k).unwrap_or(0));
    let step = n("per_kept_step").map_or(String::new(), |b| {
        format!("; each time step an integrator keeps adds {}", bytes(b))
    });
    let (solver, rest) = match e["solver"]["bytes"].as_u64() {
        Some(b) => (format!(", solver: about {}", bytes(b)), ""),
        None => (String::new(), ", and what the linear solver itself takes"),
    };
    // Said when it is part of the total.
    let assembling = n("assembling").filter(|b| e["solver"]["bytes"].as_u64() < Some(*b));
    let own = match assembling {
        Some(b) => format!(", assembling {}{solver}", bytes(b)),
        None => solver,
    };
    let points = match n("points") {
        None | Some(0) => String::new(),
        Some(b) => format!(", fields at quadrature points {}", bytes(b)),
    };
    let outputs = match n("outputs") {
        None | Some(0) => String::new(),
        Some(b) => format!(", outputs {}", bytes(b)),
    };
    format!(
        "memory: about {}{of} for {} cells and {} unknowns (the program itself {}, mesh {}, matrices {}, vectors {}{points}{outputs}{own}){rest}{step}",
        bytes(total),
        count(cells),
        count(dofs),
        part("program"),
        part("mesh"),
        part("matrices"),
        part("vectors"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_have_as_many_entries_as_in_a_box_grid() {
        let row = |c: &str, p| Kind::of(c).unwrap().pairs(p, p);
        assert_eq!(row("line", 1), 3);
        assert_eq!(row("tri", 1), 7);
        assert_eq!(row("quad", 1), 9);
        assert_eq!(row("tet", 1), 15);
        assert_eq!(row("hex", 1), 27);
        // Per box 4 dofs; rows of 25, 15, 15 and 9.
        assert_eq!(row("quad", 2), 25 + 15 + 15 + 9);
    }

    #[test]
    fn a_counted_mesh_is_near_the_grid() {
        let space = |degree| Space {
            degree,
            ncomp: 1,
            broken: false,
        };
        let n = 40u64;
        for (name, per, dim) in [
            ("tri", 2, 2u32),
            ("quad", 1, 2),
            ("tet", 6, 3),
            ("hex", 1, 3),
        ] {
            let kind = Kind::of(name).unwrap();
            let boxes = n.pow(dim);
            for order in [1, 2] {
                // Names above order 1 have the number of nodes.
                let nodes = (n * order + 1).pow(dim);
                let full = match order {
                    1 => name.to_string(),
                    _ => format!("{name}{}", kind.cells().0.nodes(2)),
                };
                let c = Counted::new(&[(&full, per * boxes)], nodes, 0).unwrap();
                assert_eq!(c.order, order);
                for p in 1..4 {
                    let near = |x: u64, y: u64| {
                        let (x, y) = (x as f64, y as f64);
                        assert!(
                            (x / y - 1.0).abs() < 0.12,
                            "{full}, degree {p}: {x} and {y}"
                        );
                    };
                    near(c.dofs(&space(p)), (n * p + 1).pow(dim));
                    let pairs = c.pairs(&space(p), &space(p)).unwrap();
                    near(pairs, boxes * kind.pairs(p, p));
                }
            }
            // Once refined there are 2^dim times as many.
            let c = Counted::new(&[(name, per * boxes)], (n + 1).pow(dim), 1).unwrap();
            let cells: u64 = c.cells().map(|c| c.1).sum();
            assert_eq!(cells, (per * boxes) << dim);
        }
    }

    #[test]
    fn the_solver_is_part_of_the_line() {
        let mut e = Estimate {
            cells: 10,
            dofs: 100,
            nnz: 1 << 20,
            matrices: 16 << 20,
            ..Estimate::default()
        };
        let say = |e: &Estimate| line(&json!({"budget_bytes": 1u64 << 30, "estimate": e.json()}));
        let none = say(&e);
        assert!(none.starts_with("memory: about 47.0 MiB"), "{none}");
        assert!(
            none.contains("assembling 16.0 MiB), and what the linear"),
            "{none}"
        );
        e.solver = Some(("a.solver".into(), 48 << 20));
        let some = say(&e);
        assert!(some.starts_with("memory: about 79.0 MiB"), "{some}");
        assert!(some.ends_with("solver: about 48.0 MiB)"), "{some}");
    }

    #[test]
    fn the_estimate_has_the_fields_at_quadrature_points() {
        let mut e = Estimate {
            points: 32 << 20,
            ..Estimate::default()
        };
        let say = |e: &Estimate| line(&json!({"budget_bytes": 1u64 << 30, "estimate": e.json()}));
        let some = say(&e);
        assert!(some.starts_with("memory: about 47.0 MiB"), "{some}");
        assert!(some.contains("quadrature points 32.0 MiB"), "{some}");
        e.points = 0;
        assert!(!say(&e).contains("quadrature"));
        // The same numbers as the rules themselves have.
        assert_eq!([2, 4].map(|q| Shape::Hex.points(q)), [8, 27]);
        assert_eq!([2, 4].map(|q| Shape::Tri.points(q)), [6, 12]);
    }

    #[test]
    fn outputs_count_until_they_are_written() {
        let mut times = Times {
            unit: fem_units::Unit::ONE,
            start: 0.0,
            end: 10.0,
            dt0: 0.1,
            max_rejects: 1,
            outputs: (0..=100).map(|k| f64::from(k) / 10.0).collect(),
            every_steps: None,
            checkpoint_every: None,
            checkpoint_steps: None,
            checkpoint_keep: 1,
            interpolate: false,
        };
        let mut e = Estimate {
            dofs: 1000,
            ..Estimate::default()
        };
        let none = e.total();
        e.keep_outputs(&times, false);
        assert_eq!(e.outputs, 101 * 8000);
        assert_eq!(e.total(), none + 101 * 8000);
        e.keep_outputs(&times, true);
        assert_eq!(e.outputs, 202 * 8000);
        times.checkpoint_every = Some(1.0);
        e.keep_outputs(&times, false);
        assert_eq!(e.outputs, 11 * 8000);
        let say = line(&json!({"budget_bytes": 1u64 << 30, "estimate": e.json()}));
        assert!(say.contains(", outputs 85.9 KiB"), "{say}");
        // They do not stay in memory when there is no room.
        e.cap_outputs(none + 5);
        assert_eq!(e.outputs, 5);
        e.cap_outputs(0);
        assert_eq!(e.outputs, 0);
    }

    #[test]
    fn a_budget_to_try_is_larger_and_round() {
        let ram = 64 << 30;
        assert_eq!(budget_for(100 << 20, ram).unwrap(), "130M");
        assert_eq!(budget_for(7 << 20, ram).unwrap(), "9M");
        assert_eq!(budget_for(20 << 30, ram).unwrap(), "26G");
        assert_eq!(budget_for(60 << 30, ram), None);
        assert!(try_budget(60 << 30, ram).starts_with("take fewer cells"));
    }

    #[test]
    fn numbers_are_said_in_their_unit() {
        assert_eq!(bytes(1000), "1000 B");
        assert_eq!(bytes(3 << 29), "1.5 GiB");
        assert_eq!(count(9999), "9999");
        assert_eq!(count(1_250_000), "1.2 million");
    }
}
