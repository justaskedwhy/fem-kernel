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
//! The counts are those of a box grid whose boxes are cells, or two
//! triangles, or six tetrahedra. The entries of a matrix are the pairs of
//! dofs that share a cell: over all entities of the inside, with changing
//! sign, the squares of the dofs of each (a pair is in the closure of one
//! entity or more, and those add up to one). The boundary is left out. Where
//! values are prescribed the rows are nearly empty; the smallest size that
//! is certain counts only the boxes that touch no side.

use serde_json::{Value, json};

use crate::expect::{Study, Vary};
use crate::lower::Forms;
use crate::resolve::Pipeline;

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
    /// Bytes of one kept time step, for a transient problem.
    pub step: Option<u64>,
}

/// A cell type in a box grid.
struct Kind {
    /// Entities per box: kind and number, points first.
    parts: &'static [(Shape, u64)],
    /// Its dimension.
    dim: u32,
}

#[derive(Copy, Clone, PartialEq)]
enum Shape {
    Point,
    Line,
    Tri,
    Quad,
    Tet,
    Hex,
}

impl Shape {
    fn dim(self) -> u32 {
        match self {
            Shape::Point => 0,
            Shape::Line => 1,
            Shape::Tri | Shape::Quad => 2,
            Shape::Tet | Shape::Hex => 3,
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

/// The number of cells along each axis, and the cell type and its order.
fn grid(pipe: &Pipeline, study: Option<&Study>, dim: u8) -> Option<Grid> {
    let m = pipe.mesher.as_ref()?;
    // Only the mesh itself can say what a transform makes of it.
    let changed = pipe.spans.iter().any(|s| s.replaces("mesh_transform"));
    if changed || !pipe.transforms.is_empty() {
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
    pipe: &Pipeline,
    forms: &Forms,
    study: Option<&Study>,
    dim: u8,
) -> Option<Estimate> {
    if pipe.solver().is_some() {
        return None;
    }
    let g = grid(pipe, study, dim)?;
    let spaces: Vec<Space> = forms
        .fields
        .iter()
        .map(|f| space(pipe, f))
        .collect::<Option<_>>()?;
    let boxes = g.boxes()?;
    let inner =
        g.n.iter()
            .fold(1, |a: u64, n| a.saturating_mul(n.saturating_sub(2)));
    let (cell, per_box) = g.kind.cells();
    let cells = boxes.checked_mul(per_box)?;
    let mut dofs = 0u64;
    for s in &spaces {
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
    // As fem-exec reserves them before a solve.
    let stored = match forms.stepped() {
        true => forms.orders.len() as u64,
        false => 0,
    };
    let vectors = dofs.checked_mul(8 * 8)?;
    let nodes = g.nodes(g.order)?;
    Some(Estimate {
        cells,
        dofs,
        nnz,
        mesh: nodes * 24 + cells.checked_mul(cell.nodes(g.order) * 4)?,
        matrices: nnz.checked_mul(16 + 12 * stored)?,
        vectors,
        least: surely.checked_mul(16)?.checked_add(vectors)?,
        step: forms.stepped().then_some(dofs * 8),
    })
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

impl Estimate {
    /// All of it, without the kept time steps.
    pub fn total(&self) -> u64 {
        self.mesh
            .saturating_add(self.matrices)
            .saturating_add(self.vectors)
    }

    /// For plan.json.
    pub fn json(&self) -> Value {
        json!({
            "cells": self.cells, "dofs": self.dofs, "nnz": self.nnz,
            "total": self.total(), "mesh": self.mesh, "matrices": self.matrices,
            "vectors": self.vectors, "least": self.least, "per_kept_step": self.step,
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
    format!(
        "memory: about {}{of} for {} cells and {} unknowns (mesh {}, matrices {}, vectors {}), and what the linear solver itself takes{step}",
        bytes(total),
        count(cells),
        count(dofs),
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
    fn numbers_are_said_in_their_unit() {
        assert_eq!(bytes(1000), "1000 B");
        assert_eq!(bytes(3 << 29), "1.5 GiB");
        assert_eq!(count(9999), "9999");
        assert_eq!(count(1_250_000), "1.2 million");
    }
}
