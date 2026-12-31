//! Splitting some of the cells: which ones, and where the others meet them.

use std::collections::{HashMap, HashSet};

use super::*;

/// Straight edges are met in the middle up to this share of their length.
const CLOSE: f64 = 1e-9;

/// The fewest cells with the share `theta` of the squared error, and all
/// that are as bad as the last of them: a symmetric mesh stays symmetric.
pub fn mark(errors: &[f64], theta: f64) -> Vec<bool> {
    let mut order: Vec<usize> = (0..errors.len()).collect();
    order.sort_by(|&a, &b| errors[b].total_cmp(&errors[a]).then(a.cmp(&b)));
    let all: f64 = order.iter().map(|&c| errors[c].powi(2)).sum();
    let mut out = vec![false; errors.len()];
    let (mut sum, mut last) = (0.0, f64::INFINITY);
    for c in order {
        let e = errors[c];
        if e <= 0.0 || (sum >= theta * all && e < last * (1.0 - 1e-9)) {
            break;
        }
        out[c] = true;
        sum += e * e;
        last = e;
    }
    out
}

type Pair = (i32, i32);

fn pair(a: i32, b: i32) -> Pair {
    (a.min(b), a.max(b))
}

/// The vertices of cell `i`, in the order of its reference cell.
fn vertices(b: &Block, reg: &RefCellRegistry, i: usize) -> Vec<i32> {
    let layout = reg.get(b.cell).layout(b.order).expect("orders 1 and 2");
    let c = &b.conn[i * b.nodes..(i + 1) * b.nodes];
    layout.vertex_nodes.iter().map(|&n| c[n as usize]).collect()
}

/// The entities of dimension `d` of cell `i`, by their vertices.
fn parts(b: &Block, reg: &RefCellRegistry, i: usize, d: u8) -> Vec<Vec<i32>> {
    let v = vertices(b, reg, i);
    let cell = reg.get(b.cell);
    if d == 0 {
        return v.iter().map(|&v| vec![v]).collect();
    }
    let all = cell.entities[usize::from(d) - 1].iter();
    all.map(|e| e.iter().map(|&k| v[usize::from(k)]).collect())
        .collect()
}

fn sorted(mut v: Vec<i32>) -> Vec<i32> {
    v.sort_unstable();
    v
}

/// What one step splits.
pub struct Step {
    /// By cell, over all blocks.
    pub cells: Vec<bool>,
    /// The faces of the split cells, by their sorted vertices.
    faces: HashSet<Vec<i32>>,
}

impl Step {
    /// Takes the chosen cells (every one without a choice) and the ones that
    /// have to follow, and notes in `known` the points where finer cells
    /// meet a side of a coarser one already.
    pub fn new(
        g: &Grid,
        reg: &RefCellRegistry,
        chosen: Option<Vec<bool>>,
        known: &mut Points,
        stop: Stop<'_>,
    ) -> Res<Step> {
        if g.cells.iter().any(|b| b.order > 1) {
            return Err(unsupported(
                "refine splits single cells only where their sides are straight (geometry of order 1)".into(),
            ));
        }
        let count: usize = g.cells.iter().map(|b| b.conn.len() / b.nodes).sum();
        let mut cells = chosen.unwrap_or_else(|| vec![true; count]);
        let each = || {
            let of = |b: &'_ Block| b.conn.len() / b.nodes;
            g.cells
                .iter()
                .flat_map(move |b| (0..of(b)).map(move |i| (b, i)))
        };
        let edges: Vec<Vec<Pair>> = each()
            .map(|(b, i)| {
                let e = parts(b, reg, i, 1);
                e.iter().map(|e| pair(e[0], e[1])).collect()
            })
            .collect();
        if g.meta["hanging_faces"] == json!(true) {
            let middle = middles(g, &edges, stop)?;
            for (&(a, b), &m) in &middle {
                known.insert(key(&[a, b], &[32, 32]), m);
            }
            // Edges on the sides of a coarser cell, with that cell.
            let mut on: HashMap<Pair, Vec<usize>> = HashMap::new();
            for (c, e) in edges.iter().enumerate() {
                let met = e.iter().filter_map(|e| Some((*e, *middle.get(e)?)));
                let met: Vec<(Pair, i32)> = met.collect();
                for (k, ((a, b), m)) in met.iter().enumerate() {
                    let halves = [pair(*a, *m), pair(*m, *b)];
                    let across = met[..k].iter().map(|x| pair(x.1, *m));
                    for p in halves.into_iter().chain(across) {
                        on.entry(p).or_default().push(c);
                    }
                }
            }
            let mut todo: Vec<usize> = (0..count).filter(|&c| cells[c]).collect();
            while let Some(c) = todo.pop() {
                for &up in edges[c].iter().filter_map(|e| on.get(e)).flatten() {
                    if !cells[up] {
                        cells[up] = true;
                        todo.push(up);
                    }
                }
            }
            centres(g, reg, &edges, &middle, known);
        }
        let mut faces = HashSet::new();
        for ((b, i), _) in each().zip(&cells).filter(|x| *x.1) {
            let d = reg.get(b.cell).dim.saturating_sub(1);
            faces.extend(parts(b, reg, i, d).into_iter().map(sorted));
        }
        Ok(Step { cells, faces })
    }

    /// Whether a facet is split: with a cell it is a face of.
    pub fn facet(&self, b: &Block, reg: &RefCellRegistry, i: usize) -> bool {
        self.faces.contains(&sorted(vertices(b, reg, i)))
    }

    /// Whether a cell that stays has a finer neighbour now.
    pub fn hangs(&self, g: &Grid, reg: &RefCellRegistry, known: &Points) -> bool {
        let mut first = 0;
        g.cells.iter().any(|b| {
            let n = b.conn.len() / b.nodes;
            let mut stay = (0..n).filter(|i| !self.cells[first + i]);
            let hangs = reg.get(b.cell).dim > 1
                && stay.any(|i| {
                    let e = parts(b, reg, i, 1);
                    e.iter().any(|e| known.contains_key(&key(e, &[32, 32])))
                });
            first += n;
            hangs
        })
    }
}

fn at(g: &Grid, n: i32) -> [f64; 3] {
    [0, 1, 2].map(|d| g.points[3 * n as usize + d])
}

fn far(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f64>().sqrt()
}

fn mean(g: &Grid, v: &[i32]) -> [f64; 3] {
    let sum = |d: usize| v.iter().map(|&n| at(g, n)[d]).sum::<f64>();
    [0, 1, 2].map(|d| sum(d) / v.len() as f64)
}

/// The vertices joined to each vertex by an edge.
fn neighbours(edges: &[Vec<Pair>]) -> HashMap<i32, Vec<i32>> {
    let mut near: HashMap<i32, Vec<i32>> = HashMap::new();
    for (a, b) in edges.iter().flatten().collect::<HashSet<_>>() {
        near.entry(*a).or_default().push(*b);
        near.entry(*b).or_default().push(*a);
    }
    near
}

/// The edges that have a vertex of finer cells in their middle.
fn middles(g: &Grid, edges: &[Vec<Pair>], stop: Stop<'_>) -> Res<HashMap<Pair, i32>> {
    let near = neighbours(edges);
    let mut out = HashMap::new();
    for (i, &(a, b)) in edges.iter().flatten().enumerate() {
        stop.at(i)?;
        let (mid, long) = (mean(g, &[a, b]), far(at(g, a), at(g, b)));
        let half = |m: &&i32| near[&b].contains(m) && far(at(g, **m), mid) <= CLOSE * long;
        if let Some(m) = near[&a].iter().find(half) {
            out.insert((a, b), *m);
        }
    }
    Ok(out)
}

/// Notes the vertices of finer cells in the middle of quadrilateral faces.
fn centres(
    g: &Grid,
    reg: &RefCellRegistry,
    edges: &[Vec<Pair>],
    middle: &HashMap<Pair, i32>,
    known: &mut Points,
) {
    let hexes = g.cells.iter().filter(|b| b.cell == CellTypeId::HEX);
    let mut near = None;
    for b in hexes {
        for i in 0..b.conn.len() / b.nodes {
            for f in parts(b, reg, i, 2) {
                // Tensor order: 0-1 and 2-3 are opposite edges.
                let m = |a: usize, b: usize| middle.get(&pair(f[a], f[b]));
                let (Some(p), Some(q)) = (m(0, 1), m(2, 3)) else {
                    continue;
                };
                let near = near.get_or_insert_with(|| neighbours(edges));
                let (mid, long) = (mean(g, &f), far(at(g, f[0]), at(g, f[3])));
                let is = |c: &&i32| near[q].contains(c) && far(at(g, **c), mid) <= CLOSE * long;
                if let Some(c) = near[p].iter().find(is) {
                    known.insert(key(&f, &[16; 4]), *c);
                }
            }
        }
    }
}

/// The points in the middle of an edge or a face of a cell, with its
/// vertices: finer cells meet a coarser one there.
pub fn hanging(g: &Grid, reg: &RefCellRegistry, known: &Points) -> Vec<(i32, Vec<i32>)> {
    let mut out = HashMap::new();
    for b in &g.cells {
        let hex = b.cell == CellTypeId::HEX;
        for i in 0..b.conn.len() / b.nodes {
            let faces = if hex { parts(b, reg, i, 2) } else { Vec::new() };
            for e in parts(b, reg, i, 1).into_iter().chain(faces) {
                let w = vec![64 / e.len() as u8; e.len()];
                if let Some(p) = known.get(&key(&e, &w)) {
                    out.insert(*p, e);
                }
            }
        }
    }
    let mut out: Vec<_> = out.into_iter().collect();
    out.sort_unstable();
    out
}

/// Puts these points back in the middle after their vertices moved, which
/// may be such points themselves.
pub fn hold(points: &mut [f64], hanging: &[(i32, Vec<i32>)]) {
    for _ in 0..hanging.len() {
        let mut moved = false;
        for (p, v) in hanging {
            for d in 0..3 {
                let sum: f64 = v.iter().map(|&n| points[3 * n as usize + d]).sum();
                let (new, at) = (sum / v.len() as f64, 3 * *p as usize + d);
                moved |= (new - points[at]).abs() > 1e-14 * new.abs();
                points[at] = new;
            }
        }
        if !moved {
            break;
        }
    }
}
