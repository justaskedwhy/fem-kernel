//! Constraint folding (D-022, D-090).
//!
//! A constraint `u_c = sum_m a_cm u_m + g_c` may name masters that are
//! constrained themselves (acyclic, checked by fem-space); the map
//! resolves every constrained dof to free masters once, so that
//! `u = T u_f + g`. Assembly then writes `T^T K T` into the free rows and
//! columns, `T^T (b - K g)` into the free entries of the right-hand side,
//! and an identity row with value `g_c` for each constrained dof.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use fem_space::Constraints;

use crate::csr::{CsrMatrix, Pattern};
use crate::{AssemblyError, Reduced, Result, add};

/// Free masters with weights, and the carried value.
type Resolved = (Vec<(i32, f64)>, f64);

/// Constraints resolved to free masters.
#[derive(Clone, Debug, Default)]
pub struct ConstraintMap {
    /// Per dof: index into `rows` when constrained, else -1.
    slot: Vec<i32>,
    /// Constrained dofs, ascending.
    dofs: Vec<i32>,
    /// Per constrained dof (same order as `dofs`): offsets into `masters`.
    offsets: Vec<usize>,
    /// Free masters and weights.
    masters: Vec<(i32, f64)>,
    /// Effective values: `g_c` plus the values carried by constrained
    /// masters.
    g: Vec<f64>,
}

impl ConstraintMap {
    /// Resolves `constraints` over `n` dofs.
    pub fn new(constraints: Option<&Constraints>, n: usize) -> Result<ConstraintMap> {
        let Some(c) = constraints.filter(|c| !c.is_empty()) else {
            return Ok(ConstraintMap {
                slot: Vec::new(),
                ..Default::default()
            });
        };
        c.check(n, "assembly")?;
        let mut row_of = vec![-1i64; n];
        for (k, &d) in c.rows.iter().enumerate() {
            row_of[d as usize] = k as i64;
        }
        // Resolve each row depth-first, memoised (acyclic per the check).
        let mut done: Vec<Option<Resolved>> = vec![None; c.len()];
        for start in 0..c.len() {
            let mut stack = vec![start];
            while let Some(&k) = stack.last() {
                if done[k].is_some() {
                    stack.pop();
                    continue;
                }
                let (_, cols, vals) = c.row(k);
                let pending: Vec<usize> = cols
                    .iter()
                    .filter_map(|&m| {
                        let r = row_of[m as usize];
                        (r >= 0 && done[r as usize].is_none()).then_some(r as usize)
                    })
                    .collect();
                if !pending.is_empty() {
                    stack.extend(pending);
                    continue;
                }
                let mut acc: Vec<(i32, f64)> = Vec::new();
                let mut g = c.rhs.as_ref().map_or(0.0, |r| r[k]);
                for (&m, &a) in cols.iter().zip(vals) {
                    let r = row_of[m as usize];
                    if r < 0 {
                        acc.push((m, a));
                    } else {
                        let (sub, gs) = done[r as usize].as_ref().expect("resolved");
                        acc.extend(sub.iter().map(|&(mm, b)| (mm, a * b)));
                        g += a * gs;
                    }
                }
                // Merge duplicates in master order (deterministic).
                acc.sort_by_key(|&(m, _)| m);
                let mut merged: Vec<(i32, f64)> = Vec::with_capacity(acc.len());
                for (m, a) in acc {
                    match merged.last_mut() {
                        Some(l) if l.0 == m => l.1 += a,
                        _ => merged.push((m, a)),
                    }
                }
                done[k] = Some((merged, g));
                stack.pop();
            }
        }
        let mut order: Vec<usize> = (0..c.len()).collect();
        order.sort_by_key(|&k| c.rows[k]);
        let mut map = ConstraintMap {
            slot: vec![-1; n],
            ..Default::default()
        };
        map.offsets.push(0);
        for (i, k) in order.into_iter().enumerate() {
            let d = c.rows[k];
            map.slot[d as usize] = i as i32;
            map.dofs.push(d);
            let (m, g) = done[k].take().expect("resolved");
            map.masters.extend(m);
            map.offsets.push(map.masters.len());
            map.g.push(g);
        }
        Ok(map)
    }

    /// True when nothing is constrained.
    pub fn is_empty(&self) -> bool {
        self.dofs.is_empty()
    }

    /// Constrained dofs, ascending.
    pub fn constrained(&self) -> impl Iterator<Item = i32> + '_ {
        self.dofs.iter().copied()
    }

    /// Effective value of constrained dof `d` (0 when free).
    pub fn value(&self, d: i32) -> f64 {
        match self.slot_of(d) {
            Some(i) => self.g[i],
            None => 0.0,
        }
    }

    fn slot_of(&self, d: i32) -> Option<usize> {
        self.slot
            .get(d as usize)
            .copied()
            .filter(|&s| s >= 0)
            .map(|s| s as usize)
    }

    /// Free dofs `d` stands for, with weights: `[(d, 1)]` when free.
    pub fn expand(&self, d: i32) -> Expand<'_> {
        match self.slot_of(d) {
            None => Expand::Free(Some(d)),
            Some(i) => Expand::Masters(self.masters[self.offsets[i]..self.offsets[i + 1]].iter()),
        }
    }

    /// Pushes the rows `d` writes to.
    pub(crate) fn expand_rows(&self, d: i32, out: &mut Vec<i32>) {
        out.extend(self.expand(d).map(|(r, _)| r));
    }

    /// Sets the diagonal of every constrained row to 1 (its other entries
    /// stay 0, since folding never writes them).
    pub(crate) fn identity_rows(&self, m: &mut CsrMatrix) -> Result<()> {
        for &d in &self.dofs {
            let k = m.pattern.pos(d, d)?;
            m.data[k] = 1.0;
        }
        Ok(())
    }

    /// Writes the values of constrained entries into `b`.
    pub(crate) fn set_values(&self, b: &mut [f64]) {
        for (i, &d) in self.dofs.iter().enumerate() {
            b[d as usize] = self.g[i];
        }
    }

    /// Copies constrained entries of `x` into `y` (identity rows).
    pub(crate) fn copy_constrained(&self, x: &[f64], y: &mut [f64]) {
        for &d in &self.dofs {
            y[d as usize] = x[d as usize];
        }
    }
}

/// Iterator of [`ConstraintMap::expand`].
#[derive(Clone, Debug)]
pub enum Expand<'a> {
    /// A free dof.
    Free(Option<i32>),
    /// The masters of a constrained dof.
    Masters(std::slice::Iter<'a, (i32, f64)>),
}

impl Iterator for Expand<'_> {
    type Item = (i32, f64);
    fn next(&mut self) -> Option<(i32, f64)> {
        match self {
            Expand::Free(d) => d.take().map(|d| (d, 1.0)),
            Expand::Masters(it) => it.next().copied(),
        }
    }
}

/// Adds one local matrix (`rows x cols`, row-major, times `scale`).
/// With `lift`, the part that a constrained column's value carries goes
/// to the right-hand side: `b_r -= w_r K_rc g_c`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scatter_matrix(
    cmap: &ConstraintMap,
    pat: &Pattern,
    data: &[AtomicU64],
    b: &[AtomicU64],
    rows: &[i32],
    cols: &[i32],
    local: &[f64],
    scale: f64,
    lift: bool,
) -> Result<()> {
    let nc = cols.len();
    for (i, &r) in rows.iter().enumerate() {
        for (rr, wr) in cmap.expand(r) {
            for (j, &c) in cols.iter().enumerate() {
                let v = local[i * nc + j] * scale * wr;
                if v == 0.0 {
                    continue;
                }
                for (cc, wc) in cmap.expand(c) {
                    add(&data[pat.pos(rr, cc)?], v * wc);
                }
                if lift {
                    let g = cmap.value(c);
                    if g != 0.0 {
                        add(&b[rr as usize], -v * g);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Adds one local vector.
pub(crate) fn scatter_vector(
    cmap: &ConstraintMap,
    b: &[AtomicU64],
    rows: &[i32],
    local: &[f64],
    scale: f64,
) {
    for (i, &r) in rows.iter().enumerate() {
        let v = local[i] * scale;
        for (rr, wr) in cmap.expand(r) {
            add(&b[rr as usize], v * wr);
        }
    }
}

/// `y += (T^T K T) x` for one local matrix.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scatter_action(
    cmap: &ConstraintMap,
    y: &[AtomicU64],
    x: &[f64],
    rows: &[i32],
    cols: &[i32],
    local: &[f64],
    scale: f64,
) {
    let nc = cols.len();
    // Local x after folding: sum_c' w_c x_c'.
    let xl: Vec<f64> = cols
        .iter()
        .map(|&c| cmap.expand(c).map(|(cc, w)| w * x[cc as usize]).sum())
        .collect();
    for (i, &r) in rows.iter().enumerate() {
        let s: f64 = (0..nc).map(|j| local[i * nc + j] * xl[j]).sum::<f64>() * scale;
        for (rr, wr) in cmap.expand(r) {
            add(&y[rr as usize], s * wr);
        }
    }
}

/// `T^T A T` for a matrix assembled without constraints, over a pattern with
/// the constraints folded in, and identity rows for the constrained dofs:
/// what [`crate::assemble_matrix`] gives with these constraints.
pub fn fold_matrix(
    constraints: &Constraints,
    a: &CsrMatrix,
    pattern: &Arc<Pattern>,
) -> Result<CsrMatrix> {
    let (p, n) = (&a.pattern, a.pattern.rows);
    let cmap = ConstraintMap::new(Some(constraints), n)?;
    let mut out = CsrMatrix::zeros(pattern.clone());
    for r in 0..n {
        for k in p.indptr[r] as usize..p.indptr[r + 1] as usize {
            // An entry that is only stored need not have a place.
            if a.data[k] == 0.0 {
                continue;
            }
            for (row, x) in cmap.expand(r as i32) {
                for (col, y) in cmap.expand(p.indices[k]) {
                    out.data[pattern.pos(row, col)?] += x * y * a.data[k];
                }
            }
        }
    }
    cmap.identity_rows(&mut out)?;
    Ok(out)
}

/// `T^T v` for a vector assembled without constraints (a residual or an
/// action): each constrained entry goes to its masters and becomes 0, so
/// the result is the right-hand side of a homogeneous (increment) solve.
pub fn fold_vector(constraints: &Constraints, v: &[f64]) -> Result<Vec<f64>> {
    let cmap = ConstraintMap::new(Some(constraints), v.len())?;
    let mut out = v.to_vec();
    for (i, &d) in cmap.dofs.iter().enumerate() {
        let x = out[d as usize];
        out[d as usize] = 0.0;
        for &(m, a) in &cmap.masters[cmap.offsets[i]..cmap.offsets[i + 1]] {
            out[m as usize] += a * x;
        }
    }
    Ok(out)
}

/// Constrained values from their masters after a solve:
/// `u_c = sum_m a_cm u_m + g_c` (masters resolved to free dofs).
pub fn distribute(constraints: &Constraints, u: &mut [f64]) -> Result<()> {
    let cmap = ConstraintMap::new(Some(constraints), u.len())?;
    for (i, &d) in cmap.dofs.iter().enumerate() {
        let v: f64 = cmap.masters[cmap.offsets[i]..cmap.offsets[i + 1]]
            .iter()
            .map(|&(m, a)| a * u[m as usize])
            .sum::<f64>()
            + cmap.g[i];
        u[d as usize] = v;
    }
    Ok(())
}

/// The free block of a folded system.
pub(crate) fn reduced(
    a: &CsrMatrix,
    b: Option<&[f64]>,
    constraints: &Constraints,
) -> Result<Reduced> {
    let p = &a.pattern;
    if p.rows != p.cols {
        return Err(AssemblyError::SpaceMismatch(
            "reduced_system needs a square matrix".into(),
        ));
    }
    let cmap = ConstraintMap::new(Some(constraints), p.rows)?;
    let mut new_of = vec![-1i32; p.rows];
    let mut free = Vec::new();
    for (d, slot) in new_of.iter_mut().enumerate() {
        if cmap.slot_of(d as i32).is_none() {
            *slot = free.len() as i32;
            free.push(d as i32);
        }
    }
    let mut indptr = vec![0i64];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for &r in &free {
        let r = r as usize;
        for k in p.indptr[r] as usize..p.indptr[r + 1] as usize {
            let c = new_of[p.indices[k] as usize];
            if c >= 0 {
                indices.push(c);
                data.push(a.data[k]);
            }
        }
        indptr.push(indices.len() as i64);
    }
    let mut h = blake3::Hasher::new();
    h.update(&p.key.0);
    h.update(b"reduced");
    let pattern = Pattern {
        rows: free.len(),
        cols: free.len(),
        indptr,
        indices,
        key: fem_ids::Hash256(*h.finalize().as_bytes()),
    };
    let rhs = b.map_or_else(Vec::new, |b| free.iter().map(|&d| b[d as usize]).collect());
    Ok(Reduced {
        free,
        constrained: cmap.dofs.clone(),
        kff: CsrMatrix {
            pattern: std::sync::Arc::new(pattern),
            data,
        },
        rhs,
    })
}
