//! Preconditioners. All of them are fixed linear maps, so plain (not
//! flexible) Krylov methods apply; Jacobi and AMG are symmetric positive
//! definite for such matrices, as CG needs.

use fem_module_rt::{Res, Stop, codes, fail};

use crate::csr::Csr;

/// Coarse levels stop at this size and are solved by a dense LU.
const COARSEST: usize = 200;
const MAX_LEVELS: usize = 20;
const NONE: usize = usize::MAX;

/// An approximate inverse.
#[derive(Debug)]
pub enum Precond {
    /// The identity.
    None,
    /// Inverse diagonal.
    Jacobi(Vec<f64>),
    /// Incomplete LU without fill, L (unit diagonal) and U in one matrix.
    Ilu0 { lu: Csr, diag: Vec<usize> },
    /// Smoothed-aggregation multigrid, one V(1,1) cycle.
    Amg(Amg),
}

fn diagonal(a: &Csr) -> Res<Vec<f64>> {
    (0..a.n)
        .map(|r| {
            let row = a.indptr[r]..a.indptr[r + 1];
            let d = row.into_iter().find(|&k| a.indices[k] == r);
            match d.map(|k| a.data[k]) {
                Some(d) if d != 0.0 => Ok(d),
                _ => Err(fail(
                    codes::LINALG_BREAKDOWN,
                    format!("row {r} has a zero on the diagonal; use the direct solver"),
                )),
            }
        })
        .collect()
}

impl Precond {
    /// Inverse diagonal.
    pub fn jacobi(a: &Csr) -> Res<Precond> {
        Ok(Precond::Jacobi(
            diagonal(a)?.iter().map(|d| 1.0 / d).collect(),
        ))
    }

    /// Incomplete LU on the pattern of `a`.
    pub fn ilu0(a: &Csr, stop: Stop<'_>) -> Res<Precond> {
        diagonal(a)?;
        let mut lu = a.clone();
        let mut diag = vec![0; a.n];
        let mut at = vec![NONE; a.n];
        for r in 0..a.n {
            stop.at(r)?;
            let row = lu.indptr[r]..lu.indptr[r + 1];
            for k in row.clone() {
                at[lu.indices[k]] = k;
            }
            for k in row.clone() {
                let c = lu.indices[k];
                if c >= r {
                    break;
                }
                let l = lu.data[k] / lu.data[diag[c]];
                lu.data[k] = l;
                for m in diag[c] + 1..lu.indptr[c + 1] {
                    if at[lu.indices[m]] != NONE {
                        lu.data[at[lu.indices[m]]] -= l * lu.data[m];
                    }
                }
            }
            diag[r] = at[r];
            if lu.data[diag[r]] == 0.0 || !lu.data[diag[r]].is_finite() {
                return Err(fail(
                    codes::LINALG_BREAKDOWN,
                    format!("ILU(0) met a zero pivot in row {r}"),
                ));
            }
            for k in row {
                at[lu.indices[k]] = NONE;
            }
        }
        Ok(Precond::Ilu0 { lu, diag })
    }

    /// Multigrid for symmetric positive definite matrices.
    pub fn amg(a: &Csr, near: Near, strength: f64, stop: Stop<'_>) -> Res<Precond> {
        Amg::new(a, near, strength, stop).map(Precond::Amg)
    }

    /// Name for the report.
    pub fn name(&self) -> String {
        match self {
            Precond::None => "no preconditioner".into(),
            Precond::Jacobi(_) => "Jacobi".into(),
            Precond::Ilu0 { .. } => "ILU(0)".into(),
            Precond::Amg(a) => format!("smoothed-aggregation AMG, {} levels", a.levels.len() + 1),
        }
    }

    /// `z = M^-1 r`.
    pub fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Precond::None => z.copy_from_slice(r),
            Precond::Jacobi(d) => {
                for ((z, r), d) in z.iter_mut().zip(r).zip(d) {
                    *z = r * d;
                }
            }
            Precond::Ilu0 { lu, diag } => {
                for i in 0..lu.n {
                    let below = lu.indptr[i]..diag[i];
                    z[i] = r[i] - below.map(|k| lu.data[k] * z[lu.indices[k]]).sum::<f64>();
                }
                for i in (0..lu.n).rev() {
                    let above = diag[i] + 1..lu.indptr[i + 1];
                    let s: f64 = above.map(|k| lu.data[k] * z[lu.indices[k]]).sum();
                    z[i] = (z[i] - s) / lu.data[diag[i]];
                }
            }
            Precond::Amg(a) => a.cycle(0, r, z),
        }
    }
}

/// Rows of a rectangular CSR matrix.
#[derive(Debug, Default, Clone)]
struct Rect {
    cols: usize,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    data: Vec<f64>,
}

impl Rect {
    fn rows(&self) -> usize {
        self.indptr.len() - 1
    }

    fn of(a: &Csr) -> Rect {
        Rect {
            cols: a.n,
            indptr: a.indptr.clone(),
            indices: a.indices.clone(),
            data: a.data.clone(),
        }
    }

    fn transpose(&self) -> Rect {
        let mut indptr = vec![0; self.cols + 1];
        for &c in &self.indices {
            indptr[c + 1] += 1;
        }
        for c in 0..self.cols {
            indptr[c + 1] += indptr[c];
        }
        let mut next = indptr.clone();
        let mut indices = vec![0; self.indices.len()];
        let mut data = vec![0.0; self.indices.len()];
        for r in 0..self.rows() {
            for k in self.indptr[r]..self.indptr[r + 1] {
                let at = &mut next[self.indices[k]];
                indices[*at] = r;
                data[*at] = self.data[k];
                *at += 1;
            }
        }
        Rect {
            cols: self.rows(),
            indptr,
            indices,
            data,
        }
    }

    /// `self * b`, rows sorted.
    fn times(&self, b: &Rect, stop: Stop<'_>) -> Res<Rect> {
        let mut out = Rect {
            cols: b.cols,
            indptr: vec![0],
            ..Rect::default()
        };
        let mut sum = vec![0.0; b.cols];
        let mut seen = vec![false; b.cols];
        let mut row: Vec<usize> = Vec::new();
        for r in 0..self.rows() {
            stop.at(r)?;
            for k in self.indptr[r]..self.indptr[r + 1] {
                let (c, v) = (self.indices[k], self.data[k]);
                for m in b.indptr[c]..b.indptr[c + 1] {
                    let j = b.indices[m];
                    if !seen[j] {
                        seen[j] = true;
                        row.push(j);
                    }
                    sum[j] += v * b.data[m];
                }
            }
            row.sort_unstable();
            for j in row.drain(..) {
                out.indices.push(j);
                out.data.push(sum[j]);
                sum[j] = 0.0;
                seen[j] = false;
            }
            out.indptr.push(out.indices.len());
        }
        Ok(out)
    }

    /// `y += self * x`.
    fn add_mul(&self, x: &[f64], y: &mut [f64]) {
        for (r, y) in y.iter_mut().enumerate() {
            let row = self.indptr[r]..self.indptr[r + 1];
            *y += row.map(|k| self.data[k] * x[self.indices[k]]).sum::<f64>();
        }
    }
}

#[derive(Debug)]
struct Level {
    a: Csr,
    diag: Vec<f64>,
    /// Prolongation and its transpose.
    p: Rect,
    r: Rect,
}

/// What multigrid must leave alone on coarse levels: the vectors that the
/// matrix almost maps to zero (rigid-body modes in elasticity), and which
/// dofs sit at one node.
#[derive(Debug, Clone)]
pub struct Near {
    /// Vectors.
    k: usize,
    /// `(n, k)`, one row per dof.
    modes: Vec<f64>,
    /// The first dof of every node, and the number of dofs.
    nodes: Vec<usize>,
}

impl Near {
    /// Without any knowledge: the constant vector, every dof a node.
    pub fn constant(n: usize) -> Near {
        Near {
            k: 1,
            modes: vec![1.0; n],
            nodes: (0..=n).collect(),
        }
    }

    /// The kernel's `near_nullspace` `(n, k)`.
    pub fn with_modes(mut self, k: usize, modes: &[f64]) -> Near {
        self.k = k;
        self.modes = modes.to_vec();
        self
    }

    /// Blocks of `(start, size, block size)`; dofs in none are single.
    pub fn with_blocks(mut self, blocks: &[(usize, usize, usize)]) -> Near {
        let n = *self.nodes.last().unwrap_or(&0);
        let mut first = vec![true; n + 1];
        for &(start, size, b) in blocks {
            let end = (start + size).min(n);
            for (k, f) in first[start.min(end)..end].iter_mut().enumerate() {
                *f = k % b.max(1) == 0;
            }
        }
        self.nodes = (0..=n).filter(|&d| first[d]).collect();
        self
    }

    fn count(&self) -> usize {
        self.nodes.len() - 1
    }

    /// The matrix between nodes: the size (Frobenius norm) of every block.
    /// Rows that hold nothing but their diagonal, as those of fixed dofs,
    /// lose their modes: the smoother solves them exactly.
    fn condense(&mut self, a: &Csr, stop: Stop<'_>) -> Res<Csr> {
        let n = self.count();
        let mut node_of = vec![0; a.n];
        for i in 0..n {
            node_of[self.nodes[i]..self.nodes[i + 1]].fill(i);
        }
        let mut out = Csr {
            n,
            indptr: vec![0],
            ..Csr::default()
        };
        let mut sum = vec![0.0; n];
        let mut seen = vec![false; n];
        let mut row: Vec<usize> = Vec::new();
        for i in 0..n {
            stop.at(i)?;
            for r in self.nodes[i]..self.nodes[i + 1] {
                let mut alone = true;
                for k in a.indptr[r]..a.indptr[r + 1] {
                    let (c, v) = (a.indices[k], a.data[k]);
                    alone &= c == r || v == 0.0;
                    let j = node_of[c];
                    if !seen[j] {
                        seen[j] = true;
                        row.push(j);
                    }
                    sum[j] += v * v;
                }
                if alone {
                    self.modes[r * self.k..(r + 1) * self.k].fill(0.0);
                }
            }
            row.sort_unstable();
            for j in row.drain(..) {
                out.indices.push(j);
                out.data.push(f64::sqrt(sum[j]));
                sum[j] = 0.0;
                seen[j] = false;
            }
            out.indptr.push(out.indices.len());
        }
        Ok(out)
    }

    /// The tentative prolongation and the coarse modes: in every aggregate
    /// an orthonormal basis `Q` of the modes there, with `modes = Q R`.
    /// `R` is what the modes are on the coarse level.
    fn tentative(&self, of: &[usize], count: usize) -> (Rect, Near) {
        let (k, n) = (self.k, *self.nodes.last().unwrap_or(&0));
        let mut dofs = vec![Vec::new(); count];
        for (i, &c) in of.iter().enumerate().filter(|(_, c)| **c != NONE) {
            dofs[c].extend(self.nodes[i]..self.nodes[i + 1]);
        }
        let mut coarse = Near {
            k,
            modes: Vec::new(),
            nodes: vec![0],
        };
        // Column and values of every row.
        let mut rows: Vec<(usize, Vec<f64>)> = vec![(0, vec![]); n];
        for dofs in &dofs {
            let first = coarse.nodes[coarse.nodes.len() - 1];
            let mut q: Vec<Vec<f64>> = Vec::new();
            let mut r: Vec<Vec<f64>> = Vec::new();
            for m in 0..k {
                let mut v: Vec<f64> = dofs.iter().map(|d| self.modes[d * k + m]).collect();
                let size = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                // Twice is enough.
                for _ in 0..2 {
                    for (q, r) in q.iter().zip(&mut r) {
                        let dot: f64 = q.iter().zip(&v).map(|(q, v)| q * v).sum();
                        r[m] += dot;
                        for (v, q) in v.iter_mut().zip(q) {
                            *v -= dot * q;
                        }
                    }
                }
                let left = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                // A mode the others already make up here, such as the
                // rotation of a single node.
                if left <= 1e-8 * size {
                    continue;
                }
                q.push(v.iter().map(|x| x / left).collect());
                let mut row = vec![0.0; k];
                row[m] = left;
                r.push(row);
            }
            for (i, &d) in dofs.iter().enumerate() {
                rows[d] = (first, q.iter().map(|q| q[i]).collect());
            }
            coarse.nodes.push(first + q.len());
            coarse.modes.extend(r.into_iter().flatten());
        }
        let mut t = Rect {
            cols: coarse.nodes[count],
            indptr: vec![0],
            ..Rect::default()
        };
        for (first, row) in rows {
            for (j, v) in row.into_iter().enumerate().filter(|(_, v)| *v != 0.0) {
                t.indices.push(first + j);
                t.data.push(v);
            }
            t.indptr.push(t.indices.len());
        }
        (t, coarse)
    }
}

/// The hierarchy (Vanek, Mandel, Brezina: smoothed aggregation) over nodes,
/// with symmetric Gauss-Seidel smoothing.
#[derive(Debug)]
pub struct Amg {
    levels: Vec<Level>,
    /// Dense Cholesky factor of the coarsest matrix, row by row.
    coarse: Vec<f64>,
    n: usize,
}

/// Dense Cholesky; empty when the matrix is not positive definite.
fn cholesky(a: &Csr) -> Vec<f64> {
    let n = a.n;
    let mut l = vec![0.0; n * n];
    for r in 0..n {
        for k in a.indptr[r]..a.indptr[r + 1] {
            l[r * n + a.indices[k]] = a.data[k];
        }
    }
    for j in 0..n {
        for i in j..n {
            let dot: f64 = (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum();
            let v = l[i * n + j] - dot;
            if i == j {
                if v.is_nan() || v <= 0.0 {
                    return vec![];
                }
                l[i * n + i] = v.sqrt();
            } else {
                l[i * n + j] = v / l[j * n + j];
            }
        }
    }
    l
}

/// Aggregates of strongly connected rows; `NONE` for rows with no strong
/// neighbour (they are left to the smoother).
fn aggregate(a: &Csr, diag: &[f64], theta: f64, stop: Stop<'_>) -> Res<(Vec<usize>, usize)> {
    let strong = |r: usize| {
        (a.indptr[r]..a.indptr[r + 1])
            .filter(move |&k| {
                let c = a.indices[k];
                c != r && a.data[k].abs() > theta * (diag[r] * diag[c]).abs().sqrt()
            })
            .map(|k| (a.indices[k], a.data[k].abs()))
    };
    let mut of = vec![NONE; a.n];
    let mut count = 0;
    // 1: a row and its neighbours, where none is taken yet.
    for r in 0..a.n {
        stop.at(r)?;
        if of[r] != NONE || strong(r).next().is_none() || strong(r).any(|(c, _)| of[c] != NONE) {
            continue;
        }
        of[r] = count;
        for (c, _) in strong(r) {
            of[c] = count;
        }
        count += 1;
    }
    // 2: the rest join the aggregate they are tied to most.
    let first = of.clone();
    for (r, of) in of.iter_mut().enumerate().filter(|(_, c)| **c == NONE) {
        stop.at(r)?;
        let near = strong(r).filter(|(c, _)| first[*c] != NONE);
        if let Some((c, _)) = near.max_by(|x, y| x.1.total_cmp(&y.1)) {
            *of = first[c];
        }
    }
    // 3: what is still left forms its own aggregates.
    for r in 0..a.n {
        stop.at(r)?;
        if of[r] != NONE || strong(r).next().is_none() {
            continue;
        }
        of[r] = count;
        for (c, _) in strong(r) {
            if of[c] == NONE {
                of[c] = count;
            }
        }
        count += 1;
    }
    Ok((of, count))
}

/// Largest eigenvalue of `D^-1 A`, from above for practical purposes: a
/// few power steps from a fixed vector, plus 10 percent, at most the
/// infinity norm.
fn spectral_radius(a: &Csr, diag: &[f64]) -> f64 {
    let norm = (0..a.n)
        .map(|r| {
            let row = a.indptr[r]..a.indptr[r + 1];
            row.map(|k| a.data[k].abs()).sum::<f64>() / diag[r].abs()
        })
        .fold(0.0, f64::max);
    let mut x: Vec<f64> = (0..a.n)
        .map(|i| 1.0 + ((i * 7919) % 101) as f64 / 101.0)
        .collect();
    let mut y = vec![0.0; a.n];
    let mut rho = 0.0;
    for _ in 0..15 {
        a.mul(&x, &mut y);
        for (y, d) in y.iter_mut().zip(diag) {
            *y /= d;
        }
        let len = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let ny = len(&y);
        if ny == 0.0 {
            break;
        }
        rho = ny / len(&x);
        for (x, y) in x.iter_mut().zip(&y) {
            *x = y / ny;
        }
    }
    (1.1 * rho).min(norm)
}

impl Amg {
    fn new(a: &Csr, mut near: Near, strength: f64, stop: Stop<'_>) -> Res<Amg> {
        let mut levels = Vec::new();
        let mut a = a.clone();
        let mut theta = strength;
        let n = a.n;
        while a.n > COARSEST && levels.len() + 1 < MAX_LEVELS {
            stop.check()?;
            let diag = diagonal(&a)?;
            if diag.iter().any(|d| *d <= 0.0) {
                return Err(fail(
                    codes::LINALG_BREAKDOWN,
                    "AMG needs a positive diagonal; use ilu0 or the direct solver",
                ));
            }
            let between = near.condense(&a, stop)?;
            let size = diagonal(&between)?;
            let (of, count) = aggregate(&between, &size, theta, stop)?;
            let (t, next) = near.tentative(&of, count);
            // Nothing left to coarsen: the smoother handles the rest.
            if t.cols == 0 || t.cols * 10 > a.n * 9 {
                break;
            }
            near = next;
            // One damped Jacobi step on it: P = (I - w D^-1 A) T.
            let w = 4.0 / (3.0 * spectral_radius(&a, &diag));
            let mut s = Rect::of(&a);
            for (r, d) in diag.iter().enumerate() {
                for k in s.indptr[r]..s.indptr[r + 1] {
                    s.data[k] *= -w / d;
                    if s.indices[k] == r {
                        s.data[k] += 1.0;
                    }
                }
            }
            let p = s.times(&t, stop)?;
            let r = p.transpose();
            let c = r.times(&Rect::of(&a), stop)?.times(&p, stop)?;
            let next = Csr {
                n: t.cols,
                indptr: c.indptr,
                indices: c.indices,
                data: c.data,
                symmetric: a.symmetric,
            };
            levels.push(Level { a, diag, p, r });
            a = next;
            theta *= 0.5;
        }
        let coarse = if a.n <= COARSEST {
            cholesky(&a)
        } else {
            vec![]
        };
        if coarse.is_empty() {
            // Not coarsened to the end, or only semidefinite there: smooth.
            let diag = diagonal(&a)?;
            let none = Rect {
                cols: 0,
                indptr: vec![0; a.n + 1],
                ..Rect::default()
            };
            let r = none.transpose();
            levels.push(Level {
                a,
                diag,
                p: none,
                r,
            });
        }
        Ok(Amg { levels, coarse, n })
    }

    fn cycle(&self, l: usize, b: &[f64], x: &mut [f64]) {
        let Some(v) = self.levels.get(l) else {
            return self.solve_coarse(b, x);
        };
        x.fill(0.0);
        sweep(&v.a, &v.diag, b, x, false);
        if v.p.cols > 0 {
            let mut r = vec![0.0; v.a.n];
            v.a.mul(x, &mut r);
            for (r, b) in r.iter_mut().zip(b) {
                *r = b - *r;
            }
            let mut rc = vec![0.0; v.p.cols];
            v.r.add_mul(&r, &mut rc);
            let mut e = vec![0.0; rc.len()];
            self.cycle(l + 1, &rc, &mut e);
            v.p.add_mul(&e, x);
        }
        sweep(&v.a, &v.diag, b, x, true);
        debug_assert!(l > 0 || x.len() == self.n);
    }

    fn solve_coarse(&self, b: &[f64], x: &mut [f64]) {
        let (n, l) = (b.len(), &self.coarse);
        for i in 0..n {
            let s: f64 = (0..i).map(|k| l[i * n + k] * x[k]).sum();
            x[i] = (b[i] - s) / l[i * n + i];
        }
        for i in (0..n).rev() {
            let s: f64 = (i + 1..n).map(|k| l[k * n + i] * x[k]).sum();
            x[i] = (x[i] - s) / l[i * n + i];
        }
    }
}

/// One Gauss-Seidel sweep, forwards or backwards.
fn sweep(a: &Csr, diag: &[f64], b: &[f64], x: &mut [f64], back: bool) {
    for i in 0..a.n {
        let r = if back { a.n - 1 - i } else { i };
        let row = a.indptr[r]..a.indptr[r + 1];
        let s: f64 = row.map(|k| a.data[k] * x[a.indices[k]]).sum();
        x[r] += (b[r] - s) / diag[r];
    }
}
