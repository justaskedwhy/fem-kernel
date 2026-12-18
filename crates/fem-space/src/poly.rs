//! Polynomial spaces on the reference cells and a small dense solver, for
//! the built-in Lagrange elements.
//!
//! Each space is spanned by products of Legendre polynomials in `2x - 1`
//! (better conditioned than plain monomials) over a downward-closed set of
//! exponents, so it is exactly P_k, Q_k or P_k x P_k.

/// Exponent sets of the polynomial space of a cell at order `k`.
pub(crate) fn exponents(cell: &str, k: usize) -> Option<Vec<[usize; 3]>> {
    let mut out = Vec::new();
    match cell {
        "point" => out.push([0, 0, 0]),
        "line" => (0..=k).for_each(|i| out.push([i, 0, 0])),
        "tri" => {
            for j in 0..=k {
                for i in 0..=k - j {
                    out.push([i, j, 0]);
                }
            }
        }
        "quad" => {
            for j in 0..=k {
                for i in 0..=k {
                    out.push([i, j, 0]);
                }
            }
        }
        "tet" => {
            for l in 0..=k {
                for j in 0..=k - l {
                    for i in 0..=k - l - j {
                        out.push([i, j, l]);
                    }
                }
            }
        }
        "hex" => {
            for l in 0..=k {
                for j in 0..=k {
                    for i in 0..=k {
                        out.push([i, j, l]);
                    }
                }
            }
        }
        "wedge" => {
            for l in 0..=k {
                for j in 0..=k {
                    for i in 0..=k - j {
                        out.push([i, j, l]);
                    }
                }
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Legendre polynomial P_n(2x - 1) and its first two x-derivatives, for
/// n = 0..=k.
pub(crate) fn legendre(k: usize, x: f64) -> Vec<[f64; 3]> {
    let t = 2.0 * x - 1.0;
    let mut p = vec![[0.0; 3]; k + 1];
    p[0] = [1.0, 0.0, 0.0];
    if k >= 1 {
        p[1] = [t, 2.0, 0.0];
    }
    for n in 1..k {
        let nf = n as f64;
        let a = (2.0 * nf + 1.0) / (nf + 1.0);
        let b = nf / (nf + 1.0);
        // d/dx t = 2.
        p[n + 1] = [
            a * t * p[n][0] - b * p[n - 1][0],
            a * (2.0 * p[n][0] + t * p[n][1]) - b * p[n - 1][1],
            a * (4.0 * p[n][1] + t * p[n][2]) - b * p[n - 1][2],
        ];
    }
    p
}

/// Values, gradients and Hessians (row-major 3x3) of every basis
/// polynomial of the space at one point.
pub(crate) struct PolyEval {
    pub(crate) v: Vec<f64>,
    pub(crate) d: Vec<[f64; 3]>,
    pub(crate) h: Vec<[f64; 9]>,
}

pub(crate) fn eval_space(exps: &[[usize; 3]], k: usize, x: &[f64; 3]) -> PolyEval {
    let l = [legendre(k, x[0]), legendre(k, x[1]), legendre(k, x[2])];
    let mut v = Vec::with_capacity(exps.len());
    let mut d = Vec::with_capacity(exps.len());
    let mut h = Vec::with_capacity(exps.len());
    for e in exps {
        let f = |dir: usize, order: usize| l[dir][e[dir]][order];
        v.push(f(0, 0) * f(1, 0) * f(2, 0));
        d.push([
            f(0, 1) * f(1, 0) * f(2, 0),
            f(0, 0) * f(1, 1) * f(2, 0),
            f(0, 0) * f(1, 0) * f(2, 1),
        ]);
        let mut hh = [0.0; 9];
        for a in 0..3 {
            for b in 0..3 {
                let mut prod = 1.0;
                for (dir, item) in l.iter().enumerate() {
                    let order = usize::from(dir == a) + usize::from(dir == b);
                    prod *= item[e[dir]][order];
                }
                hh[a * 3 + b] = prod;
            }
        }
        h.push(hh);
    }
    PolyEval { v, d, h }
}

/// Inverts a dense n x n matrix (row-major) by Gauss-Jordan elimination
/// with partial pivoting. `None` if it is singular.
pub(crate) fn invert(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut m = a.to_vec();
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    for col in 0..n {
        let piv = (col..n).max_by(|&x, &y| {
            m[x * n + col]
                .abs()
                .partial_cmp(&m[y * n + col].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if m[piv * n + col].abs() < 1e-14 {
            return None;
        }
        if piv != col {
            for j in 0..n {
                m.swap(piv * n + j, col * n + j);
                inv.swap(piv * n + j, col * n + j);
            }
        }
        let p = m[col * n + col];
        for j in 0..n {
            m[col * n + j] /= p;
            inv[col * n + j] /= p;
        }
        for r in 0..n {
            if r != col {
                let f = m[r * n + col];
                if f != 0.0 {
                    for j in 0..n {
                        m[r * n + j] -= f * m[col * n + j];
                        inv[r * n + j] -= f * inv[col * n + j];
                    }
                }
            }
        }
    }
    Some(inv)
}

/// The 1D Lagrange basis through `nodes`, evaluated at `t`.
pub(crate) fn lagrange_1d(nodes: &[f64], t: f64) -> Vec<f64> {
    (0..nodes.len())
        .map(|i| {
            let mut v = 1.0;
            for (j, &xj) in nodes.iter().enumerate() {
                if j != i {
                    v *= (t - xj) / (nodes[i] - xj);
                }
            }
            v
        })
        .collect()
}
