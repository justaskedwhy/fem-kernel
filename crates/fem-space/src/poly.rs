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
        // Rational pyramid space (Bergot, Cohen and Durufle 2010): see
        // `eval_pyramid`. Exponent [i, j, m] with m <= k - max(i, j).
        "pyramid" => {
            for j in 0..=k {
                for i in 0..=k {
                    for m in 0..=k - i.max(j) {
                        out.push([i, j, m]);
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

/// The rational pyramid space of order `k` on the pxf-1 pyramid (base
/// `[0, 1]^2` at `z = 0`, apex `(0, 0, 1)`), with `w = 1 - z`, `xi = x / w`,
/// `eta = y / w`:
///
/// `phi_ijm = L_i(xi) L_j(eta) w^max(i, j) L_m(z)`, `m <= k - max(i, j)`,
///
/// (Bergot, Cohen and Durufle, J. Sci. Comput. 42, 2010). It holds P_k,
/// its trace is Q_k on the base and P_k on the triangles, so it conforms
/// with hexahedra and tetrahedra of the same order, and it has
/// `(k+1)(k+2)(2k+3)/6` functions, one per pxf-1 node. For `k = 1` it is
/// the classic rational basis `{1, x, y, z, xy / (1 - z)}`.
///
/// At the apex the functions are continuous but their derivatives depend
/// on the direction: values and first derivatives take the limit along
/// the edge `x = y = 0`; second derivatives are unbounded there and come
/// out infinite.
pub(crate) fn eval_pyramid(exps: &[[usize; 3]], k: usize, x: &[f64; 3]) -> PolyEval {
    let w = 1.0 - x[2];
    let apex = w.abs() < 1e-14;
    let (xi, eta) = if apex {
        (0.0, 0.0)
    } else {
        (x[0] / w, x[1] / w)
    };
    let (lx, ly, lz) = (legendre(k, xi), legendre(k, eta), legendre(k, x[2]));
    // w^e for integer e that may be negative (infinite at the apex).
    let wp = |e: i32| -> f64 {
        if e >= 0 {
            w.powi(e)
        } else if apex {
            f64::INFINITY
        } else {
            w.powi(e)
        }
    };
    let mut v = Vec::with_capacity(exps.len());
    let mut d = Vec::with_capacity(exps.len());
    let mut h = Vec::with_capacity(exps.len());
    for e in exps {
        let n = e[0].max(e[1]) as i32;
        let (a, b, c) = (lx[e[0]], ly[e[1]], lz[e[2]]);
        // P(xi, eta) = A B and its derivatives.
        let p = a[0] * b[0];
        let (px, py) = (a[1] * b[0], a[0] * b[1]);
        let (pxx, pxy, pyy) = (a[2] * b[0], a[1] * b[1], a[0] * b[2]);
        // Q(z) = w^n C, and Q / w = w^(n-1) C, Q / w^2 = w^(n-2) C.
        let q = wp(n) * c[0];
        let q1 = if n >= 1 { wp(n - 1) * c[0] } else { 0.0 };
        let q2 = if n >= 1 { wp(n - 2) * c[0] } else { 0.0 };
        let dq = -f64::from(n) * if n >= 1 { wp(n - 1) } else { 0.0 } * c[0] + wp(n) * c[1];
        let ddq = f64::from(n * (n - 1)) * if n >= 2 { wp(n - 2) } else { 0.0 } * c[0]
            - 2.0 * f64::from(n) * if n >= 1 { wp(n - 1) } else { 0.0 } * c[1]
            + wp(n) * c[2];
        // d/dz (Q / w) = d/dz (w^(n-1) C).
        let r1 = if n >= 1 {
            -f64::from(n - 1) * if n >= 2 { wp(n - 2) } else { 0.0 } * c[0] + wp(n - 1) * c[1]
        } else {
            0.0
        };
        // Terms with a zero coefficient are skipped, so no 0 * inf.
        let mul = |coef: f64, f: f64| if coef == 0.0 { 0.0 } else { coef * f };
        let s = xi * px + eta * py;
        let sx = px + xi * pxx + eta * pxy;
        let sy = xi * pxy + py + eta * pyy;
        v.push(p * q);
        let fx = mul(px, q1);
        let fy = mul(py, q1);
        let fz = mul(s, q1) + p * dq;
        d.push([fx, fy, fz]);
        let fxx = mul(pxx, q2);
        let fxy = mul(pxy, q2);
        let fyy = mul(pyy, q2);
        let fxz = mul(xi * pxx + eta * pxy, q2) + mul(px, r1);
        let fyz = mul(xi * pxy + eta * pyy, q2) + mul(py, r1);
        let s_n = -f64::from(n) * if n >= 1 { wp(n - 2) } else { 0.0 } * c[0]
            + if n >= 1 { wp(n - 1) } else { 0.0 } * c[1];
        let fzz = mul(xi * sx + eta * sy, q2) + mul(s, r1) + mul(s, s_n) + p * ddq;
        h.push([fxx, fxy, fxz, fxy, fyy, fyz, fxz, fyz, fzz]);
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
