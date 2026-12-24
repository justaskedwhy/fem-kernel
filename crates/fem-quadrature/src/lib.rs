//! The kernel's default quadrature rules: Gauss-Legendre on lines, quads
//! and hexes, collapsed (Duffy) Gauss rules on triangles, tetrahedra,
//! wedges and pyramids. A quadrature/1 module replaces them per problem;
//! these exist so every built-in cell can be integrated without one.
//!
//! A crate of its own at the bottom of the layers, used by fem-assembly and
//! by the reference module `fem.ref.gauss`.

#![forbid(unsafe_code)]

/// Points (reference coordinates, padded to 3) and weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    /// Points.
    pub points: Vec<[f64; 3]>,
    /// Weights; they sum to the reference cell's measure.
    pub weights: Vec<f64>,
}

impl Rule {
    /// Number of points.
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// True without points.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }
}

/// `n` Gauss-Legendre points and weights on [0, 1].
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let n = n.max(1);
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n.div_ceil(2) {
        // Newton on P_n from the Chebyshev guess.
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, z);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let pn = if n == 1 { z } else { p1 };
            let pm = if n == 1 { 1.0 } else { p0 };
            dp = n as f64 * (z * pn - pm) / (z * z - 1.0);
            if n == 1 {
                dp = 1.0;
            }
            let dz = pn / dp;
            z -= dz;
            if dz.abs() < 1e-16 {
                break;
            }
        }
        let wi = 2.0 / ((1.0 - z * z) * dp * dp);
        // Map [-1, 1] -> [0, 1], ascending.
        x[i] = (1.0 - z) / 2.0;
        x[n - 1 - i] = (1.0 + z) / 2.0;
        w[i] = wi / 2.0;
        w[n - 1 - i] = wi / 2.0;
    }
    if n == 1 {
        x[0] = 0.5;
        w[0] = 1.0;
    }
    (x, w)
}

fn points_for(degree: u8) -> usize {
    (degree as usize + 2).div_ceil(2)
}

/// A rule exact for polynomials of `degree` on the named built-in cell
/// (`point`, `line`, `quad`, `hex`, `tri`, `tet`, `wedge`, `pyramid`, and
/// the regular polygons `polygon3` to `polygon32`).
pub fn rule(cell: &str, degree: u8) -> Option<Rule> {
    let n = points_for(degree);
    let (x, w) = gauss_legendre(n);
    // Collapsed directions carry one or two extra powers of (1 - t).
    let (xc, wc) = gauss_legendre(n + 1);
    let (xc2, wc2) = gauss_legendre(n + 2);
    let mut r = Rule {
        points: vec![],
        weights: vec![],
    };
    match cell {
        "point" | "vertex" => {
            r.points.push([0.0; 3]);
            r.weights.push(1.0);
        }
        "line" => {
            for (a, wa) in x.iter().zip(&w) {
                r.points.push([*a, 0.0, 0.0]);
                r.weights.push(*wa);
            }
        }
        "quad" => {
            for (b, wb) in x.iter().zip(&w) {
                for (a, wa) in x.iter().zip(&w) {
                    r.points.push([*a, *b, 0.0]);
                    r.weights.push(wa * wb);
                }
            }
        }
        "hex" => {
            for (c, wc) in x.iter().zip(&w) {
                for (b, wb) in x.iter().zip(&w) {
                    for (a, wa) in x.iter().zip(&w) {
                        r.points.push([*a, *b, *c]);
                        r.weights.push(wa * wb * wc);
                    }
                }
            }
        }
        "tri" => {
            // (u, t) in [0,1]^2 -> (u (1 - t), t), Jacobian (1 - t).
            for (t, wt) in xc.iter().zip(&wc) {
                for (u, wu) in x.iter().zip(&w) {
                    r.points.push([u * (1.0 - t), *t, 0.0]);
                    r.weights.push(wu * wt * (1.0 - t));
                }
            }
        }
        "tet" => {
            for (s, ws) in xc2.iter().zip(&wc2) {
                for (t, wt) in xc.iter().zip(&wc) {
                    for (u, wu) in x.iter().zip(&w) {
                        let z = *s;
                        let y = t * (1.0 - s);
                        let xx = u * (1.0 - t) * (1.0 - s);
                        r.points.push([xx, y, z]);
                        r.weights
                            .push(wu * wt * ws * (1.0 - t) * (1.0 - s) * (1.0 - s));
                    }
                }
            }
        }
        "wedge" => {
            for (c, wz) in x.iter().zip(&w) {
                for (t, wt) in xc.iter().zip(&wc) {
                    for (u, wu) in x.iter().zip(&w) {
                        r.points.push([u * (1.0 - t), *t, *c]);
                        r.weights.push(wu * wt * (1.0 - t) * wz);
                    }
                }
            }
        }
        "pyramid" => {
            // (a, b, s) -> (a (1 - s), b (1 - s), s), Jacobian (1 - s)^2.
            for (s, ws) in xc2.iter().zip(&wc2) {
                for (b, wb) in x.iter().zip(&w) {
                    for (a, wa) in x.iter().zip(&w) {
                        r.points.push([a * (1.0 - s), b * (1.0 - s), *s]);
                        r.weights.push(wa * wb * ws * (1.0 - s) * (1.0 - s));
                    }
                }
            }
        }
        _ => return polygon(cell.strip_prefix("polygon")?.parse().ok()?, degree),
    }
    Some(r)
}

/// How much higher the degree on a polygon is than asked for: the basis is
/// rational there, and its integrals must be good enough for constant
/// gradients to come out right.
const RATIONAL: u8 = 8;

/// A rule on the regular polygon with `n` sides and its vertices on the
/// unit circle: that of the triangle on each of the triangles between a
/// side and the centre.
fn polygon(n: usize, degree: u8) -> Option<Rule> {
    if !(3..=32).contains(&n) {
        return None;
    }
    let tri = rule("tri", degree.saturating_add(RATIONAL))?;
    let at = |i: usize| (2.0 * std::f64::consts::PI * i as f64 / n as f64).sin_cos();
    // Twice the area of every triangle.
    let size = at(1).0;
    let mut r = Rule {
        points: Vec::with_capacity(n * tri.len()),
        weights: Vec::with_capacity(n * tri.len()),
    };
    for i in 0..n {
        let ((sa, ca), (sb, cb)) = (at(i), at(i + 1));
        for (p, w) in tri.points.iter().zip(&tri.weights) {
            let x = [p[0] * ca + p[1] * cb, p[0] * sa + p[1] * sb, 0.0];
            r.points.push(x);
            r.weights.push(w * size);
        }
    }
    Some(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn integrate(r: &Rule, f: impl Fn(&[f64; 3]) -> f64) -> f64 {
        r.points.iter().zip(&r.weights).map(|(p, w)| w * f(p)).sum()
    }

    #[test]
    fn gauss_legendre_integrates_up_to_degree_2n_minus_1() {
        for n in 1..8 {
            let (x, w) = gauss_legendre(n);
            for k in 0..2 * n {
                let s: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(k as i32)).sum();
                assert!((s - 1.0 / (k as f64 + 1.0)).abs() < 1e-14, "n {n} k {k}");
            }
        }
    }

    #[test]
    fn polygons_are_integrated_over_all_of_them() {
        for n in [3, 4, 5, 6, 32] {
            let r = rule(&format!("polygon{n}"), 2).unwrap();
            let turn = 2.0 * std::f64::consts::PI / n as f64;
            let area = n as f64 / 2.0 * turn.sin();
            assert!((integrate(&r, |_| 1.0) - area).abs() < 1e-13, "{n}");
            assert!(integrate(&r, |x| x[0] + x[1]).abs() < 1e-13);
            // The second moment of a regular polygon.
            let want = area / 12.0 * (2.0 + turn.cos());
            assert!((integrate(&r, |x| x[0] * x[0]) - want).abs() < 1e-13);
        }
        for name in ["polygon", "polygon2", "polygon33", "polygonal"] {
            assert!(rule(name, 1).is_none(), "{name}");
        }
    }

    #[test]
    fn rules_are_exact_for_their_degree() {
        // Monomial integrals over the reference cells.
        let fact = |n: u32| (1..=n).map(f64::from).product::<f64>();
        for deg in 0..6u8 {
            let tri = rule("tri", deg).unwrap();
            let tet = rule("tet", deg).unwrap();
            for a in 0..=deg as u32 {
                for b in 0..=(deg as u32 - a) {
                    let want = fact(a) * fact(b) / fact(a + b + 2);
                    let got = integrate(&tri, |p| p[0].powi(a as i32) * p[1].powi(b as i32));
                    assert!((got - want).abs() < 1e-14, "tri {a} {b}");
                    let c = deg as u32 - a - b;
                    let want = fact(a) * fact(b) * fact(c) / fact(a + b + c + 3);
                    let got = integrate(&tet, |p| {
                        p[0].powi(a as i32) * p[1].powi(b as i32) * p[2].powi(c as i32)
                    });
                    assert!((got - want).abs() < 1e-14, "tet {a} {b} {c}");
                }
            }
        }
    }

    /// The other cells: every monomial up to the degree in each direction,
    /// and for the cells with a triangle or an apex up to it in total.
    #[test]
    fn products_and_the_pyramid_are_exact_for_their_degree() {
        let fact = |n: u32| (1..=n).map(f64::from).product::<f64>();
        // Of x^k over [0, 1].
        let line = |k: u32| 1.0 / f64::from(k + 1);
        for deg in 0..8u8 {
            let n = u32::from(deg);
            let all =
                (0..=n).flat_map(|a| (0..=n).flat_map(move |b| (0..=n).map(move |c| [a, b, c])));
            for e in all {
                let [a, b, c] = e;
                let want = |cell: &str| match cell {
                    "line" => (b + c == 0).then(|| line(a)),
                    "quad" => (c == 0).then(|| line(a) * line(b)),
                    "hex" => Some(line(a) * line(b) * line(c)),
                    "wedge" => (a + b <= n).then(|| fact(a) * fact(b) / fact(a + b + 2) * line(c)),
                    // The cross-section at height z has the side 1 - z.
                    _ => (a + b + c <= n).then(|| {
                        let m = a + b + 2;
                        line(a) * line(b) * fact(c) * fact(m) / fact(c + m + 1)
                    }),
                };
                for cell in ["line", "quad", "hex", "wedge", "pyramid"] {
                    let Some(want) = want(cell) else { continue };
                    let r = rule(cell, deg).unwrap();
                    let got = integrate(&r, |p| {
                        p.iter().zip(e).map(|(x, k)| x.powi(k as i32)).product()
                    });
                    assert!(
                        (got - want).abs() < 1e-14,
                        "{cell} degree {deg}: {e:?} {got} {want}"
                    );
                }
            }
        }
    }
}
