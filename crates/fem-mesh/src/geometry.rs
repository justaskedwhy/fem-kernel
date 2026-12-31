//! Corner Jacobians, to find inverted cells (D-077).

use crate::RefCell;
use crate::poly::ring;

/// The smallest corner Jacobian determinant of a cell, and the local vertex
/// where it occurs. Exact for affine simplices and for the multilinear
/// quad, hex, wedge and pyramid at their corners. `None` for cells this
/// check does not know (module-registered ones).
pub(crate) fn worst_corner(cell: &str, p: &[[f64; 3]]) -> Option<(usize, f64)> {
    let s = |a: usize, b: usize| -> [f64; 3] {
        [p[b][0] - p[a][0], p[b][1] - p[a][1], p[b][2] - p[a][2]]
    };
    let det2 = |u: [f64; 3], v: [f64; 3]| u[0] * v[1] - u[1] * v[0];
    let det3 = |u: [f64; 3], v: [f64; 3], w: [f64; 3]| {
        u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0])
    };
    // Straight corners are fine, reentrant ones are not: the map from the
    // regular polygon would fold there.
    if crate::polygon::sides(cell).is_some() {
        let n = p.len();
        let area: f64 = (0..n).map(|i| det2(p[i], p[(i + 1) % n])).sum();
        let turn = |i: usize| det2(s((i + n - 1) % n, i), s(i, (i + 1) % n));
        let worst = (0..n).map(|i| (i, turn(i)));
        let worst = worst.min_by(|a, b| a.1.total_cmp(&b.1));
        return worst.map(|(i, t)| match area > 0.0 && t >= -1e-12 * area {
            true => (i, area),
            false => (i, t.min(area)),
        });
    }
    let dets: Vec<f64> = match cell {
        "tri" => vec![det2(s(0, 1), s(0, 2))],
        "quad" => (0..4)
            .map(|v| {
                let (i, j) = (v & 1, v >> 1);
                det2(s(2 * j, 2 * j + 1), s(i, i + 2))
            })
            .collect(),
        "polygon" => {
            // Twice the signed area must be positive (counter-clockwise).
            let n = p.len();
            let a: f64 = (0..n).map(|i| det2(p[i], p[(i + 1) % n])).sum();
            vec![a]
        }
        "tet" => vec![det3(s(0, 1), s(0, 2), s(0, 3))],
        "hex" => (0..8)
            .map(|v| {
                let (i, j, k) = (v & 1, (v >> 1) & 1, v >> 2);
                let at = |i: usize, j: usize, k: usize| i + 2 * j + 4 * k;
                det3(
                    s(at(0, j, k), at(1, j, k)),
                    s(at(i, 0, k), at(i, 1, k)),
                    s(at(i, j, 0), at(i, j, 1)),
                )
            })
            .collect(),
        "wedge" => (0..6)
            .map(|v| {
                let (t, k) = (v % 3, v / 3);
                let o = 3 * k;
                det3(s(o, o + 1), s(o, o + 2), s(t, t + 3))
            })
            .collect(),
        "pyramid" => (0..4)
            .map(|v| {
                let (i, j) = (v & 1, v >> 1);
                det3(s(2 * j, 2 * j + 1), s(i, i + 2), s(v, 4))
            })
            .collect(),
        _ => return None,
    };
    dets.iter()
        .copied()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// The signed length, area or volume of a cell with straight sides through
/// its vertices `p`, positive when they are ordered as in the reference
/// cell.
pub(crate) fn signed_volume(rc: &RefCell, p: &[[f64; 3]]) -> f64 {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let mean =
        |l: &[[f64; 3]]| [0, 1, 2].map(|k| l.iter().map(|q| q[k]).sum::<f64>() / l.len() as f64);
    // Of a face, twice its area times its normal; it points up in 2D.
    let normal = |l: &[[f64; 3]]| {
        let mut n = [0.0; 3];
        for (i, a) in l.iter().enumerate() {
            let b = &l[(i + 1) % l.len()];
            n[0] += a[1] * b[2] - a[2] * b[1];
            n[1] += a[2] * b[0] - a[0] * b[2];
            n[2] += a[0] * b[1] - a[1] * b[0];
        }
        n
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let at = |f: &[u8], x: &[[f64; 3]]| -> Vec<[f64; 3]> {
        ring(f).iter().map(|&v| x[v as usize]).collect()
    };
    match rc.dim {
        2 => {
            let up = |x| normal(&at(&rc.sub_entities(2)[0], x))[2] / 2.0;
            up(p) * up(&rc.vertices).signum()
        }
        3 => {
            let (c, c_ref) = (mean(p), mean(&rc.vertices));
            let mut vol = 0.0;
            for f in rc.sub_entities(2) {
                let r = at(f, &rc.vertices);
                let out = dot(normal(&r), sub(mean(&r), c_ref)).signum();
                let q = at(f, p);
                let m = mean(&q);
                for (i, a) in q.iter().enumerate() {
                    let b = q[(i + 1) % q.len()];
                    vol += out * dot(normal(&[m, *a, b]), sub(m, c)) / 6.0;
                }
            }
            vol
        }
        _ => p[1][0] - p[0][0],
    }
}

/// The length or the area between the vertices of a point (0), a line or a
/// polygon, wherever it lies; those of a quad in tensor order when `tensor`.
pub fn flat_size(p: &[[f64; 3]], tensor: bool) -> f64 {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let len = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    match p {
        [] | [_] => 0.0,
        [a, b] => len(sub(*b, *a)),
        _ => {
            let mut p = p.to_vec();
            if tensor && p.len() == 4 {
                p.swap(2, 3);
            }
            let mut n = [0.0; 3];
            for w in p[1..].windows(2) {
                let (u, v) = (sub(w[0], p[0]), sub(w[1], p[0]));
                n[0] += u[1] * v[2] - u[2] * v[1];
                n[1] += u[2] * v[0] - u[0] * v[2];
                n[2] += u[0] * v[1] - u[1] * v[0];
            }
            len(n) / 2.0
        }
    }
}
