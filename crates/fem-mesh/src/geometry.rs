//! Corner Jacobians, to find inverted cells (D-077).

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
