//! `fem.ref.gauss`: Gauss-Legendre rules on lines, quads and hexes and
//! collapsed Gauss rules on the other cells. They are the kernel's own
//! default rules, behind the quadrature interface, so that a problem file
//! can name them and other quadrature modules have an example to follow.

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

use fem_module_rt::{Cx, Module, Out, Reply, Res, bad_param};
use serde_json::json;

/// The cells, with their dimension.
const CELLS: [(&str, usize); 7] = [
    ("line", 1),
    ("tri", 2),
    ("quad", 2),
    ("tet", 3),
    ("hex", 3),
    ("wedge", 3),
    ("pyramid", 3),
];
const MAX_DEGREE: u64 = 30;

/// The module.
#[derive(Debug, Default)]
pub struct Gauss;

impl Module for Gauss {
    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        if operation != "rule" {
            return Err(fem_module_rt::no_operation(operation));
        }
        // The largest rule takes milliseconds: one check is enough.
        cx.stop().check()?;
        let cell = cx.param("cell_type").as_str().unwrap_or_default();
        let dim = CELLS.iter().find(|c| c.0 == cell).map(|c| c.1);
        let dim = dim.or(cell.starts_with("polygon").then_some(2));
        let degree = cx
            .param("degree")
            .as_u64()
            .filter(|d| *d <= MAX_DEGREE)
            .ok_or_else(|| bad_param("degree", format!("0 to {MAX_DEGREE}")))?;
        let (dim, rule) = dim
            .zip(fem_quadrature::rule(cell, degree as u8))
            .ok_or_else(|| bad_param("cell_type", format!("no rule for {cell:?}")))?;
        let points = rule.points.iter().flat_map(|p| p[..dim].to_vec()).collect();
        let n = rule.len();
        let out = Out::new(
            "QuadratureRule",
            json!({"cell_type": cell, "degree": degree}),
        )
        .f64("points", &[n, dim], Some("1"), points)
        .f64("weights", &[n], Some("1"), rule.weights);
        Ok(Reply::new().output("rule", out))
    }
}

fem_module_rt::export_module!(Gauss);

#[cfg(test)]
mod tests {
    use super::*;
    use fem_module_rt::testing::Loaded;

    fn factorial(n: usize) -> f64 {
        (1..=n).map(|k| k as f64).product()
    }

    /// The integral of `x^a y^b z^c` over the reference cell.
    fn exact(cell: &str, e: [usize; 3]) -> f64 {
        let line = |k: usize| 1.0 / (k + 1) as f64;
        let tri = |a, b| factorial(a) * factorial(b) / factorial(a + b + 2);
        let [a, b, c] = e;
        match cell {
            "line" => line(a),
            "quad" => line(a) * line(b),
            "hex" => line(a) * line(b) * line(c),
            "tri" => tri(a, b),
            "tet" => factorial(a) * factorial(b) * factorial(c) / factorial(a + b + c + 3),
            "wedge" => tri(a, b) * line(c),
            // The section at height z is a square of side 1 - z.
            _ => {
                let k = a + b + 2;
                line(a) * line(b) * factorial(k) * factorial(c) / factorial(k + c + 1)
            }
        }
    }

    #[test]
    fn exact_on_monomials_up_to_the_degree() {
        let mut m = Loaded::<Gauss>::new(json!({})).unwrap();
        for (cell, dim) in CELLS {
            for degree in 0..=6usize {
                let r = m
                    .run("rule", json!({"cell_type": cell, "degree": degree}), vec![])
                    .unwrap();
                let r = r.output("rule");
                let (p, w) = (r.f64("points").unwrap(), r.f64("weights").unwrap());
                assert_eq!(p.len(), w.len() * dim);
                let limit = |d: usize| if d < dim { degree } else { 0 };
                for a in 0..=degree {
                    for b in 0..=limit(1) {
                        for c in 0..=limit(2) {
                            if a + b + c > degree {
                                continue;
                            }
                            let e = [a, b, c];
                            let q: f64 = p
                                .chunks(dim)
                                .zip(w)
                                .map(|(x, w)| {
                                    let v: f64 =
                                        x.iter().zip(e).map(|(x, e)| x.powi(e as i32)).product();
                                    w * v
                                })
                                .sum();
                            let want = exact(cell, e);
                            assert!(
                                (q - want).abs() < 1e-13,
                                "{cell} degree {degree} {e:?}: {q} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn polygons_have_rules_too() {
        let mut m = Loaded::<Gauss>::new(json!({})).unwrap();
        let p = json!({"cell_type": "polygon6", "degree": 2});
        let r = m.run("rule", p, vec![]).unwrap();
        let w: f64 = r.output("rule").f64("weights").unwrap().iter().sum();
        assert!((w - 1.5 * 3f64.sqrt()).abs() < 1e-13);
    }

    #[test]
    fn says_what_it_cannot_do() {
        let mut m = Loaded::<Gauss>::new(json!({})).unwrap();
        for p in [
            json!({"cell_type": "polygon", "degree": 2}),
            json!({"cell_type": "tri", "degree": 31}),
        ] {
            assert!(m.run("rule", p, vec![]).is_err());
        }
    }

    #[test]
    fn a_cancelled_call_ends() {
        let mut m = Loaded::<Gauss>::new(json!({})).unwrap();
        m.cancelled = true;
        let e = m.run("rule", json!({"cell_type": "hex", "degree": 2}), vec![]);
        assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
    }
}
