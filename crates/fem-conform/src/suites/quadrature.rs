//! `quadrature/1`: rules on the reference cells.

use std::sync::Arc;

use fem_host::CallSpec;
use fem_ids::codes;
use fem_mesh::{RefCell, RefCellRegistry};
use fem_pxf::PxfObject;
use fem_quadrature::Rule;
use serde_json::{Map, json};

use super::Suite;
use crate::ctx::{Ctx, R, Rig, ensure, fail, skip, within};
use crate::geo::outside;
use crate::{Level, Test, always};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.quadrature.001",
        purpose: "The weights of every rule sum to the measure of its reference cell",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Weights for another reference cell: lines, quads and hexes are [0, 1] here, not [-1, 1]; the reference triangle has area 1/2, and the vertices of a polygon are on the unit circle.",
        run: weights,
    },
    Test {
        id: "conform.quadrature.002",
        purpose: "All points lie inside the reference cell",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "Points for another reference cell, or barycentric coordinates with one column too many.",
        run: points,
    },
    Test {
        id: "conform.quadrature.003",
        purpose: "Every rule integrates all monomials up to its degree exactly, on quads and hexes with every exponent up to it",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The number of points is chosen for a lower degree, or for the total degree on a quad, a hex or along a wedge, where x^d y^d has to be exact too; or digits are missing in a table of weights.",
        run: exact,
    },
    super::perf("conform.quadrature.004"),
];

/// Rules asked for: every declared cell, degrees 1 to the highest, thinned
/// out above 8.
fn asked(cx: &Ctx) -> R<Vec<(Arc<RefCell>, u8)>> {
    let reg = RefCellRegistry::builtin();
    let most = cx.capability("max_degree").as_u64().unwrap_or(1).min(40) as u8;
    let mut v = Vec::new();
    let mut names = cx.list("cell_types");
    if cx.can("polytopes") {
        // The fewest sides, an odd number, and a cell of a hexagonal mesh.
        names.extend(["polygon3", "polygon5", "polygon6"].map(String::from));
    }
    for name in names {
        // A cell of a module's own: its degrees are tested by its name's
        // measure only when the kernel knows it.
        let Ok((id, _, _)) = reg.resolve(&name) else {
            continue;
        };
        let cell = reg.get(id).clone();
        for d in (1..=most).filter(|d| *d <= 8 || d % 5 == 0 || *d == most) {
            v.push((cell.clone(), d));
        }
    }
    match v.is_empty() {
        true => skip("no declared cell type is one the kernel knows"),
        false => Ok(v),
    }
}

fn ask(rig: &Rig, cell: &RefCell, degree: u8) -> R<Arc<PxfObject>> {
    let spec = CallSpec::run("rule")
        .param("cell_type", json!(cell.name))
        .param("degree", json!(degree));
    rig.output(spec, "rule")
}

fn read(o: &PxfObject, cell: &RefCell) -> R<Rule> {
    let (p, w) = (o.array("points")?, o.array("weights")?);
    let d = cell.dim as usize;
    ensure(p.shape() == [w.len(), d], || {
        format!(
            "{}: points {:?} for {} weights",
            cell.name,
            p.shape(),
            w.len()
        )
    })?;
    let p = p.to_vec::<f64>()?;
    let point = |c: &[f64]| {
        let mut x = [0.0; 3];
        x[..d].copy_from_slice(c);
        x
    };
    Ok(Rule {
        points: p.chunks_exact(d).map(point).collect(),
        weights: w.to_vec::<f64>()?,
    })
}

fn sample(cx: &mut Ctx) -> R {
    let rig = cx.rig(&Map::new())?;
    for (cell, degree) in asked(cx)?.into_iter().filter(|(_, d)| *d <= 4) {
        ask(&rig, &cell, degree)?;
    }
    cx.done(rig);
    Ok(())
}

fn each(cx: &mut Ctx, f: &mut dyn FnMut(&mut Ctx, &RefCell, u8, &Rule) -> R) -> R {
    let rig = cx.rig(&Map::new())?;
    for (cell, degree) in asked(cx)? {
        let o = ask(&rig, &cell, degree)?;
        if o.meta()["degree"].as_u64().unwrap_or(0) < u64::from(degree) {
            let m = format!(
                "a rule of degree {} for {} was asked for with degree {degree}",
                o.meta()["degree"],
                cell.name
            );
            return fail(codes::CONFORMANCE_CONTRACT, m);
        }
        f(cx, &cell, degree, &read(&o, &cell)?)?;
    }
    cx.done(rig);
    Ok(())
}

/// The integral of `x^i y^j` over the regular polygon with `n` sides: on the
/// triangle between the centre and a side, with corners a and b, `x` is
/// `s a + t b`, and the integral of `s^p t^q` is `p! q! / (p + q + 2)!`.
fn on_polygon(n: usize, i: i32, j: i32) -> f64 {
    let f = |n: i32| (1..=n).map(f64::from).product::<f64>();
    let choose = |n: i32, k: i32| f(n) / (f(k) * f(n - k));
    let v = fem_mesh::polygon::vertices(n);
    let mut sum = 0.0;
    for k in 0..n {
        let (a, b) = (v[k], v[(k + 1) % n]);
        let twice = a[0] * b[1] - a[1] * b[0];
        for p in 0..=i {
            for q in 0..=j {
                let of = |k: usize, n: i32, p: i32| choose(n, p) * a[k].powi(p) * b[k].powi(n - p);
                let s = p + q;
                sum += twice * of(0, i, p) * of(1, j, q) * f(s) * f(i + j - s) / f(i + j + 2);
            }
        }
    }
    sum
}

/// The integral of a monomial over a reference cell.
fn integral(cell: &RefCell, e: [i32; 3]) -> f64 {
    if let Some(n) = fem_mesh::polygon::sides(&cell.name) {
        return on_polygon(n, e[0], e[1]);
    }
    let f = |n: i32| (1..=n).map(f64::from).product::<f64>();
    let one = |n: i32| 1.0 / f64::from(n + 1);
    let [i, j, k] = e;
    match cell.shape() {
        "line" => one(i),
        "quad" => one(i) * one(j),
        "hex" => one(i) * one(j) * one(k),
        "tri" => f(i) * f(j) / f(i + j + 2),
        "tet" => f(i) * f(j) * f(k) / f(i + j + k + 3),
        "wedge" => f(i) * f(j) / f(i + j + 2) * one(k),
        // The square at height z has sides 1 - z.
        "pyramid" => one(i) * one(j) * f(k) * f(i + j + 2) / f(i + j + k + 3),
        _ => f64::NAN,
    }
}

fn sum(r: &Rule, e: [i32; 3]) -> f64 {
    let at = |p: &[f64; 3]| (0..3).map(|i| p[i].powi(e[i])).product::<f64>();
    r.points
        .iter()
        .zip(&r.weights)
        .map(|(p, w)| w * at(p))
        .sum()
}

fn weights(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-12, 1e-10);
    each(cx, &mut |_, cell, d, r| {
        let want = integral(cell, [0; 3]);
        let s: f64 = r.weights.iter().sum();
        within((s - want).abs() / want, tol, || {
            format!(
                "the weights on {} for degree {d} sum to {s}, not {want}",
                cell.name
            )
        })
    })
}

fn points(cx: &mut Ctx) -> R {
    each(cx, &mut |_, cell, d, r| {
        for p in &r.points {
            let off = match fem_mesh::polygon::sides(&cell.name) {
                Some(n) => fem_mesh::polygon::outside(n, p),
                None => outside(cell.shape(), p),
            };
            ensure(off <= 1e-14, || {
                format!(
                    "the rule on {} for degree {d} has the point {p:?} outside the cell",
                    cell.name
                )
            })?;
        }
        Ok(())
    })
}

/// The monomials that a rule for `degree` has to integrate. The basis of a
/// quad has x^d y^d, so there every exponent goes up to the degree by itself,
/// as along the axis of a wedge; on the others their sum does. Above 8 only
/// the two highest of those exponents are taken: the lower ones follow.
fn monomials(cell: &RefCell, degree: u8) -> Vec<[i32; 3]> {
    let n = i32::from(degree);
    let own = |axis: usize| match cell.shape() {
        "quad" | "hex" => true,
        "wedge" => axis == 2,
        _ => false,
    };
    let exponents = |axis: usize| -> Vec<i32> {
        match (axis < cell.dim as usize, own(axis)) {
            (false, _) => vec![0],
            (true, true) => (0..=n).filter(|e| *e <= 8 || *e + 1 >= n).collect(),
            (true, false) => (0..=n).collect(),
        }
    };
    let mut all = Vec::new();
    for i in exponents(0) {
        for j in exponents(1) {
            for k in exponents(2) {
                let e = [i, j, k];
                let sum: i32 = (0..3).filter(|a| !own(*a)).map(|a| e[a]).sum();
                if sum <= n {
                    all.push(e);
                }
            }
        }
    }
    all
}

fn exact(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-12, 1e-10);
    each(cx, &mut |cx, cell, d, r| {
        for e in monomials(cell, d) {
            let off = (sum(r, e) - integral(cell, e)).abs() / integral(cell, [0; 3]);
            within(off, tol, || {
                let [i, j, k] = e;
                format!(
                    "x^{i} y^{j} z^{k} on {} with the rule for degree {d}",
                    cell.name
                )
            })?;
        }
        if r.weights.iter().any(|w| *w < 0.0) {
            let w = format!(
                "the rule on {} for degree {d} has negative weights",
                cell.name
            );
            cx.warnings.push(w);
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three points on the square that are exact for x^i y^j with i + j <= 2
    /// but not for x^2 y^2 passed (review 07, item 5).
    #[test]
    fn a_quad_rule_is_asked_for_each_direction() {
        let reg = RefCellRegistry::builtin();
        let of = |name: &str, d: u8| {
            let (id, _, _) = reg.resolve(name).unwrap();
            monomials(reg.get(id), d)
        };
        assert!(of("quad", 2).contains(&[2, 2, 0]));
        assert!(of("hex", 12).contains(&[12, 12, 12]));
        assert!(of("wedge", 2).contains(&[1, 1, 2]));
        assert!(!of("wedge", 2).contains(&[2, 1, 0]));
        assert!(!of("tri", 2).contains(&[2, 1, 0]));
        let a = (2.0f64 / 3.0).sqrt() / 2.0;
        let points = (0..3).map(|k| {
            let w = std::f64::consts::TAU * f64::from(k) / 3.0;
            [0.5 + a * w.cos(), 0.5 + a * w.sin(), 0.0]
        });
        let r = Rule {
            points: points.collect(),
            weights: vec![1.0 / 3.0; 3],
        };
        let (id, _, _) = reg.resolve("quad").unwrap();
        let off = |e| (sum(&r, e) - integral(reg.get(id), e)).abs();
        assert!(
            [[1, 0, 0], [2, 0, 0], [1, 1, 0], [0, 2, 0]]
                .iter()
                .all(|e| off(*e) < 1e-14)
        );
        assert!(off([2, 2, 0]) > 1e-3);
    }
}
