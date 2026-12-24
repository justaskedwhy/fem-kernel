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
        causes: "Weights for another reference cell: lines, quads and hexes are [0, 1] here, not [-1, 1]; the reference triangle has area 1/2.",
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
        purpose: "Every rule integrates all monomials up to its degree exactly",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The number of points is chosen for a lower degree, or digits are missing in a table of weights.",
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
    for name in cx.list("cell_types") {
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

/// The integral of a monomial over a reference cell.
fn integral(cell: &RefCell, e: [i32; 3]) -> f64 {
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
    let tol = cx.tol(1e-12);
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
            ensure(outside(cell.shape(), p) <= 1e-14, || {
                format!(
                    "the rule on {} for degree {d} has the point {p:?} outside the cell",
                    cell.name
                )
            })?;
        }
        Ok(())
    })
}

fn exact(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-12);
    each(cx, &mut |cx, cell, d, r| {
        let n = i32::from(d);
        let on = |axis: u8| if cell.dim > axis { n } else { 0 };
        for i in 0..=n {
            for j in 0..=on(1).min(n - i) {
                for k in 0..=on(2).min(n - i - j) {
                    let e = [i, j, k];
                    let want = integral(cell, e);
                    within(
                        (sum(r, e) - want).abs() / integral(cell, [0; 3]),
                        tol,
                        || {
                            format!(
                                "x^{i} y^{j} z^{k} on {} with the rule for degree {d}",
                                cell.name
                            )
                        },
                    )?;
                }
            }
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
