//! `linalg/1`: linear solves and eigenproblems with known answers.

use std::collections::BTreeSet;
use std::sync::Arc;

use fem_fixtures::systems::{self, Dense, Eigen, Linear};
use fem_host::CallSpec;
use fem_host::plugs::vector;
use fem_ids::{Category, codes};
use fem_pxf::PxfObject;
use fem_schema::ErrorObject;
use fem_units::Unit;
use serde_json::json;

use super::Suite;
use crate::ctx::{
    Ctx, R, Rig, Stop, contract, csr, difference, ensure, fail, innermost, largest, skip, within,
};
use crate::{Level, Test};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.linalg.001",
        purpose: "converged = true means that the residual is small",
        level: Level::Basic,
        needs: solves,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The report says converged when the iteration limit was reached, or the residual of the preconditioned system is tested and not the true one.",
        run: honest,
    },
    Test {
        id: "conform.linalg.002",
        purpose: "Several solves after one setup are all right",
        level: Level::Basic,
        needs: reuses,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The first solve overwrites the factors or the matrix kept from setup.",
        run: reuse,
    },
    Test {
        id: "conform.linalg.003",
        purpose: "eigen gives the pairs asked for, or says how many converged, with small residuals",
        level: Level::Basic,
        needs: eigens,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Pairs that have not converged are returned as if they had, or vectors are stored by rows: the shape is (dofs, pairs).",
        run: pairs,
    },
    Test {
        id: "conform.linalg.004",
        purpose: "Eigenvectors have length one: in the norm of B, or the 2-norm without B",
        level: Level::Basic,
        needs: eigens,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Vectors scaled to a largest entry of one, or normalised before they are transformed back from the standard problem.",
        run: normalised,
    },
    Test {
        id: "conform.linalg.005",
        purpose: "The solutions of the test systems are found",
        level: Level::Strict,
        needs: solves,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "A method for symmetric positive definite matrices is used on others, or no pivoting in a factorization.",
        run: solutions,
    },
    Test {
        id: "conform.linalg.006",
        purpose: "A right-hand side of zero gives zero",
        level: Level::Strict,
        needs: solves,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "A relative tolerance times a norm of zero: the iteration divides by it or never ends.",
        run: zero,
    },
    Test {
        id: "conform.linalg.007",
        purpose: "A system without a solution is an error, never a wrong answer",
        level: Level::Strict,
        needs: solves,
        expects: codes::LINALG_NOT_CONVERGED,
        causes: "A pivot of about zero is divided by. The answer must be an error such as linalg.singular or linalg.not_converged, or converged = false.",
        run: unsolvable,
    },
    Test {
        id: "conform.linalg.008",
        purpose: "Solves work with an operator in place of a matrix",
        level: Level::Strict,
        needs: matrix_free,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The module reads the arrays of a CsrMatrix that an Operator does not have.",
        run: solutions,
    },
    Test {
        id: "conform.linalg.009",
        purpose: "The eigenvalues of the test problems are found",
        level: Level::Strict,
        needs: eigens,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "A Krylov space that misses copies of a repeated eigenvalue, or a tolerance on the residual that is too loose for the value.",
        run: spectra,
    },
    Test {
        id: "conform.linalg.010",
        purpose: "Vectors of symmetric problems are orthogonal, also those of a repeated eigenvalue",
        level: Level::Strict,
        needs: eigens,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "No orthogonalisation inside a cluster of eigenvalues, or in the 2-norm where the problem has a mass matrix.",
        run: orthogonal,
    },
    Test {
        id: "conform.linalg.011",
        purpose: "Problems without symmetry give their complex pairs",
        level: Level::Strict,
        needs: general_eigens,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Imaginary parts dropped, or only one value of a conjugate pair returned.",
        run: complex,
    },
    Test {
        id: "conform.linalg.012",
        purpose: "The eigenvalues closest to a target are found, also when a factorization is used again",
        level: Level::Strict,
        needs: targets,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The shift is not added back to the values, the largest ones of the shifted inverse are sorted by sign, or factors are kept for another shift or in the place of those of setup.",
        run: target,
    },
    super::perf("conform.linalg.013"),
];

fn op(cx: &Ctx, op: &str) -> Result<(), String> {
    match cx.has("ops", op) {
        true => Ok(()),
        false => Err(format!("ops does not have {op}")),
    }
}

fn solves(cx: &Ctx) -> Result<(), String> {
    op(cx, "solve")
}

fn eigens(cx: &Ctx) -> Result<(), String> {
    op(cx, "eigen")
}

fn reuses(cx: &Ctx) -> Result<(), String> {
    solves(cx)?;
    let ok = cx.can("reuses_setup");
    ok.then_some(()).ok_or("reuses_setup is false".into())
}

fn matrix_free(cx: &Ctx) -> Result<(), String> {
    solves(cx)?;
    match cx.can("accepts_operator") {
        true => Err(ErrorObject::new(
            codes::PLAN_NOT_SUPPORTED,
            "matrix-free solves are not supported yet: the kernel always sends the matrix",
        )
        .message),
        false => Err("accepts_operator is false".into()),
    }
}

fn general_eigens(cx: &Ctx) -> Result<(), String> {
    eigens(cx)?;
    let ok = cx.has("matrix_kinds", "general");
    ok.then_some(()).ok_or("matrix_kinds has no general".into())
}

fn targets(cx: &Ctx) -> Result<(), String> {
    eigens(cx)?;
    let ok = cx.has("eigen_which", "target");
    ok.then_some(()).ok_or("eigen_which has no target".into())
}

fn fits(cx: &Ctx, symmetric: bool, spd: bool) -> bool {
    let has = |k| cx.has("matrix_kinds", k);
    has("general") || (symmetric && has("symmetric")) || (spd && has("spd"))
}

fn linear(cx: &Ctx) -> impl Iterator<Item = &'static Linear> {
    let all = systems::all().linear.iter();
    all.filter(|s| fits(cx, s.symmetric, s.positive_definite))
}

fn matrix(rig: &Rig, a: &Dense, spd: bool) -> R<Arc<PxfObject>> {
    let o = csr(a).to_pxf(rig.alloc(), Unit::ONE)?;
    let mut h = o.header().clone();
    h.meta["spd_hint"] = json!(spd);
    Ok(Arc::new(PxfObject::assemble(h, o.arrays().clone())?))
}

fn setup(rig: &Rig, s: &Linear) -> R {
    let a = matrix(rig, &s.matrix, s.positive_definite)?;
    rig.call(CallSpec::run("setup").input("matrix", a))?;
    Ok(())
}

/// The systems the module must solve, set up one after the other. It may
/// refuse an indefinite one, with an error of its own that says so.
fn each_solvable(cx: &mut Ctx, f: &mut dyn FnMut(&Rig, &Linear) -> R) -> R {
    let rig = rig(cx)?;
    let all: Vec<&Linear> = linear(cx).filter(|s| s.solution.is_some()).collect();
    for s in all {
        match setup(&rig, s).and_then(|()| f(&rig, s)) {
            Ok(()) => {}
            Err(Stop::Fail(e))
                if s.symmetric
                    && !s.positive_definite
                    && innermost(&e).category() == Category::Numerical =>
            {
                let m = &innermost(&e).message;
                cx.warnings.push(format!("{} is refused: {m}", s.name));
            }
            Err(e) => return Err(e),
        }
    }
    cx.done(rig);
    Ok(())
}

/// The solution and what the report says about it.
fn solve(rig: &Rig, b: &[f64]) -> R<(Vec<f64>, bool)> {
    let spec = CallSpec::run("solve").input("rhs", Arc::new(vector(rig.alloc(), b)?));
    let out = rig.call(spec)?;
    let (Some(x), Some(report)) = (out.output("solution"), out.output("report")) else {
        return fail(
            codes::HOST_PORT_TYPE,
            "solve must return solution and report",
        );
    };
    let x: Vec<f64> = x.array("values")?.to_vec()?;
    ensure(x.len() == b.len(), || {
        format!("{} values for {} unknowns", x.len(), b.len())
    })?;
    match report.meta()["converged"].as_bool() {
        Some(c) => Ok((x, c)),
        None => contract("the report does not say whether the solve converged"),
    }
}

fn residual(a: &Dense, x: &[f64], b: &[f64]) -> f64 {
    difference(&systems::times(a, x), b)
}

fn rig(cx: &mut Ctx) -> R<Rig> {
    let params = cx.cases[0].params.clone();
    cx.rig(&params)
}

fn sample(cx: &mut Ctx) -> R {
    if solves(cx).is_ok() {
        each_solvable(cx, &mut |rig, s| solve(rig, &s.rhs).map(drop))?;
    }
    if eigens(cx).is_ok() {
        let rig = rig(cx)?;
        for e in problems(cx) {
            eigen(&rig, e, 3, usual(cx), None)?;
        }
        cx.done(rig);
    }
    Ok(())
}

fn honest(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-8, 1e-6);
    let check = |rig: &Rig, s: &Linear| {
        let (x, converged) = solve(rig, &s.rhs)?;
        match converged {
            false => Ok(()),
            true => within(residual(&s.matrix, &x, &s.rhs), tol, || {
                format!("{} is reported as converged; its residual", s.name)
            }),
        }
    };
    each_solvable(cx, &mut |rig, s| check(rig, s))
}

fn reuse(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-8, 1e-6);
    each_solvable(cx, &mut |rig, s| {
        for round in 0..3 {
            let x: Vec<f64> = (0..s.rhs.len()).map(|i| (i * round + 1) as f64).collect();
            let b = systems::times(&s.matrix, &x);
            let (x, _) = solve(rig, &b)?;
            within(residual(&s.matrix, &x, &b), tol, || {
                format!("solve {} of {} after one setup", round + 1, s.name)
            })?;
        }
        Ok(())
    })
}

fn solutions(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-7, 1e-5);
    each_solvable(cx, &mut |rig, s| {
        let (x, converged) = solve(rig, &s.rhs)?;
        if !converged {
            let m = format!("{} did not converge", s.name);
            return fail(codes::LINALG_NOT_CONVERGED, m);
        }
        let want = s.solution.as_deref().unwrap_or_default();
        within(difference(&x, want), tol, || {
            format!("the solution of {}", s.name)
        })
    })
}

fn zero(cx: &mut Ctx) -> R {
    each_solvable(cx, &mut |rig, s| {
        let (x, converged) = solve(rig, &vec![0.0; s.rhs.len()])?;
        ensure(converged, || {
            format!("{} with zero loads did not converge", s.name)
        })?;
        within(largest(&x), 0.0, || {
            format!("the solution of {} with zero loads", s.name)
        })
    })
}

fn unsolvable(cx: &mut Ctx) -> R {
    let mut tried = 0;
    let rig = rig(cx)?;
    for s in linear(cx).filter(|s| s.solution.is_none()) {
        tried += 1;
        match setup(&rig, s).and_then(|()| solve(&rig, &s.rhs)) {
            Ok((_, false)) => {}
            Ok((x, true)) => {
                let r = residual(&s.matrix, &x, &s.rhs);
                return contract(format!(
                    "{} has no solution, but the module reports converged (residual {r:.1e})",
                    s.name
                ));
            }
            Err(Stop::Fail(e)) if innermost(&e).category() == Category::Numerical => {}
            Err(e) => return Err(e),
        }
    }
    cx.done(rig);
    match tried {
        0 => skip("matrix_kinds has no kind of the singular test matrix"),
        _ => Ok(()),
    }
}

// ------------------------------------------------------------------ eigen

/// Eigenpairs: complex values, and vectors by pair.
struct Pairs {
    values: Vec<[f64; 2]>,
    vectors: Vec<Vec<[f64; 2]>>,
}

/// The `which` the tests use where any would do.
fn usual(cx: &Ctx) -> &'static str {
    match cx.has("eigen_which", "smallest") {
        true => "smallest",
        false if cx.has("eigen_which", "largest") => "largest",
        false => "target",
    }
}

fn problems(cx: &Ctx) -> impl Iterator<Item = &'static Eigen> {
    let all = systems::all().eigen.iter();
    // The matrices of the symmetric ones are positive definite too.
    all.filter(|e| fits(cx, e.symmetric, e.symmetric))
}

fn eigen(rig: &Rig, e: &Eigen, nev: usize, which: &str, target: Option<f64>) -> R<Pairs> {
    let mut spec = CallSpec::run("eigen")
        .input("a", matrix(rig, &e.k, e.symmetric)?)
        .param("nev", json!(nev))
        .param("which", json!(which));
    if let Some(b) = &e.m {
        spec = spec.input("b", matrix(rig, b, true)?);
    }
    if which == "target" {
        spec = spec.param("target", json!(target.unwrap_or(0.0)));
    }
    let out = rig.call(spec)?;
    let (Some(r), Some(report)) = (out.output("result"), out.output("report")) else {
        return fail(codes::HOST_PORT_TYPE, "eigen must return result and report");
    };
    let values: Vec<[f64; 2]> = r.array("values")?.to_vec()?;
    if report.meta()["converged"] == json!(false) {
        let said = r.meta()["converged"].as_u64();
        ensure(said.is_some(), || {
            "converged = false without the number of converged pairs".into()
        })?;
        let m = format!("{}: {said:?} of {nev} pairs converged", e.name);
        return fail(codes::LINALG_EIGEN_NOT_CONVERGED, m);
    }
    ensure(values.len() == nev, || {
        format!("{}: {} pairs for nev = {nev}", e.name, values.len())
    })?;
    let v = r.array("vectors")?;
    let n = e.k.len();
    ensure(v.shape() == [n, nev], || {
        format!("{}: vectors {:?}, want [{n}, {nev}]", e.name, v.shape())
    })?;
    let v: Vec<[f64; 2]> = v.to_vec()?;
    let column = |k: usize| (0..n).map(|i| v[i * nev + k]).collect();
    Ok(Pairs {
        values,
        vectors: (0..nev).map(column).collect(),
    })
}

fn times(a: Option<&Dense>, x: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let Some(a) = a else { return x.to_vec() };
    let part = |k: usize| systems::times(a, &x.iter().map(|z| z[k]).collect::<Vec<_>>());
    part(0)
        .into_iter()
        .zip(part(1))
        .map(|(r, i)| [r, i])
        .collect()
}

fn size(v: &[[f64; 2]]) -> f64 {
    v.iter()
        .map(|z| z[0] * z[0] + z[1] * z[1])
        .sum::<f64>()
        .sqrt()
}

/// `conj(x) . y`
fn inner(x: &[[f64; 2]], y: &[[f64; 2]]) -> [f64; 2] {
    let mut s = [0.0; 2];
    for (a, b) in x.iter().zip(y) {
        s[0] += a[0] * b[0] + a[1] * b[1];
        s[1] += a[0] * b[1] - a[1] * b[0];
    }
    s
}

fn check_pairs(e: &Eigen, p: &Pairs, tol: f64) -> R {
    for (l, x) in p.values.iter().zip(&p.vectors) {
        let ax = times(Some(&e.k), x);
        let bx = times(e.m.as_ref(), x);
        let r: Vec<[f64; 2]> = ax
            .iter()
            .zip(&bx)
            .map(|(a, b)| {
                [
                    a[0] - l[0] * b[0] + l[1] * b[1],
                    a[1] - l[0] * b[1] - l[1] * b[0],
                ]
            })
            .collect();
        let scale = size(&ax) + l[0].hypot(l[1]) * size(&bx);
        within(size(&r) / scale, tol, || {
            format!("the residual of the pair {l:?} of {}", e.name)
        })?;
    }
    Ok(())
}

fn each(cx: &mut Ctx, f: &mut dyn FnMut(&Eigen, &Pairs) -> R) -> R {
    let rig = rig(cx)?;
    for e in problems(cx) {
        let p = eigen(&rig, e, 3, usual(cx), None)?;
        f(e, &p)?;
    }
    cx.done(rig);
    Ok(())
}

fn pairs(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-7, 1e-5);
    each(cx, &mut |e, p| check_pairs(e, p, tol))
}

fn normalised(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-8, 1e-6);
    each(cx, &mut |e, p| {
        for (k, x) in p.vectors.iter().enumerate() {
            let n = inner(x, &times(e.m.as_ref(), x))[0].abs().sqrt();
            within((n - 1.0).abs(), tol, || {
                format!("the length {n} of vector {k} of {}", e.name)
            })?;
        }
        Ok(())
    })
}

fn orthogonal(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-8, 1e-6);
    each(cx, &mut |e, p| {
        if !e.symmetric {
            return Ok(());
        }
        for (l, x) in p.values.iter().zip(&p.vectors) {
            ensure(l[1] == 0.0, || {
                format!("{} is symmetric, its value {l:?} is not real", e.name)
            })?;
            let bx = times(e.m.as_ref(), x);
            for (k, y) in p.vectors.iter().enumerate() {
                if std::ptr::eq(x, y) {
                    break;
                }
                let [a, b] = inner(y, &bx);
                within(a.hypot(b), tol, || {
                    format!("the product of vector {k} of {} with a later one", e.name)
                })?;
            }
        }
        Ok(())
    })
}

/// The `nev` known values a call must give, by `key` from the smallest.
fn wanted(e: &Eigen, nev: usize, key: impl Fn(&[f64; 2]) -> f64) -> Vec<[f64; 2]> {
    let mut v = e.values.clone();
    v.sort_by(|a, b| key(a).total_cmp(&key(b)));
    v.truncate(nev);
    v
}

/// Compares two sets of values, whatever their order.
fn same(e: &Eigen, have: &[[f64; 2]], want: &[[f64; 2]], tol: f64) -> R {
    let mut left: Vec<[f64; 2]> = have.to_vec();
    let scale = want.iter().map(|l| l[0].hypot(l[1])).fold(1e-300, f64::max);
    for w in want {
        let far = |l: &[f64; 2]| (l[0] - w[0]).hypot(l[1] - w[1]);
        let near = (0..left.len()).min_by(|a, b| far(&left[*a]).total_cmp(&far(&left[*b])));
        let Some(k) = near else { break };
        let l = left.swap_remove(k);
        within(far(&l) / scale, tol, || {
            format!("the eigenvalue {w:?} of {} (nearest found: {l:?})", e.name)
        })?;
    }
    Ok(())
}

fn spectra(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-8, 1e-6);
    let which: BTreeSet<String> = cx.list("eigen_which").into_iter().collect();
    let rig = rig(cx)?;
    for e in problems(cx).filter(|e| e.symmetric) {
        let nev = 4.min(e.values.len());
        for w in which.iter().filter(|w| *w != "target") {
            let sign = if w == "largest" { -1.0 } else { 1.0 };
            let p = eigen(&rig, e, nev, w, None)?;
            same(e, &p.values, &wanted(e, nev, |l| sign * l[0]), tol)?;
        }
    }
    cx.done(rig);
    Ok(())
}

fn complex(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-8, 1e-6);
    let rig = rig(cx)?;
    for e in problems(cx).filter(|e| !e.symmetric) {
        // All of them: which one of a pair would be the smaller is open.
        let p = eigen(&rig, e, e.values.len(), usual(cx), None)?;
        same(e, &p.values, &e.values, tol)?;
        check_pairs(e, &p, 1e-7)?;
    }
    cx.done(rig);
    Ok(())
}

fn target(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-8, 1e-6);
    let rig = rig(cx)?;
    for e in problems(cx).filter(|e| e.symmetric) {
        // Just beside a value in the middle, so that none are as near.
        let mut all: Vec<f64> = e.values.iter().map(|l| l[0]).collect();
        all.sort_by(f64::total_cmp);
        let mid = all.len() / 2;
        let t = all[mid] + 0.1 * (all[all.len() - 1] - all[0]) / all.len() as f64;
        let key = |l: &[f64; 2]| (l[0] - t).abs();
        // Do not cut through a repeated value.
        let near = wanted(e, e.values.len(), key);
        let same_as = |k: usize| (key(&near[k]) - key(&near[k - 1])).abs() < 1e-9 * all[mid].abs();
        let nev = (2..near.len()).find(|&k| !same_as(k)).unwrap_or(1);
        let p = eigen(&rig, e, nev, "target", Some(t))?;
        same(e, &p.values, &near[..nev], tol)?;
        // A second search finds what the first one factorized, or does it
        // again; the answer is the same.
        let again = eigen(&rig, e, nev, "target", Some(t))?;
        same(e, &again.values, &p.values, tol)?;
        // Another shift must not find the factors of this one.
        let far = all[0] - 0.1 * (all[all.len() - 1] - all[0]).max(1.0);
        let first = eigen(&rig, e, 1, "target", Some(far))?;
        same(e, &first.values, &[[all[0], 0.0]], tol)?;
    }
    if solves(cx).is_ok() && reuses(cx).is_ok() {
        between(cx, &rig)?;
    }
    cx.done(rig);
    Ok(())
}

/// A search between `setup` and `solve` leaves the factors of `setup`.
fn between(cx: &mut Ctx, rig: &Rig) -> R {
    let tol = cx.tol(1e-8, 1e-6);
    let mut pairs = problems(cx).filter(|e| e.symmetric);
    let Some(e) = pairs.next() else {
        return Ok(());
    };
    for s in linear(cx).filter(|s| s.positive_definite && s.solution.is_some()) {
        setup(rig, s)?;
        eigen(rig, e, 1, "target", Some(e.values[0][0] - 0.5))?;
        let (x, _) = solve(rig, &s.rhs)?;
        let want = s.solution.as_deref().unwrap_or_default();
        within(difference(&x, want), tol, || {
            format!("{}: solved after an eigenvalue search", s.name)
        })?;
    }
    Ok(())
}
