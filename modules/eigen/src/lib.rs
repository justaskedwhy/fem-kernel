//! `fem.ref.eigen`: a few eigenpairs of `A x = lambda B x`, with `A`
//! symmetric and `B` symmetric positive definite (the identity when it is
//! left out), by shift-invert Lanczos.
//!
//! The Krylov space of `(A - s B)^-1 B` is orthogonal in the `B` inner
//! product, and kept so by reorthogonalizing against all of it. One
//! Krylov space holds one vector per eigenvalue, however often it is
//! repeated, so runs go on with a new start vector, orthogonal to the
//! pairs already found, until a run brings no better one.

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

#[path = "../../direct/src/csr.rs"]
mod csr;
#[path = "../../direct/src/factor.rs"]
mod factor;

use std::time::Instant;

use csr::Csr;
use factor::{Factor, Method};
use faer::{Mat, Side};
use fem_module_rt::{Cx, ErrorCode, Module, Out, Reply, Res, Stop, bad_param, codes, fail};
use serde_json::{Value, json};

#[derive(Copy, Clone, Debug, Default, PartialEq)]
enum Which {
    #[default]
    Smallest,
    Largest,
    Target(f64),
}

/// The module.
#[derive(Debug, Default)]
pub struct Eigen {
    params: Value,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn product(m: &Csr, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    m.mul(x, &mut y);
    y
}

fn identity(n: usize) -> Csr {
    Csr {
        n,
        indptr: (0..=n).collect(),
        indices: (0..n).collect(),
        data: vec![1.0; n],
        symmetric: true,
    }
}

/// `A - s B`, on the union of the two patterns.
fn shifted(a: &Csr, b: &Csr, s: f64) -> Csr {
    let mut m = Csr {
        n: a.n,
        indptr: vec![0],
        ..Csr::default()
    };
    for r in 0..a.n {
        let (mut i, mut j) = (a.indptr[r], b.indptr[r]);
        let (ni, nj) = (a.indptr[r + 1], b.indptr[r + 1]);
        while i < ni || j < nj {
            let p = if i < ni { a.indices[i] } else { usize::MAX };
            let q = if j < nj { b.indices[j] } else { usize::MAX };
            let mut v = 0.0;
            if p <= q {
                v += a.data[i];
                i += 1;
            }
            if q <= p {
                v -= s * b.data[j];
                j += 1;
            }
            m.indices.push(p.min(q));
            m.data.push(v);
        }
        m.indptr.push(m.indices.len());
    }
    m
}

/// Largest `|a_ij - a_ji|` relative to the largest entry.
fn asymmetry(a: &Csr, stop: Stop<'_>) -> Res<f64> {
    let at = |r: usize, c: usize| {
        let row = a.indptr[r]..a.indptr[r + 1];
        match a.indices[row.clone()].binary_search(&c) {
            Ok(k) => a.data[row.start + k],
            Err(_) => 0.0,
        }
    };
    let (mut worst, mut largest) = (0.0f64, 0.0f64);
    for r in 0..a.n {
        stop.at(r)?;
        for k in a.indptr[r]..a.indptr[r + 1] {
            worst = worst.max((a.data[k] - at(a.indices[k], r)).abs());
            largest = largest.max(a.data[k].abs());
        }
    }
    Ok(if largest > 0.0 { worst / largest } else { 0.0 })
}

/// Reproducible start vectors.
fn start(n: usize, run: u64) -> Vec<f64> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(run + 1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

struct Pair {
    value: f64,
    vector: Vec<f64>,
    /// `B vector`, to keep others orthogonal to it.
    image: Vec<f64>,
    residual: f64,
}

/// A pair whose residual gets no smaller counts when it is this small: only
/// round-off is left (D-152).
const FLOOR: f64 = 1e-6;

/// What one Lanczos run gives.
#[derive(Default)]
struct Run {
    /// The wanted pairs that converged, best first.
    pairs: Vec<Pair>,
    /// It got all it was asked for.
    complete: bool,
    steps: usize,
    /// The largest residual that a larger space would not make smaller,
    /// of the pairs that did not converge.
    stuck: Option<f64>,
}

/// The operator of the Krylov space: `(A - s B)^-1 B`, or `B^-1 A`.
struct Problem<'s> {
    stop: Stop<'s>,
    a: Csr,
    b: Csr,
    factor: Factor,
    shift: Option<f64>,
}

impl<'s> Problem<'s> {
    /// Chooses the shift. For the smallest eigenvalues it lies below all
    /// of them, which holds exactly when `A - s B` has a Cholesky factor.
    fn new(a: Csr, b: Csr, which: Which, stop: Stop<'s>) -> Res<Problem<'s>> {
        let shift = match which {
            Which::Largest => {
                let factor = Factor::new(b.clone(), Method::Cholesky, None, stop)?;
                return Ok(Problem {
                    stop,
                    a,
                    b,
                    factor,
                    shift: None,
                });
            }
            Which::Target(s) => s,
            Which::Smallest => {
                let size = |m: &Csr| m.data.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let step = (1e-3 * size(&a) / size(&b)).max(f64::MIN_POSITIVE);
                let mut s = 0.0;
                for k in 0..40 {
                    let m = shifted(&a, &b, s);
                    let factor = Factor::new(m, Method::Cholesky, None, stop);
                    stop.check()?;
                    if let Ok(factor) = factor {
                        return Ok(Problem {
                            stop,
                            a,
                            b,
                            factor,
                            shift: Some(s),
                        });
                    }
                    s = -step * 4f64.powi(k);
                }
                return Err(fail(
                    codes::LINALG_SINGULAR,
                    "no shift makes A - s B positive definite: is B positive definite?",
                ));
            }
        };
        let factor = Factor::new(shifted(&a, &b, shift), Method::Lu, None, stop)
            .map_err(|e| e.with_hint("the target is an eigenvalue: move it a little"))?;
        Ok(Problem {
            stop,
            a,
            b,
            factor,
            shift: Some(shift),
        })
    }

    fn apply(&self, x: &[f64], bx: &[f64]) -> Vec<f64> {
        let mut y = match self.shift {
            Some(_) => bx.to_vec(),
            None => product(&self.a, x),
        };
        self.factor.apply(&mut y);
        y
    }

    /// The eigenvalue that `theta` of the operator stands for.
    fn value(&self, theta: f64) -> f64 {
        match self.shift {
            Some(s) => s + 1.0 / theta,
            None => theta,
        }
    }

    /// Order of preference: smaller first.
    fn rank(&self, which: Which, value: f64) -> f64 {
        match which {
            Which::Smallest => value,
            Which::Largest => -value,
            Which::Target(t) => (value - t).abs(),
        }
    }

    fn pair(&self, x: Vec<f64>) -> Pair {
        let bx = product(&self.b, &x);
        let len = dot(&x, &bx).sqrt();
        let x: Vec<f64> = x.iter().map(|v| v / len).collect();
        let bx: Vec<f64> = bx.iter().map(|v| v / len).collect();
        let ax = product(&self.a, &x);
        let value = dot(&x, &ax);
        let r: Vec<f64> = ax.iter().zip(&bx).map(|(a, b)| a - value * b).collect();
        // Relative to the shift too, so that lambda = 0 can converge.
        let scale = norm(&ax) + (value.abs() + self.shift.unwrap_or(0.0).abs()) * norm(&bx);
        Pair {
            value,
            vector: x,
            image: bx,
            residual: norm(&r) / scale.max(f64::MIN_POSITIVE),
        }
    }

    /// One Lanczos run, orthogonal to `found`.
    fn run(
        &self,
        found: &[Pair],
        run: u64,
        want: usize,
        which: Which,
        rtol: f64,
        max: usize,
    ) -> Res<Run> {
        let n = self.a.n;
        // The largest residual at the last look.
        let mut before = f64::INFINITY;
        let max = max.min(n - found.len());
        let (mut v, mut bv): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (vec![], vec![]);
        let (mut alpha, mut beta): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
        let clean = |w: &mut Vec<f64>, v: &[Vec<f64>], bv: &[Vec<f64>]| {
            for _ in 0..2 {
                let old = found.iter().map(|p| (&p.vector, &p.image));
                for (q, bq) in old.chain(v.iter().zip(bv)) {
                    let c = dot(w, bq);
                    for (w, q) in w.iter_mut().zip(q) {
                        *w -= c * q;
                    }
                }
            }
        };
        // One application takes the start vector into the range of the
        // operator, away from modes that only round-off would hold.
        let s = start(n, run);
        let mut w = self.apply(&s, &product(&self.b, &s));
        clean(&mut w, &[], &[]);
        loop {
            self.stop.check()?;
            let bw = product(&self.b, &w);
            let len = dot(&w, &bw).max(0.0).sqrt();
            let scale = alpha.iter().fold(0.0f64, |m, a| m.max(a.abs()));
            // The Krylov space is invariant: nothing more to find in it.
            let end = v.len() == max || (!v.is_empty() && len <= 1e-13 * scale) || len == 0.0;
            if end || (v.len() >= want + 2 && v.len() % 5 == 0) {
                let k = v.len();
                if k == 0 {
                    return Ok(Run {
                        complete: true,
                        ..Run::default()
                    });
                }
                let t = Mat::from_fn(k, k, |i, j| match i.abs_diff(j) {
                    0 => alpha[i],
                    1 => beta[i.min(j) + 1],
                    _ => 0.0,
                });
                let e = t
                    .self_adjoint_eigen(Side::Lower)
                    .map_err(|e| fail(codes::LINALG_BREAKDOWN, format!("{e:?}")))?;
                let s = e.S().column_vector();
                let mut order: Vec<usize> = (0..k).filter(|&i| s[i] != 0.0).collect();
                order.sort_by(|&i, &j| {
                    let r = |i: usize| self.rank(which, self.value(s[i]));
                    r(i).total_cmp(&r(j))
                });
                order.truncate(want);
                // The cheap estimate first: the last row of the vectors.
                let small = |i: usize| (len * e.U()[(k - 1, i)]).abs() <= 0.1 * rtol * s[i].abs();
                if end || (order.len() == want && order.iter().all(|&i| small(i))) {
                    let pairs: Vec<Pair> = order
                        .iter()
                        .map(|&i| {
                            let mut x = vec![0.0; n];
                            for (j, v) in v.iter().enumerate() {
                                let c = e.U()[(j, i)];
                                for (x, v) in x.iter_mut().zip(v) {
                                    *x += c * v;
                                }
                            }
                            self.pair(x)
                        })
                        .collect();
                    let worst = pairs.iter().fold(0.0f64, |m, p| m.max(p.residual));
                    // The space holds the pairs, and their residuals fall no
                    // more.
                    let flat = end || worst > 0.5 * before;
                    before = worst;
                    let settled: Vec<bool> = order.iter().map(|&i| flat && small(i)).collect();
                    let good = |p: &Pair, settled: bool| {
                        p.residual <= rtol || (settled && p.residual <= FLOOR)
                    };
                    let complete = pairs.iter().zip(&settled).all(|(p, s)| good(p, *s));
                    if complete || end {
                        let mut out = Run {
                            complete,
                            steps: k,
                            ..Run::default()
                        };
                        for (p, settled) in pairs.into_iter().zip(settled) {
                            if good(&p, settled) {
                                out.pairs.push(p);
                            } else if settled {
                                let r = out.stuck.unwrap_or(0.0);
                                out.stuck = Some(p.residual.max(r));
                            }
                        }
                        return Ok(out);
                    }
                }
            }
            beta.push(len);
            v.push(w.iter().map(|w| w / len).collect());
            bv.push(bw.iter().map(|w| w / len).collect());
            let k = v.len() - 1;
            w = self.apply(&v[k], &bv[k]);
            alpha.push(dot(&w, &bv[k]));
            clean(&mut w, &v, &bv);
        }
    }

    /// The `nev` best pairs, and the number of Lanczos steps.
    fn solve(&self, nev: usize, which: Which, rtol: f64, max: usize) -> Res<(Vec<Pair>, usize)> {
        let nev = nev.min(self.a.n);
        let mut found: Vec<Pair> = Vec::new();
        let mut steps = 0;
        for run in 0.. {
            if found.len() == self.a.n {
                break;
            }
            let last = found.get(nev - 1).map(|p| self.rank(which, p.value));
            // Later runs only look for what the first ones missed.
            let want = if last.is_some() { 1 } else { nev - found.len() };
            let r = self.run(&found, run, want, which, rtol, max)?;
            let (new, complete) = (r.pairs, r.complete);
            steps += r.steps;
            let better = |p: &Pair| last.is_none_or(|l| self.rank(which, p.value) < l);
            let gain = new.iter().any(better);
            found.extend(new);
            found.sort_by(|p, q| {
                let r = |p: &Pair| self.rank(which, p.value);
                r(p).total_cmp(&r(q))
            });
            if !gain {
                let have = found.len().min(nev);
                if have < nev || !complete {
                    let mut e = fail(
                        codes::LINALG_EIGEN_NOT_CONVERGED,
                        format!("{have} of {nev} eigenpairs converged to rtol = {rtol:e} in a Krylov space of at most {max}"),
                    )
                    .with_hint(match r.stuck {
                        Some(r) => format!("a larger max_subspace does not help: round-off keeps the residual at {r:.1e}. Set rtol = {:.0e} if that is enough", 10.0 * r),
                        None => "raise max_subspace, or pick a target close to the eigenvalues you want".into(),
                    });
                    e.details = json!({"converged": have, "wanted": nev})
                        .as_object()
                        .cloned()
                        .unwrap_or_default();
                    return Err(e);
                }
                break;
            }
        }
        found.truncate(nev);
        // Values in rising order, whatever was asked for.
        found.sort_by(|p, q| p.value.total_cmp(&q.value));
        Ok((found, steps))
    }
}

impl Module for Eigen {
    fn configure(&mut self, params: &Value) -> Res<()> {
        self.params = params.clone();
        Ok(())
    }

    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        if operation == "setup" {
            // Eigenvalue runs bring their own matrices and shifts.
            return Ok(Reply::new());
        }
        if operation != "eigen" {
            return Err(fem_module_rt::no_operation(operation));
        }
        let clock = Instant::now();
        let get = |key: &str| match cx.param(key) {
            Value::Null => &self.params[key],
            v => v,
        };
        let nev = match (get("nev"), get("nev").as_u64()) {
            (Value::Null, _) => 6,
            (_, Some(n)) if n > 0 => n as usize,
            (v, _) => return Err(bad_param("nev", format!("{v} is not a positive count"))),
        };
        let target = match (get("target"), get("target").as_f64()) {
            (Value::Null, _) => None,
            (_, Some(t)) => Some(t),
            (v, None) => return Err(bad_param("target", format!("{v} is not a number"))),
        };
        let which = match (get("which"), get("which").as_str()) {
            (Value::Null, _) | (_, Some("smallest")) => Which::Smallest,
            (_, Some("largest")) => Which::Largest,
            (_, Some("target")) => Which::Target(
                target.ok_or_else(|| bad_param("target", "which = \"target\" needs a number"))?,
            ),
            (w, _) => {
                return Err(bad_param(
                    "which",
                    format!("{w}: smallest, largest or target"),
                ));
            }
        };
        let rtol = self.params["rtol"].as_f64().unwrap_or(1e-8);
        let max = self.params["max_subspace"].as_u64();
        let max = max.map_or(20 * nev + 100, |m| m as usize);
        let ap = cx.input("a")?;
        let a = Csr::read(ap)?;
        let unit = |o: &fem_module_rt::Obj<'_>| o.unit("data").map(str::to_string);
        let mut units = (unit(ap), None);
        let b = match cx.input_opt("b") {
            None => identity(a.n),
            Some(o) => {
                units.1 = unit(o);
                Csr::read(o)?
            }
        };
        if a.n != b.n {
            return Err(fail(
                codes::HOST_PORT_TYPE,
                format!("a has {} rows, b {}", a.n, b.n),
            ));
        }
        if a.n == 0 {
            return Err(fail(codes::HOST_PORT_TYPE, "the matrix is empty"));
        }
        for (m, name) in [(&a, "a"), (&b, "b")] {
            let s = asymmetry(m, cx.stop())?;
            if s > 1e-9 {
                return Err(fail(
                    codes::HOST_PORT_TYPE,
                    format!(
                        "{name} is not symmetric (relative difference {s:.1e}); this solver needs symmetric matrices"
                    ),
                ));
            }
        }
        let n = a.n;
        let (pairs, steps) = Problem::new(a, b, which, cx.stop())?.solve(nev, which, rtol, max)?;
        let k = pairs.len();
        let values = pairs.iter().map(|p| [p.value, 0.0]).collect();
        let mut vectors = vec![[0.0; 2]; n * k];
        for (j, p) in pairs.iter().enumerate() {
            // The largest entry is positive, so that runs agree.
            let top = p.vector.iter().fold(0.0f64, |m, v| {
                if v.abs() > m.abs() * (1.0 + 1e-6) {
                    *v
                } else {
                    m
                }
            });
            let sign = if top < 0.0 { -1.0 } else { 1.0 };
            for (i, x) in p.vector.iter().enumerate() {
                vectors[i * k + j][0] = sign * x;
            }
        }
        // The kernel's operators share one unit, so theirs cancels.
        let unit = match units {
            (Some(a), None) => a,
            _ => "1".into(),
        };
        let result = Out::new(
            "EigenResult",
            json!({"nev": k, "symmetric": true, "converged": k}),
        )
        .c128("values", &[k], Some(&unit), values)
        .c128("vectors", &[n, k], Some("1"), vectors);
        let report = Out::new(
            "LinalgReport",
            json!({
                "converged": true,
                "iterations": steps,
                "wall_time_s": clock.elapsed().as_secs_f64(),
                "method": "shift-invert Lanczos",
            }),
        )
        .f64(
            "residual_history",
            &[k],
            Some("1"),
            pairs.iter().map(|p| p.residual).collect(),
        );
        let mut reply = Reply::new()
            .output("result", result)
            .output("report", report);
        let worst = pairs.iter().fold(0.0f64, |m, p| m.max(p.residual));
        if worst > rtol {
            let m = format!(
                "round-off keeps the residuals of the eigenpairs at {worst:.1e}; rtol = {rtol:e} was asked for. They are as exact as these matrices allow; rtol = {:.0e} asks for no more than that",
                10.0 * worst
            );
            reply = reply.warning(ErrorCode("fem.ref.eigen.round_off"), m);
        }
        Ok(reply)
    }
}

fem_module_rt::export_module!(Eigen);

#[cfg(test)]
mod tests {
    use super::*;
    use fem_module_rt::testing::Loaded;
    use std::f64::consts::PI;

    fn port(a: &Csr) -> Out {
        let nnz = a.data.len();
        Out::new("CsrMatrix", json!({"shape": [a.n, a.n], "spd_hint": false}))
            .i64(
                "indptr",
                &[a.n + 1],
                a.indptr.iter().map(|&v| v as i64).collect(),
            )
            .i32(
                "indices",
                &[nnz],
                a.indices.iter().map(|&v| v as i32).collect(),
            )
            .f64("data", &[nnz], Some("1"), a.data.clone())
    }

    /// The banded matrix with `d` on the diagonal and `o` beside it.
    fn band(n: usize, d: f64, o: f64) -> Csr {
        let mut a = Csr {
            n,
            indptr: vec![0],
            ..Csr::default()
        };
        for r in 0..n {
            for c in r.saturating_sub(1)..(r + 2).min(n) {
                a.indices.push(c);
                a.data.push(if c == r { d } else { o });
            }
            a.indptr.push(a.indices.len());
        }
        a
    }

    fn solve(a: &Csr, b: Option<&Csr>, p: Value) -> Res<Vec<f64>> {
        let mut m = Loaded::<Eigen>::new(json!({})).unwrap();
        let mut inputs = vec![("a", port(a))];
        if let Some(b) = b {
            inputs.push(("b", port(b)));
        }
        let r = m.run("eigen", p, inputs)?;
        assert_eq!(r.output("report").meta()["converged"], true);
        let o = r.output("result");
        assert!(o.has("vectors"));
        Ok(m_values(&r))
    }

    fn m_values(r: &fem_module_rt::testing::Answer) -> Vec<f64> {
        r.output("result")
            .c128("values")
            .unwrap()
            .iter()
            .map(|v| v[0])
            .collect()
    }

    #[test]
    fn the_1d_laplacian_with_linear_elements() {
        // lambda_k = 6/h^2 (1 - cos kph) / (2 + cos kph) for -u'' on (0, 1).
        let n = 99;
        let h = 1.0 / (n + 1) as f64;
        let k = band(n, 2.0 / h, -1.0 / h);
        let m = band(n, 4.0 * h / 6.0, h / 6.0);
        let exact = |j: usize| {
            let c = (j as f64 * PI * h).cos();
            6.0 / (h * h) * (1.0 - c) / (2.0 + c)
        };
        let check = |p: Value, want: Vec<f64>| {
            let v = solve(&k, Some(&m), p).unwrap();
            assert_eq!(v.len(), want.len());
            for (v, w) in v.iter().zip(want) {
                assert!((v - w).abs() < 1e-9 * w, "{v} vs {w}");
            }
        };
        check(json!({"nev": 5}), (1..=5).map(exact).collect());
        check(
            json!({"nev": 3, "which": "largest"}),
            (n - 2..=n).map(exact).collect(),
        );
        check(
            json!({"nev": 3, "which": "target", "target": exact(10)* 1.01}),
            (9..=11).map(exact).collect(),
        );
        assert!((exact(1) - PI * PI).abs() < 1e-2);
    }

    #[test]
    fn repeated_eigenvalues_are_all_found() {
        // Three equal blocks: every eigenvalue three times.
        let t = band(30, 2.0, -1.0);
        let mut a = Csr {
            n: 90,
            indptr: vec![0],
            ..Csr::default()
        };
        for b in 0..3 {
            for r in 0..30 {
                for k in t.indptr[r]..t.indptr[r + 1] {
                    a.indices.push(b * 30 + t.indices[k]);
                    a.data.push(t.data[k]);
                }
                a.indptr.push(a.indices.len());
            }
        }
        let v = solve(&a, None, json!({"nev": 7})).unwrap();
        for (i, v) in v.iter().enumerate() {
            let want = 2.0 - 2.0 * ((i / 3 + 1) as f64 * PI / 31.0).cos();
            assert!((v - want).abs() < 1e-10, "{i}: {v} vs {want}");
        }
        // All of them, and no more than there are.
        assert_eq!(solve(&t, None, json!({"nev": 40})).unwrap().len(), 30);
    }

    #[test]
    fn singular_and_indefinite_matrices() {
        // Free ends: lambda = 0; shifted down, everything is negative.
        for (shift, first) in [(0.0, 0.0), (5.0, -5.0)] {
            let mut a = band(50, 2.0 - shift, -1.0);
            a.data[0] -= 1.0;
            *a.data.last_mut().unwrap() -= 1.0;
            let v = solve(&a, None, json!({"nev": 2})).unwrap();
            assert!((v[0] - first).abs() < 1e-9, "{v:?}");
            assert!((v[1] - v[0] - 2.0 + 2.0 * (PI / 50.0).cos()).abs() < 1e-9);
        }
    }

    #[test]
    fn a_pair_at_round_off_counts() {
        // More than 16 digits can give.
        let a = band(400, 2.0, -1.0);
        let mut m = Loaded::<Eigen>::new(json!({"rtol": 1e-17})).unwrap();
        let r = m.run("eigen", json!({"nev": 3}), vec![("a", port(&a))]);
        let r = r.unwrap();
        assert_eq!(r.output("report").meta()["converged"], true);
        assert_eq!(r.json["warnings"][0]["code"], "fem.ref.eigen.round_off");
        for (k, v) in m_values(&r).iter().enumerate() {
            let want = 2.0 - 2.0 * ((k + 1) as f64 * PI / 401.0).cos();
            assert!((v - want).abs() < 1e-7 * want, "{v} vs {want}");
        }
    }

    #[test]
    fn unsymmetric_and_unconverged_are_errors() {
        let mut a = band(10, 2.0, -1.0);
        a.data[1] = 0.5;
        assert!(solve(&a, None, json!({})).is_err());

        let mut m = Loaded::<Eigen>::new(json!({"max_subspace": 4, "rtol": 1e-13})).unwrap();
        let p = json!({"nev": 4, "which": "largest"});
        let e = m
            .run("eigen", p, vec![("a", port(&band(300, 2.0, -1.0)))])
            .unwrap_err();
        assert_eq!(e.code.as_str(), codes::LINALG_EIGEN_NOT_CONVERGED.0);
    }

    #[test]
    fn a_cancelled_call_ends() {
        let mut m = Loaded::<Eigen>::new(json!({})).unwrap();
        m.cancelled = true;
        let e = m.run(
            "eigen",
            json!({"nev": 2}),
            vec![("a", port(&band(20, 2.0, -1.0)))],
        );
        assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
    }
}
