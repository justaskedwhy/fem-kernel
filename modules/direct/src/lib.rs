//! `fem.ref.direct`: sparse direct solves with faer. `setup` factorizes,
//! `solve` reuses the factorization and checks its own residual.

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

mod csr;
mod factor;

use std::time::Instant;

use csr::Csr;
use factor::{Factor, Method, may_be_spd};
use fem_module_rt::{Cx, Module, Out, Reply, Res, Stop, bad_param, codes, fail};
use serde_json::{Value, json};

/// Relative residual above which the matrix counts as singular.
const BAD_RESIDUAL: f64 = 1e-6;

/// The module.
#[derive(Debug, Default)]
pub struct Direct {
    method: Method,
    factor: Option<Factor>,
}

/// Solves `A x = b`; gives x and the relative residual after each
/// refinement step.
fn solve(f: &Factor, b: &[f64], stop: Stop<'_>) -> Res<(Vec<f64>, Vec<f64>)> {
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb = norm(b);
    let mut x = b.to_vec();
    if nb == 0.0 {
        return Ok((x, vec![0.0]));
    }
    f.apply(&mut x);
    let mut history: Vec<f64> = Vec::new();
    let mut r = vec![0.0; b.len()];
    loop {
        stop.check()?;
        f.a.mul(&x, &mut r);
        for (r, b) in r.iter_mut().zip(b) {
            *r = b - *r;
        }
        let rel = norm(&r) / nb;
        history.push(rel);
        let better = history.len() < 2 || rel < 0.5 * history[history.len() - 2];
        if rel.is_nan() || rel <= 1e-14 || !better || history.len() > 3 {
            return Ok((x, history));
        }
        f.apply(&mut r);
        for (x, d) in x.iter_mut().zip(&r) {
            *x += d;
        }
    }
}

/// Bytes that a factorization holds at its peak: the module's copy of the
/// matrix, the factor, and the workspace of its supernodes. The fill is
/// known only after the ordering, so this is the growth with `n` that theory
/// has for meshes in 3D, and that was measured in 2D, with factors measured
/// on elasticity and Poisson problems of 10 to 330 thousand unknowns. It is
/// right within a factor of two.
fn estimate(n: f64, nnz: f64, dim: u64, cholesky: bool) -> f64 {
    let fill = match (dim, cholesky) {
        (..=1, _) => 200.0 * n,
        (2, true) => 70.0 * n.powf(1.25),
        (2, false) => 370.0 * n.powf(1.25),
        (_, true) => 400.0 * n.powf(4.0 / 3.0),
        (_, false) => 1700.0 * n.powf(4.0 / 3.0),
    };
    16.0 * nnz + fill
}

impl Module for Direct {
    fn configure(&mut self, params: &Value) -> Res<()> {
        self.method = match params["method"].as_str() {
            None | Some("auto") => Method::Auto,
            Some("lu") => Method::Lu,
            Some("cholesky") => Method::Cholesky,
            Some(m) => return Err(bad_param("method", format!("unknown method {m}"))),
        };
        Ok(())
    }

    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        match operation {
            "setup" => {
                let a = Csr::read(cx.input("matrix")?)?;
                let old = self.factor.take();
                let f = Factor::new(a, self.method, old, cx.stop())?;
                if f.fell_back {
                    cx.info("the matrix is symmetric but not positive definite: LU in place of Cholesky");
                }
                self.factor = Some(f);
                Ok(Reply::new())
            }
            "solve" => {
                let clock = Instant::now();
                let mut f = self
                    .factor
                    .as_ref()
                    .ok_or_else(|| fail(codes::HOST_MODULE_ERROR, "solve before setup"))?;
                let rhs = cx.input("rhs")?;
                let b = rhs.f64("values")?;
                if b.len() != f.a.n {
                    return Err(fail(
                        codes::HOST_PORT_TYPE,
                        format!("rhs has {} entries, the matrix {} rows", b.len(), f.a.n),
                    ));
                }
                let bad = |h: &[f64]| h.last().is_none_or(|r| !r.is_finite() || *r > BAD_RESIDUAL);
                let (mut x, mut history) = solve(f, b, cx.stop())?;
                // Nearly not positive definite; LU has pivots.
                if bad(&history) && self.method == Method::Auto && may_be_spd(&f.a) && !f.fell_back
                {
                    cx.info("Cholesky left a large residual: LU in its place");
                    let lu = Factor::after_cholesky(f.a.clone(), None, cx.stop())?;
                    f = self.factor.insert(lu);
                    (x, history) = solve(f, b, cx.stop())?;
                }
                if bad(&history) {
                    let last = history[history.len() - 1];
                    return Err(fail(
                        codes::LINALG_SINGULAR,
                        format!(
                            "{} left a relative residual of {last:.3e}: the matrix is singular or nearly so",
                            f.method()
                        ),
                    )
                    .with_hint("a singular matrix often means missing boundary conditions, or a field fixed only up to a constant"));
                }
                let report = Out::new(
                    "LinalgReport",
                    json!({
                        "converged": true,
                        "iterations": history.len(),
                        "wall_time_s": clock.elapsed().as_secs_f64(),
                        "method": f.method(),
                        "fell_back": f.fell_back,
                        "not_positive_definite": f.indefinite,
                    }),
                )
                .f64("residual_history", &[history.len()], Some("1"), history);
                Ok(Reply::new()
                    .output("solution", Out::vector(x))
                    .output("report", report))
            }
            "estimate" => {
                let get = |k: &str| cx.param(k).as_f64().unwrap_or(0.0);
                let dim = cx.param("dim").as_u64().unwrap_or(3);
                let cholesky = match self.method {
                    Method::Auto => cx.param("symmetric") == true,
                    m => m == Method::Cholesky,
                };
                let bytes = estimate(get("n"), get("nnz"), dim, cholesky);
                Ok(Reply::new().value("estimate", json!({"bytes": bytes as u64})))
            }
            _ => Err(fem_module_rt::no_operation(operation)),
        }
    }
}

fem_module_rt::export_module!(Direct);

#[cfg(test)]
mod tests {
    use super::*;
    use fem_module_rt::testing::Loaded;

    /// A dense matrix as CSR, zeros dropped.
    fn csr(a: &[Vec<f64>], symmetric: bool) -> Out {
        let n = a.len();
        let (mut p, mut j, mut v) = (vec![0i64], vec![], vec![]);
        for row in a {
            // Unsorted on purpose.
            for (k, x) in row.iter().enumerate().rev().filter(|(_, x)| **x != 0.0) {
                j.push(k as i32);
                v.push(*x);
            }
            p.push(j.len() as i64);
        }
        let nnz = j.len();
        Out::new(
            "CsrMatrix",
            json!({"shape": [n, n], "symmetric": symmetric}),
        )
        .i64("indptr", &[n + 1], p)
        .i32("indices", &[nnz], j)
        .f64("data", &[nnz], Some("1"), v)
    }

    /// Dense Gaussian elimination, the reference.
    fn dense(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
        let n = b.len();
        let mut m: Vec<Vec<f64>> = a
            .iter()
            .zip(b)
            .map(|(r, b)| [r.clone(), vec![*b]].concat())
            .collect();
        for c in 0..n {
            let p = (c..n)
                .max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))
                .unwrap();
            m.swap(c, p);
            let pivot = m[c].clone();
            for row in &mut m[c + 1..] {
                let f = row[c] / pivot[c];
                for (x, p) in row.iter_mut().zip(&pivot) {
                    *x -= f * p;
                }
            }
        }
        let mut x = vec![0.0; n];
        for r in (0..n).rev() {
            x[r] = (m[r][n] - (r + 1..n).map(|k| m[r][k] * x[k]).sum::<f64>()) / m[r][r];
        }
        x
    }

    /// Reproducible numbers in [-1, 1].
    fn noise(k: usize) -> f64 {
        ((k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11) as f64 / (1u64 << 52) as f64
            - 1.0
    }

    fn matrix(n: usize, spd: bool) -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        let (p, q) = if spd { (i.min(j), i.max(j)) } else { (i, j) };
                        if i == j {
                            6.0
                        } else if (p * 7 + q * 3) % 5 == 0 {
                            noise(p * n + q)
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn matches_a_dense_solve() {
        for (spd, name) in [(true, "Cholesky"), (false, "LU")] {
            let a = matrix(12, spd);
            let b: Vec<f64> = (0..12).map(noise).collect();
            let mut m = Loaded::<Direct>::new(json!({})).unwrap();
            m.run("setup", json!({}), vec![("matrix", csr(&a, spd))])
                .unwrap();
            let r = m
                .run("solve", json!({}), vec![("rhs", Out::vector(b.clone()))])
                .unwrap();
            let o = r.output("solution");
            for (x, y) in o.f64("values").unwrap().iter().zip(dense(&a, &b)) {
                assert!((x - y).abs() < 1e-12, "{name}: {x} vs {y}");
            }
            let rep = r.output("report");
            assert_eq!(rep.meta()["converged"], true);
            assert!(rep.meta()["method"].as_str().unwrap().contains(name));
        }
    }

    #[test]
    fn an_indefinite_symmetric_matrix_falls_back_to_lu() {
        // Strongly coupled unknowns: a positive diagonal does not help.
        let mut a = matrix(12, true);
        (a[3][4], a[4][3]) = (9.0, 9.0);
        let b: Vec<f64> = (0..12).map(noise).collect();
        let answers = ["auto", "lu"].map(|method| {
            let mut m = Loaded::<Direct>::new(json!({ "method": method })).unwrap();
            m.run("setup", json!({}), vec![("matrix", csr(&a, true))])
                .unwrap();
            let r = m
                .run("solve", json!({}), vec![("rhs", Out::vector(b.clone()))])
                .unwrap();
            let rep = r.output("report");
            assert_eq!(rep.meta()["fell_back"], method == "auto");
            assert!(rep.meta()["method"].as_str().unwrap().contains("LU"));
            r.output("solution").f64("values").unwrap().to_vec()
        });
        assert_eq!(answers[0], answers[1]);
        // A diagonal entry that is not positive: no attempt.
        for d in [0.0, -6.0] {
            let mut a = matrix(12, true);
            a[3][3] = d;
            let mut m = Loaded::<Direct>::new(json!({})).unwrap();
            m.run("setup", json!({}), vec![("matrix", csr(&a, true))])
                .unwrap();
            let r = m
                .run("solve", json!({}), vec![("rhs", Out::vector(b.clone()))])
                .unwrap();
            let rep = r.output("report");
            assert_eq!(rep.meta()["fell_back"], false);
            assert!(rep.meta()["method"].as_str().unwrap().contains("LU"));
        }
        // Asked for by name, it is an error.
        let mut m = Loaded::<Direct>::new(json!({"method": "cholesky"})).unwrap();
        let e = m.run("setup", json!({}), vec![("matrix", csr(&a, true))]);
        assert_eq!(e.unwrap_err().code.as_str(), codes::LINALG_SINGULAR.0);
    }

    #[test]
    fn a_second_setup_with_new_values_is_used() {
        let mut m = Loaded::<Direct>::new(json!({"method": "lu"})).unwrap();
        for scale in [1.0, 2.0] {
            let a: Vec<Vec<f64>> = matrix(8, false)
                .iter()
                .map(|r| r.iter().map(|v| v * scale).collect())
                .collect();
            m.run("setup", json!({}), vec![("matrix", csr(&a, false))])
                .unwrap();
            let r = m
                .run("solve", json!({}), vec![("rhs", Out::vector(vec![1.0; 8]))])
                .unwrap();
            let want = dense(&a, &[1.0; 8]);
            assert!((r.output("solution").f64("values").unwrap()[3] - want[3]).abs() < 1e-12);
        }
    }

    #[test]
    fn a_singular_matrix_is_an_error_not_a_wrong_answer() {
        // The Laplacian with only Neumann ends.
        let n = 6;
        let a: Vec<Vec<f64>> = (0..n)
            .map(|i: usize| {
                (0..n)
                    .map(|j: usize| match i.abs_diff(j) {
                        0 if i == 0 || i == n - 1 => 1.0,
                        0 => 2.0,
                        1 => -1.0,
                        _ => 0.0,
                    })
                    .collect()
            })
            .collect();
        for method in ["auto", "lu", "cholesky"] {
            let mut m = Loaded::<Direct>::new(json!({ "method": method })).unwrap();
            let e = m
                .run("setup", json!({}), vec![("matrix", csr(&a, true))])
                .and_then(|_| m.run("solve", json!({}), vec![("rhs", Out::vector(vec![1.0; n]))]))
                .unwrap_err();
            assert_eq!(
                e.code.as_str(),
                codes::LINALG_SINGULAR.0,
                "{method}: {}",
                e.message
            );
        }
    }

    #[test]
    fn says_what_it_will_need() {
        let bytes = |set: Value, dim: u64, symmetric: bool| {
            let p = json!({"n": 100_000, "nnz": 2_000_000, "dim": dim, "symmetric": symmetric});
            let mut m = Loaded::<Direct>::new(set).unwrap();
            let r = m.run("estimate", p, vec![]).unwrap();
            r.json["estimate"]["bytes"].as_u64().unwrap()
        };
        let auto = json!({});
        let (flat, solid) = (bytes(auto.clone(), 2, true), bytes(auto.clone(), 3, true));
        assert!(flat > 16 * 2_000_000 && solid > 5 * flat, "{flat} {solid}");
        let lu = bytes(auto, 2, false);
        assert!(lu > 2 * flat, "{lu}");
        assert_eq!(bytes(json!({"method": "lu"}), 2, true), lu);
    }

    #[test]
    fn a_cancelled_call_ends() {
        let mut m = Loaded::<Direct>::new(json!({})).unwrap();
        let a = matrix(12, true);
        m.cancelled = true;
        let e = m.run("setup", json!({}), vec![("matrix", csr(&a, true))]);
        assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
        // The module goes on after it.
        m.cancelled = false;
        m.run("setup", json!({}), vec![("matrix", csr(&a, true))])
            .unwrap();
        m.cancelled = true;
        let e = m.run(
            "solve",
            json!({}),
            vec![("rhs", Out::vector(vec![1.0; 12]))],
        );
        assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
    }
}
