//! `fem.ref.cg_amg`: Krylov solvers. CG for symmetric positive definite
//! matrices, restarted GMRES for all others, with Jacobi, ILU(0) or
//! smoothed-aggregation multigrid as the preconditioner. `converged` in
//! the report always comes from the true residual.

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

#[path = "../../direct/src/csr.rs"]
mod csr;
mod precond;

use std::time::Instant;

use csr::Csr;
use fem_module_rt::{
    Cx, ErrorCode, ErrorObject, Module, Out, Reply, Res, Stop, bad_param, codes, fail,
};
use precond::{Near, Precond};
use serde_json::{Value, json};

#[derive(Clone, Debug)]
struct Settings {
    method: String,
    precond: String,
    rtol: f64,
    atol: f64,
    max_iterations: usize,
    restart: usize,
    strength: f64,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            method: "auto".into(),
            precond: "auto".into(),
            rtol: 1e-8,
            atol: 0.0,
            max_iterations: 1000,
            restart: 50,
            strength: 0.08,
        }
    }
}

/// The module.
#[derive(Debug, Default)]
pub struct CgAmg {
    set: Settings,
    ready: Option<Ready>,
}

/// What `setup` leaves for `solve`.
#[derive(Debug)]
struct Ready {
    a: Csr,
    cg: Option<Precond>,
    /// Made with the first solve for which CG fails, if `auto` chose CG.
    gmres: Option<Precond>,
    /// CG was no choice already in `setup`.
    fell_back: bool,
}

/// The preconditioner `name` for CG or GMRES.
fn precond(name: &str, cg: bool, a: &Csr, set: &Settings, cx: &Cx<'_>) -> Res<Precond> {
    match (name, cg) {
        ("amg", _) | ("auto", true) => Precond::amg(a, near(cx, a.n)?, set.strength, cx.stop()),
        ("ilu0", _) | ("auto", false) => Precond::ilu0(a, cx.stop()),
        ("jacobi", _) => Precond::jacobi(a),
        _ => Ok(Precond::None),
    }
}

/// The user stopped the call, which is no reason to try another method.
fn cancelled(e: &ErrorObject) -> bool {
    e.code.as_str() == codes::RUNTIME_CANCELLED.0
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// `b - A x`.
fn residual(a: &Csr, b: &[f64], x: &[f64]) -> Vec<f64> {
    let mut r = vec![0.0; b.len()];
    a.mul(x, &mut r);
    for (r, b) in r.iter_mut().zip(b) {
        *r = b - *r;
    }
    r
}

/// CG that gains nothing more counts as converged when the residual is this
/// small against the right-hand side: only round-off is left (D-152).
const FLOOR: f64 = 1e-6;

/// Preconditioned CG from `x`, until the residual norm is `goal`; gives
/// the residual norms, and whether it stopped because they fall no more.
fn cg(
    a: &Csr,
    m: &Precond,
    b: &[f64],
    x: &mut [f64],
    goal: f64,
    max: usize,
    stop: Stop<'_>,
) -> Res<(Vec<f64>, bool)> {
    let n = b.len();
    let mut flat = false;
    let mut history = vec![norm(&residual(a, b, x))];
    let (mut z, mut ap) = (vec![0.0; n], vec![0.0; n]);
    // The recurrence drifts from the true residual: start over from the
    // true one until it is small enough itself.
    while history[history.len() - 1] > goal && history.len() <= max {
        let mut r = residual(a, b, x);
        m.apply(&r, &mut z);
        let mut p = z.clone();
        let mut rz = dot(&r, &z);
        let before = history[history.len() - 1];
        while history.len() <= max {
            stop.check()?;
            a.mul(&p, &mut ap);
            let pap = dot(&p, &ap);
            if pap.is_nan() || pap <= 0.0 || rz <= 0.0 {
                return Err(fail(
                    codes::LINALG_BREAKDOWN,
                    format!("CG broke down (p.Ap = {pap:.3e}, r.z = {rz:.3e}): the matrix or the preconditioner is not positive definite"),
                )
                .with_detail("indefinite", pap < 0.0)
                .with_hint("use method = \"gmres\" with preconditioner = \"ilu0\", or fem.ref.direct"));
            }
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            history.push(norm(&r));
            if history[history.len() - 1] <= goal {
                break;
            }
            m.apply(&r, &mut z);
            let new = dot(&r, &z);
            let beta = new / rz;
            rz = new;
            for (p, z) in p.iter_mut().zip(&z) {
                *p = z + beta * *p;
            }
        }
        let truth = norm(&residual(a, b, x));
        *history.last_mut().expect("never empty") = truth;
        // No progress left at this precision.
        if truth > 0.5 * before {
            flat = history.len() <= max;
            break;
        }
    }
    Ok((history, flat))
}

/// GMRES with right preconditioning, restarted every `restart` steps.
#[allow(clippy::too_many_arguments)]
fn gmres(
    a: &Csr,
    m: &Precond,
    b: &[f64],
    x: &mut [f64],
    goal: f64,
    max: usize,
    restart: usize,
    stop: Stop<'_>,
) -> Res<Vec<f64>> {
    let n = b.len();
    let mut r = residual(a, b, x);
    let mut history = vec![norm(&r)];
    while history[history.len() - 1] > goal && history.len() <= max {
        let beta = history[history.len() - 1];
        let mut v = vec![r.iter().map(|r| r / beta).collect::<Vec<f64>>()];
        // Upper triangular columns, the rotations and the rotated rhs.
        let mut h: Vec<Vec<f64>> = Vec::new();
        let mut rot: Vec<(f64, f64)> = Vec::new();
        let mut g = vec![beta];
        let mut z = vec![0.0; n];
        while h.len() < restart && history.len() <= max {
            stop.check()?;
            let k = h.len();
            m.apply(&v[k], &mut z);
            let mut w = vec![0.0; n];
            a.mul(&z, &mut w);
            let size = norm(&w);
            let mut col = vec![0.0; k + 1];
            // Twice is enough.
            for _ in 0..2 {
                for (c, v) in col.iter_mut().zip(&v) {
                    let d = dot(&w, v);
                    *c += d;
                    for (w, v) in w.iter_mut().zip(v) {
                        *w -= d * v;
                    }
                }
            }
            let next = norm(&w);
            for (i, (c, s)) in rot.iter().enumerate() {
                let (p, q) = (col[i], col[i + 1]);
                col[i] = c * p + s * q;
                col[i + 1] = c * q - s * p;
            }
            let len = col[k].hypot(next);
            if len == 0.0 || !len.is_finite() {
                break;
            }
            let (c, s) = (col[k] / len, next / len);
            col[k] = len;
            rot.push((c, s));
            g.push(-s * g[k]);
            g[k] *= c;
            h.push(col);
            history.push(g[k + 1].abs());
            if history[history.len() - 1] <= goal || next <= 1e-14 * size {
                break;
            }
            v.push(w.iter().map(|w| w / next).collect());
        }
        let k = h.len();
        let mut y = vec![0.0; k];
        for i in (0..k).rev() {
            let s: f64 = (i + 1..k).map(|j| h[j][i] * y[j]).sum();
            y[i] = (g[i] - s) / h[i][i];
        }
        let mut d = vec![0.0; n];
        for (y, v) in y.iter().zip(&v) {
            for (d, v) in d.iter_mut().zip(v) {
                *d += y * v;
            }
        }
        m.apply(&d, &mut z);
        for (x, z) in x.iter_mut().zip(&z) {
            *x += z;
        }
        r = residual(a, b, x);
        let truth = norm(&r);
        if k > 0 {
            *history.last_mut().expect("never empty") = truth;
        }
        if k == 0 || truth.is_nan() || truth > 0.9999 * beta {
            break;
        }
    }
    Ok(history)
}

/// What the kernel says about the matrix (D-025), as far as it does.
fn near(cx: &Cx<'_>, n: usize) -> Res<Near> {
    let mut near = Near::constant(n);
    if let Some(o) = cx.input_opt("near_nullspace") {
        let v = o.f64("values")?;
        if n == 0 || v.is_empty() || v.len() % n != 0 {
            return Err(fail(
                codes::HOST_PORT_TYPE,
                format!("near_nullspace has {} values for {n} dofs", v.len()),
            ));
        }
        near = near.with_modes(v.len() / n, v);
    }
    if let Some(o) = cx.input_opt("field_split") {
        let get = |f: &Value, k: &str| f[k].as_u64().unwrap_or(1) as usize;
        let fields = o.meta()["fields"].as_array();
        let blocks: Vec<_> = fields
            .into_iter()
            .flatten()
            .map(|f| (get(f, "start"), get(f, "size"), get(f, "block_size")))
            .collect();
        near = near.with_blocks(&blocks);
    }
    Ok(near)
}

impl CgAmg {
    /// Bytes at the peak: the copy of the matrix, the preconditioner and the
    /// vectors. The numbers of AMG, its hierarchy while it is made, were
    /// measured on elasticity and Poisson problems of 10 to 330 thousand
    /// unknowns in 2D and 3D.
    fn estimate(&self, n: f64, nnz: f64, symmetric: bool) -> f64 {
        let s = &self.set;
        let cg = s.method == "cg" || (s.method == "auto" && symmetric);
        let vectors = if cg { 5.0 } else { s.restart as f64 + 5.0 };
        let with = match (s.precond.as_str(), cg) {
            ("amg", _) | ("auto", true) => 90.0 * nnz + 500.0 * n,
            ("ilu0", _) | ("auto", false) => 16.0 * nnz + 24.0 * n,
            _ => 8.0 * n,
        };
        16.0 * nnz + 8.0 * n * vectors + with
    }
}

impl Module for CgAmg {
    fn configure(&mut self, p: &Value) -> Res<()> {
        let mut s = Settings::default();
        let text = |key: &str, old: &mut String, all: &[&str]| -> Res<()> {
            if let Some(v) = p[key].as_str() {
                if !all.contains(&v) {
                    return Err(bad_param(key, format!("one of {}", all.join(", "))));
                }
                *old = v.into();
            }
            Ok(())
        };
        text("method", &mut s.method, &["auto", "cg", "gmres"])?;
        let all = ["auto", "amg", "ilu0", "jacobi", "none"];
        text("preconditioner", &mut s.precond, &all)?;
        s.rtol = p["rtol"].as_f64().unwrap_or(s.rtol);
        s.atol = p["atol"].as_f64().unwrap_or(s.atol);
        s.strength = p["strength"].as_f64().unwrap_or(s.strength);
        let count = |key: &str, d: usize| p[key].as_u64().map_or(d, |v| v.max(1) as usize);
        s.max_iterations = count("max_iterations", s.max_iterations);
        s.restart = count("restart", s.restart);
        self.set = s;
        Ok(())
    }

    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        match operation {
            "setup" => {
                self.ready = None;
                let a = Csr::read(cx.input("matrix")?)?;
                let (set, auto) = (&self.set, self.set.method == "auto");
                let make = |cg: bool| precond(&set.precond, cg, &a, set, cx);
                let (mut cg, mut gmres, mut fell_back) = (None, None, false);
                if set.method == "cg" || (auto && a.symmetric) {
                    match make(true) {
                        Ok(m) => cg = Some(m),
                        Err(e) if !auto || cancelled(&e) => return Err(e),
                        Err(e) => {
                            cx.info(&format!("GMRES in place of CG: {}", e.message));
                            fell_back = true;
                        }
                    }
                }
                if cg.is_none() {
                    gmres = Some(make(false)?);
                }
                self.ready = Some(Ready {
                    a,
                    cg,
                    gmres,
                    fell_back,
                });
                Ok(Reply::new())
            }
            "solve" => {
                let clock = Instant::now();
                let Ready {
                    a,
                    cg: with_cg,
                    gmres: with_gmres,
                    fell_back,
                } = self
                    .ready
                    .as_mut()
                    .ok_or_else(|| fail(codes::HOST_MODULE_ERROR, "solve before setup"))?;
                let b = cx.input("rhs")?.f64("values")?;
                let mut x = match cx.input_opt("x0") {
                    Some(x) => x.f64("values")?.to_vec(),
                    None => vec![0.0; a.n],
                };
                if b.len() != a.n || x.len() != a.n {
                    return Err(fail(
                        codes::HOST_PORT_TYPE,
                        format!(
                            "rhs has {} and x0 {} entries, the matrix {} rows",
                            b.len(),
                            x.len(),
                            a.n
                        ),
                    ));
                }
                let s = &self.set;
                let nb = norm(b);
                let goal = (s.rtol * nb).max(s.atol);
                let (max, auto) = (s.max_iterations, s.method == "auto");
                let mut fell_back = *fell_back;
                let negative = |r: usize| {
                    let mut row = a.indptr[r]..a.indptr[r + 1];
                    row.any(|k| a.indices[k] == r && a.data[k] < 0.0)
                };
                let mut indefinite = auto && a.symmetric && (0..a.n).any(negative);
                let mut done = None;
                let mut floor = None;
                if nb == 0.0 {
                    x.fill(0.0);
                    done = Some(vec![0.0]);
                } else if let Some(m) = with_cg {
                    let start = x.clone();
                    let why = match cg(a, m, b, &mut x, goal, max, cx.stop()) {
                        Ok((h, flat)) => {
                            let last = h[h.len() - 1];
                            if flat && last > goal && last <= FLOOR * nb {
                                floor = Some(last / nb);
                            }
                            let n = h.len() - 1;
                            if !auto || last <= goal || floor.is_some() {
                                done = Some(h);
                            }
                            format!("no convergence in {n} iterations")
                        }
                        Err(e) if !auto || cancelled(&e) => return Err(e),
                        Err(e) => {
                            // p.Ap < 0 for one p proves it.
                            indefinite = e.details.get("indefinite") == Some(&json!(true));
                            e.message
                        }
                    };
                    // Every solve tries CG again, so that a resumed run does
                    // the same as one without a break.
                    if done.is_none() {
                        cx.info(&format!("GMRES in place of CG: {why}"));
                        x = start;
                        fell_back = true;
                    }
                }
                let by_cg = with_cg.is_some() && done.is_some();
                let history = match done {
                    Some(h) => h,
                    None => {
                        if with_gmres.is_none() {
                            *with_gmres = Some(precond(&s.precond, false, a, s, cx)?);
                        }
                        let m = with_gmres.as_ref().expect("just made");
                        gmres(a, m, b, &mut x, goal, max, s.restart, cx.stop())?
                    }
                };
                let last = history[history.len() - 1];
                let (method, m) = match by_cg {
                    true => ("CG".to_string(), with_cg.as_ref()),
                    false => (format!("GMRES({})", s.restart), with_gmres.as_ref()),
                };
                let name = m.map_or_else(String::new, Precond::name);
                let scale = if nb == 0.0 { 1.0 } else { nb };
                let report = Out::new(
                    "LinalgReport",
                    json!({
                        "converged": last <= goal || floor.is_some(),
                        "iterations": history.len() - 1,
                        "wall_time_s": clock.elapsed().as_secs_f64(),
                        "method": format!("{method}, {name}"),
                        "fell_back": fell_back,
                        "not_positive_definite": indefinite,
                    }),
                )
                .f64(
                    "residual_history",
                    &[history.len()],
                    Some("1"),
                    history.iter().map(|r| r / scale).collect(),
                );
                let mut reply = Reply::new()
                    .output("solution", Out::vector(x))
                    .output("report", report);
                if let Some(f) = floor {
                    let m = format!(
                        "CG stopped at a relative residual of {f:.1e}, where round-off keeps it; rtol = {:e} was asked for. The solution is as exact as this matrix allows; rtol = {:.0e} asks for no more than that",
                        s.rtol,
                        10.0 * f
                    );
                    reply = reply.warning(ErrorCode("fem.ref.cg_amg.round_off"), m);
                }
                Ok(reply)
            }
            "estimate" => {
                let get = |k: &str| cx.param(k).as_f64().unwrap_or(0.0);
                let bytes = self.estimate(get("n"), get("nnz"), cx.param("symmetric") == true);
                Ok(Reply::new().value("estimate", json!({"bytes": bytes as u64})))
            }
            _ => Err(fem_module_rt::no_operation(operation)),
        }
    }
}

fem_module_rt::export_module!(CgAmg);

#[cfg(test)]
mod tests {
    use super::*;
    use fem_module_rt::testing::{Answer, Loaded};

    /// Five-point `-eps_x u_xx - eps_y u_yy + wind u_x` on an n x n grid.
    fn grid(n: usize, eps: [f64; 2], wind: f64) -> Csr {
        let mut a = Csr {
            n: n * n,
            indptr: vec![0],
            symmetric: wind == 0.0,
            ..Csr::default()
        };
        for j in 0..n {
            for i in 0..n {
                let mut put = |i: usize, j: usize, v: f64| {
                    if i < n && j < n {
                        a.indices.push(j * n + i);
                        a.data.push(v);
                    }
                };
                put(i, j.wrapping_sub(1), -eps[1]);
                put(i.wrapping_sub(1), j, -eps[0] - wind);
                put(i, j, 2.0 * (eps[0] + eps[1]) + wind);
                put(i + 1, j, -eps[0]);
                put(i, j + 1, -eps[1]);
                a.indptr.push(a.indices.len());
            }
        }
        a
    }

    fn port(a: &Csr) -> Out {
        Out::new(
            "CsrMatrix",
            json!({"shape": [a.n, a.n], "symmetric": a.symmetric}),
        )
        .i64(
            "indptr",
            &[a.n + 1],
            a.indptr.iter().map(|&v| v as i64).collect(),
        )
        .i32(
            "indices",
            &[a.indices.len()],
            a.indices.iter().map(|&v| v as i32).collect(),
        )
        .f64("data", &[a.data.len()], Some("1"), a.data.clone())
    }

    fn solve(a: &Csr, params: Value) -> Res<Answer> {
        let mut m = Loaded::<CgAmg>::new(params).unwrap();
        m.run("setup", json!({}), vec![("matrix", port(a))])?;
        let b: Vec<f64> = (0..a.n).map(|i| ((i * 37) % 11) as f64 - 4.0).collect();
        let r = m.run("solve", json!({}), vec![("rhs", Out::vector(b.clone()))])?;
        // The flag is honest: checked against the residual.
        let x = r.output("solution").f64("values").unwrap().to_vec();
        let rel = norm(&residual(a, &b, &x)) / norm(&b);
        let rep = r.output("report");
        assert_eq!(rep.meta()["converged"], rel <= 1e-8, "{rel:.2e}");
        Ok(r)
    }

    /// Bilinear quads in plane strain on an `n x n` grid, the left side
    /// held; and its rigid-body modes.
    fn elastic(n: usize) -> (Csr, Out, Out) {
        let (nn, g) = (n + 1, 0.5 / 3f64.sqrt());
        let size = 2 * nn * nn;
        let mut rows = vec![std::collections::BTreeMap::new(); size];
        for e in 0..n * n {
            let (i, j) = (e % n, e / n);
            let node = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)].map(|(i, j)| j * nn + i);
            for q in 0..4 {
                let (x, y) = (
                    0.5 + if q % 2 == 0 { -g } else { g },
                    0.5 + if q < 2 { -g } else { g },
                );
                let d = [[y - 1.0, x - 1.0], [1.0 - y, -x], [-y, 1.0 - x], [y, x]];
                for (r, s, a, b) in (0..64).map(|k| (k / 16, k / 4 % 4, k / 2 % 2, k % 2)) {
                    let same = f64::from(a == b) * (d[r][0] * d[s][0] + d[r][1] * d[s][1]);
                    let v = d[r][b] * d[s][a] + same + d[r][a] * d[s][b];
                    let (row, col) = (2 * node[r] + a, 2 * node[s] + b);
                    let held = |k: usize| k / 2 % nn == 0;
                    if !held(row) && !held(col) {
                        *rows[row].entry(col).or_insert(0.0) += 0.25 * v;
                    } else if row == col {
                        rows[row].insert(col, 1.0);
                    }
                }
            }
        }
        let mut a = Csr {
            n: size,
            indptr: vec![0],
            symmetric: true,
            ..Csr::default()
        };
        for r in rows {
            a.indices.extend(r.keys());
            a.data.extend(r.values());
            a.indptr.push(a.indices.len());
        }
        let modes = (0..size).flat_map(|d| {
            let (x, y) = ((d / 2 % nn) as f64, (d / 2 / nn) as f64);
            let turn = if d % 2 == 0 { -y } else { x };
            [
                f64::from(d % 2 == 0),
                f64::from(d % 2 == 1),
                turn / n as f64,
            ]
        });
        let modes =
            Out::new("Array", json!({})).f64("values", &[size, 3], Some("1"), modes.collect());
        let field = json!({"field": "u", "start": 0, "size": size, "block_size": 2});
        let split = Out::new("FieldSplit", json!({ "fields": [field] }));
        (a, modes, split)
    }

    #[test]
    fn rigid_body_modes_make_elasticity_cheaper() {
        let run = |n: usize, told: bool| {
            let (a, modes, split) = elastic(n);
            let mut m = Loaded::<CgAmg>::new(json!({})).unwrap();
            let mut ports = vec![("matrix", port(&a))];
            if told {
                ports.extend([("near_nullspace", modes), ("field_split", split)]);
            }
            m.run("setup", json!({}), ports).unwrap();
            let b = (0..a.n).map(|i| f64::from(i % 2 == 1)).collect();
            iterations(
                &m.run("solve", json!({}), vec![("rhs", Out::vector(b))])
                    .unwrap(),
            )
        };
        let told: Vec<u64> = [16, 32, 64].iter().map(|&n| run(n, true)).collect();
        let plain: Vec<u64> = [16, 32, 64].iter().map(|&n| run(n, false)).collect();
        assert!(
            told.iter().zip(&plain).all(|(t, p)| t < p),
            "{told:?} {plain:?}"
        );
        assert!(told[2] <= told[0] + 6, "{told:?}");
        assert!(3 * told[2] < 2 * plain[2], "{told:?} {plain:?}");
    }

    #[test]
    fn cg_at_round_off_has_converged() {
        // More than 20 thousand unknowns, and a tolerance that 16 digits
        // cannot reach.
        for (rtol, floor) in [(None, false), (Some(1e-16), true)] {
            let (a, modes, split) = elastic(100);
            assert!(a.n > 20_000);
            let b: Vec<f64> = (0..a.n).map(|i| f64::from(i % 2 == 1)).collect();
            let p = rtol.map_or(json!({}), |r| json!({ "rtol": r }));
            let mut m = Loaded::<CgAmg>::new(p).unwrap();
            let ports = vec![
                ("matrix", port(&a)),
                ("near_nullspace", modes),
                ("field_split", split),
            ];
            m.run("setup", json!({}), ports).unwrap();
            let rhs = vec![("rhs", Out::vector(b.clone()))];
            let r = m.run("solve", json!({}), rhs).unwrap();
            assert!(iterations(&r) < 200);
            let rep = r.output("report");
            let method = rep.meta()["method"].as_str().unwrap();
            assert!(
                method.starts_with("CG, smoothed-aggregation AMG"),
                "{method}"
            );
            let x = r.output("solution").f64("values").unwrap().to_vec();
            let rel = norm(&residual(&a, &b, &x)) / norm(&b);
            assert!(rel < 1e-7, "{rel:.2e}");
            let warned = r.json["warnings"][0]["code"] == "fem.ref.cg_amg.round_off";
            assert_eq!(warned, floor);
        }
    }

    #[test]
    fn says_what_it_will_need() {
        let bytes = |set: Value, symmetric: bool| {
            let p = json!({"n": 100_000, "nnz": 2_000_000, "dim": 2, "symmetric": symmetric});
            let mut m = Loaded::<CgAmg>::new(set).unwrap();
            let r = m.run("estimate", p, vec![]).unwrap();
            r.json["estimate"]["bytes"].as_f64().unwrap()
        };
        let (amg, ilu) = (bytes(json!({}), true), bytes(json!({}), false));
        // At least the matrix it copies.
        assert!(
            amg > 5.0 * 16.0 * 2e6 && ilu > 2.0 * 16.0 * 2e6,
            "{amg} {ilu}"
        );
        let plain = bytes(json!({"preconditioner": "none"}), true);
        assert!(plain < ilu, "{plain} {ilu}");
    }

    fn iterations(r: &Answer) -> u64 {
        let rep = r.output("report");
        assert_eq!(rep.meta()["converged"], true, "{}", rep.meta());
        rep.meta()["iterations"].as_u64().unwrap()
    }

    #[test]
    fn multigrid_iterations_do_not_grow_with_the_grid() {
        let its: Vec<u64> = [16, 32, 64, 128]
            .iter()
            .map(|&n| iterations(&solve(&grid(n, [1.0, 1.0], 0.0), json!({})).unwrap()))
            .collect();
        assert!(its.iter().all(|i| *i <= 20), "{its:?}");
        let p = json!({"preconditioner": "jacobi"});
        let plain = iterations(&solve(&grid(128, [1.0, 1.0], 0.0), p).unwrap());
        assert!(plain > 5 * its[3], "Jacobi {plain}, AMG {its:?}");
    }

    #[test]
    fn multigrid_copes_with_anisotropy_and_fixed_rows() {
        let mut a = grid(40, [1.0, 1e-2], 0.0);
        // Rows a Dirichlet condition reduced to the identity.
        for r in (0..a.n).step_by(7) {
            for k in 0..a.indices.len() {
                let row = a.indptr[r]..a.indptr[r + 1];
                if row.contains(&k) || a.indices[k] == r {
                    let same = row.contains(&k) && a.indices[k] == r;
                    a.data[k] = f64::from(same);
                }
            }
        }
        assert!(iterations(&solve(&a, json!({})).unwrap()) <= 25);
    }

    #[test]
    fn every_method_and_preconditioner_solves() {
        let spd = grid(20, [1.0, 1.0], 0.0);
        let wind = grid(20, [1.0, 1.0], 3.0);
        for p in ["amg", "ilu0", "jacobi", "none"] {
            for m in ["cg", "gmres"] {
                let set = json!({"method": m, "preconditioner": p, "rtol": 1e-10});
                iterations(&solve(&spd, set).unwrap());
            }
            if p != "amg" {
                iterations(&solve(&wind, json!({ "preconditioner": p })).unwrap());
            }
        }
        let auto = solve(&wind, json!({})).unwrap();
        let auto = auto.output("report");
        assert_eq!(auto.meta()["method"], "GMRES(50), ILU(0)");
    }

    #[test]
    fn says_so_when_it_does_not_converge() {
        let a = grid(40, [1.0, 1.0], 0.0);
        for m in ["cg", "gmres"] {
            let p = json!({"method": m, "preconditioner": "none", "max_iterations": 5});
            let r = solve(&a, p).unwrap();
            assert_eq!(r.output("report").meta()["converged"], false);
            assert_eq!(r.output("report").meta()["iterations"], 5);
        }
    }

    #[test]
    fn an_indefinite_matrix_breaks_cg_with_a_hint() {
        let mut a = grid(5, [1.0, 1.0], 0.0);
        for r in 0..a.n {
            for k in a.indptr[r]..a.indptr[r + 1] {
                if a.indices[k] == r {
                    a.data[k] = -1.25;
                }
            }
        }
        let p = json!({"method": "cg", "preconditioner": "none"});
        let e = solve(&a, p).unwrap_err();
        assert_eq!(e.code.as_str(), codes::LINALG_BREAKDOWN.0);

        // `auto` goes on with GMRES, for the same answer.
        for precond in ["jacobi", "none"] {
            let run = |method: &str| {
                solve(&a, json!({"method": method, "preconditioner": precond})).unwrap()
            };
            let (auto, gmres) = (run("auto"), run("gmres"));
            iterations(&auto);
            let (r, g) = (auto.output("report"), gmres.output("report"));
            assert_eq!(r.meta()["method"], g.meta()["method"]);
            assert_eq!(r.meta()["fell_back"], true);
            assert_eq!(g.meta()["fell_back"], false);
            let x = |a: &Answer| a.output("solution").f64("values").unwrap().to_vec();
            assert_eq!(x(&auto), x(&gmres));
        }
    }

    #[test]
    fn a_cancelled_call_ends() {
        for (wind, method) in [(0.0, "cg"), (1.0, "gmres")] {
            let a = grid(32, [1.0, 1.0], wind);
            let mut m = Loaded::<CgAmg>::new(json!({ "method": method })).unwrap();
            m.cancelled = true;
            let e = m.run("setup", json!({}), vec![("matrix", port(&a))]);
            assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
            m.cancelled = false;
            m.run("setup", json!({}), vec![("matrix", port(&a))])
                .unwrap();
            m.cancelled = true;
            let b = Out::vector(vec![1.0; a.n]);
            let e = m.run("solve", json!({}), vec![("rhs", b)]);
            assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
        }
    }
}
