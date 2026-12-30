//! A small module for the tests of fem-host, fem-plan and fem-cli. It is
//! not a reference module (those are M4): it exists to exercise the
//! protocol. One binary plays every test role; the manifest picks the
//! operations it is asked for.
//!
//! Usage: `fem-host-test-module t1` (socket on fd 3) or
//! `fem-host-test-module t0 <call folder>` (T0 files).
//!
//! Operations (`params.operation` of `run`):
//! - `generate` (mesher): unit square of `nx` x `ny` quads, boundary
//!   facets tagged left, right, bottom, top;
//! - `setup`, `solve` (linalg): dense LU with partial pivoting;
//! - `scale`: `y = 2 x + 1`;
//! - `describe`, `tabulate` (element): Q1 on the quad;
//! - `ask`: calls `params.method` with `params.args` and returns the answer;
//! - `batch`: sends `params.batch` and returns the reply;
//! - `chain` / `ext.*.next`: calls `params.next` (if any) with the rest of
//!   the chain;
//! - `ext.*.double`: `y = 2 x`; `ext.*.square.eval`: squares `args[0]`;
//!   `ext.*.past`: a time operator, the integral of `exp(-c (t - s)) u(s)`;
//! - `leak`: takes a lease on its input and returns without releasing it;
//! - `crash_with_lease`: takes a lease and exits with code 3;
//! - `test.heard`: a hook of the kind event that only tests have; appends
//!   what it got to the file `to`;
//! - `tamper`: writes into its input `x` and returns.
//!
//! `support/pipeline.rs` has the operations of the other module types.

#![allow(unsafe_code)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::Write;
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fem_pxf::{DType, PxfBuilder, PxfObject};
use fem_shm::{Allocator, NoopHook, Segment, ShareHandle};
use fem_transport::frame::{self, MAX_FRAME};
use fem_transport::{Id, Message, RpcError, fdpass};
use serde_json::{Value, json};

#[path = "support/formulation.rs"]
mod formulation;
#[path = "support/pipeline.rs"]
mod pipeline;
#[path = "support/services.rs"]
mod services;

type Res<T> = Result<T, RpcError>;

fn fail(msg: impl Into<String>) -> RpcError {
    RpcError {
        code: -32000,
        message: msg.into(),
        data: None,
    }
}

fn heap() -> Allocator {
    Allocator::new(Arc::new(NoopHook))
}

// ------------------------------------------------------------ objects

fn vector(a: &Allocator, v: &[f64]) -> PxfObject {
    let mut b = PxfBuilder::of::<fem_pxf::types::Vector>(a, json!({}));
    let s = b
        .array("values", DType::F64, &[v.len()], Some(fem_units::Unit::ONE))
        .unwrap();
    b.fill_from(s, v).unwrap();
    b.finish().unwrap()
}

fn values(o: &PxfObject, path: &str) -> Vec<f64> {
    o.array(path).and_then(|a| a.to_vec()).unwrap_or_default()
}

fn report(a: &Allocator) -> PxfObject {
    let b = PxfBuilder::of::<fem_pxf::types::LinalgReport>(
        a,
        json!({"converged": true, "iterations": 1, "method": "dense LU (test module)"}),
    );
    b.finish().unwrap()
}

fn square_mesh(a: &Allocator, nx: usize, ny: usize) -> PxfObject {
    mesh_that_says(a, nx, ny, false)
}

/// The same mesh; its header says whether it has hanging faces.
fn mesh_that_says(a: &Allocator, nx: usize, ny: usize, hanging: bool) -> PxfObject {
    let meta = json!({
        "dim": 2, "gdim": 2, "node_ordering": "pxf-1",
        "cell_blocks": [{"cell_type": "quad", "order": 1}],
        "facet_blocks": [{"cell_type": "line"}], "hanging_faces": hanging,
        "tag_names": {"1": "left", "2": "right", "3": "bottom", "4": "top"},
    });
    let id = |i: usize, j: usize| (j * (nx + 1) + i) as i32;
    let mut pts = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx {
            pts.extend_from_slice(&[i as f64 / nx as f64, j as f64 / ny as f64, 0.0]);
        }
    }
    let mut conn = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            // pxf-1 quad order: (0,0), (1,0), (0,1), (1,1).
            conn.extend_from_slice(&[id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j + 1)]);
        }
    }
    let (mut fc, mut ft) = (Vec::new(), Vec::new());
    for j in 0..ny {
        fc.extend_from_slice(&[id(0, j), id(0, j + 1)]);
        ft.push(1);
        fc.extend_from_slice(&[id(nx, j), id(nx, j + 1)]);
        ft.push(2);
    }
    for i in 0..nx {
        fc.extend_from_slice(&[id(i, 0), id(i + 1, 0)]);
        ft.push(3);
        fc.extend_from_slice(&[id(i, ny), id(i + 1, ny)]);
        ft.push(4);
    }
    let mut b = PxfBuilder::of::<fem_pxf::types::Mesh>(a, meta);
    let p = b
        .array(
            "points",
            DType::F64,
            &[pts.len() / 3, 3],
            Some("m".parse().unwrap()),
        )
        .unwrap();
    let c = b
        .array("blocks/0/connectivity", DType::I32, &[nx * ny, 4], None)
        .unwrap();
    let t = b
        .array("blocks/0/cell_tags", DType::I32, &[nx * ny], None)
        .unwrap();
    let f = b
        .array("facets/0/connectivity", DType::I32, &[ft.len(), 2], None)
        .unwrap();
    let g = b
        .array("facets/0/tags", DType::I32, &[ft.len()], None)
        .unwrap();
    b.fill_from(p, &pts).unwrap();
    b.fill_from(c, &conn).unwrap();
    b.fill_from(t, &vec![0i32; nx * ny]).unwrap();
    b.fill_from(f, &fc).unwrap();
    b.fill_from(g, &ft).unwrap();
    b.finish().unwrap()
}

fn element_spec(a: &Allocator) -> PxfObject {
    let mut b = PxfBuilder::of::<fem_pxf::types::ElementSpec>(
        a,
        json!({"family": "P", "order": 1, "cell_type": "quad", "value_shape": [],
               "dofs_per_entity": {"vertex": 1, "edge": 0, "face": 0, "cell": 0},
               "continuity": "H1", "mapping": "identity"}),
    );
    let s = b
        .array(
            "ref_dof_points",
            DType::F64,
            &[4, 2],
            Some(fem_units::Unit::ONE),
        )
        .unwrap();
    b.fill_from(s, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        .unwrap();
    b.finish().unwrap()
}

fn q1_table(a: &Allocator, pts: &[Vec<f64>]) -> PxfObject {
    let (mut v, mut d) = (Vec::new(), Vec::new());
    for p in pts {
        let (x, y) = (p[0], p[1]);
        v.extend_from_slice(&[(1. - x) * (1. - y), x * (1. - y), (1. - x) * y, x * y]);
        d.extend_from_slice(&[-(1. - y), -(1. - x), 1. - y, -x, -y, 1. - x, y, x]);
    }
    let mut b = PxfBuilder::of::<fem_pxf::types::BasisTable>(a, json!({"element_id": "test.q1"}));
    let s = b
        .array(
            "values",
            DType::F64,
            &[pts.len(), 4],
            Some(fem_units::Unit::ONE),
        )
        .unwrap();
    let t = b
        .array(
            "derivs",
            DType::F64,
            &[pts.len(), 4, 2],
            Some(fem_units::Unit::ONE),
        )
        .unwrap();
    b.fill_from(s, &v).unwrap();
    b.fill_from(t, &d).unwrap();
    b.finish().unwrap()
}

/// Dense solve with partial pivoting.
fn lu_solve(n: usize, mut a: Vec<f64>, mut b: Vec<f64>) -> Res<Vec<f64>> {
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))
            .unwrap();
        if a[p * n + k] == 0.0 {
            return Err(fail("singular matrix"));
        }
        if p != k {
            for c in 0..n {
                a.swap(k * n + c, p * n + c);
            }
            b.swap(k, p);
        }
        for i in k + 1..n {
            let f = a[i * n + k] / a[k * n + k];
            if f != 0.0 {
                for c in k..n {
                    a[i * n + c] -= f * a[k * n + c];
                }
                b[i] -= f * b[k];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in i + 1..n {
            s -= a[i * n + c] * x[c];
        }
        x[i] = s / a[i * n + i];
    }
    Ok(x)
}

fn dense(m: &PxfObject) -> (usize, Vec<f64>) {
    let n = m.meta()["shape"][0].as_u64().unwrap_or(0) as usize;
    let ip: Vec<i64> = m.array("indptr").unwrap().to_vec().unwrap();
    let ix: Vec<i32> = m.array("indices").unwrap().to_vec().unwrap();
    let d: Vec<f64> = m.array("data").unwrap().to_vec().unwrap();
    let mut a = vec![0.0; n * n];
    for r in 0..n {
        for k in ip[r] as usize..ip[r + 1] as usize {
            a[r * n + ix[k] as usize] += d[k];
        }
    }
    (n, a)
}

// ------------------------------------------------------------ the roles

/// What the operations need from their tier.
trait Env {
    fn service(&mut self, method: &str, params: Value) -> Res<Value>;
    /// An object as an argument for a service.
    fn object(&mut self, o: &PxfObject) -> Res<Value>;
    /// The segment name of an input, for leases.
    fn input_segment(&self, port: &str) -> Option<String>;
    fn tamper(&mut self, port: &str) -> Res<()>;
    fn state_dir(&self) -> Option<PathBuf>;
}

struct State {
    matrix: Option<(usize, Vec<f64>)>,
    /// The time step also uses the less common services.
    more_services: bool,
    /// Steps are this part of what was asked for.
    shrink: f64,
    /// The id it runs as.
    module: String,
    /// The slot's params.
    config: Value,
    memory: pipeline::Memory,
}

fn run(
    env: &mut dyn Env,
    st: &mut State,
    params: &Value,
    inputs: &BTreeMap<String, PxfObject>,
) -> Res<(Value, Vec<(String, PxfObject)>)> {
    let op = params["operation"].as_str().unwrap_or_default().to_string();
    let a = heap();
    let mut with = params.clone();
    with["config"] = st.config.clone();
    // Some of the slot's params come from another module.
    if let Some(name) = st.config["ask"].as_str() {
        let more = env.service(name, json!({}))?;
        for (k, v) in more["params"].as_object().into_iter().flatten() {
            with["config"][k] = v.clone();
        }
    }
    let call = pipeline::Call {
        module: &st.module,
        op: &op,
        params: &with,
        inputs,
    };
    if let Some(done) = pipeline::run(&a, &mut st.memory, &call) {
        for (t, u) in std::mem::take(&mut st.memory.emit) {
            let u = env.object(&u)?;
            env.service("core.output.emit", json!({"t": t, "u": u}))?;
        }
        return done;
    }
    let input = |p: &str| inputs.get(p).ok_or_else(|| fail(format!("no input {p}")));
    let last = op.rsplit('.').next().unwrap_or_default().to_string();
    Ok(match (op.as_str(), last.as_str()) {
        ("generate", _) => {
            let nx = params["geometry"]["nx"]
                .as_u64()
                .or(params["nx"].as_u64())
                .unwrap_or(2) as usize;
            let ny = params["geometry"]["ny"]
                .as_u64()
                .or(params["ny"].as_u64())
                .unwrap_or(2) as usize;
            (json!({}), vec![("mesh".into(), square_mesh(&a, nx, ny))])
        }
        ("setup", _) => {
            let m = dense(input("matrix")?);
            if let Some(d) = env.state_dir() {
                std::fs::write(
                    d.join("matrix.json"),
                    json!({"n": m.0, "a": m.1}).to_string(),
                )
                .map_err(|e| fail(e.to_string()))?;
            }
            st.matrix = Some(m);
            (json!({}), vec![])
        }
        ("solve", _) => {
            let (n, m) = match (&st.matrix, env.state_dir()) {
                (Some(m), _) => m.clone(),
                (None, Some(d)) => {
                    let v: Value = serde_json::from_slice(
                        &std::fs::read(d.join("matrix.json")).map_err(|e| fail(e.to_string()))?,
                    )
                    .map_err(|e| fail(e.to_string()))?;
                    let a: Vec<f64> = serde_json::from_value(v["a"].clone()).unwrap();
                    (v["n"].as_u64().unwrap() as usize, a)
                }
                _ => return Err(fail("solve before setup")),
            };
            let mut x = lu_solve(n, m, values(input("rhs")?, "values"))?;
            // A solver that is wrong, on purpose.
            if let Some(f) = st.config["times"].as_f64() {
                x.iter_mut().for_each(|x| *x *= f);
            }
            if st.config["nan"] == true {
                x[n / 2] = f64::NAN;
            }
            (
                json!({}),
                vec![
                    ("solution".into(), vector(&a, &x)),
                    ("report".into(), report(&a)),
                ],
            )
        }
        // A backward Euler time integrator built only from core services
        // (one batch per step), for fem-plan's time-loop tests.
        ("init", _) => {
            let system = input("system")?.meta();
            st.memory.densities = system["densities"].as_array().cloned().unwrap_or_default();
            (json!({}), vec![])
        }
        ("step", _) if !st.memory.densities.is_empty() => {
            let c: Vec<f64> = serde_json::from_value(st.config["c"].clone()).unwrap_or_default();
            let c = env.object(&vector(&a, &c))?;
            let mut batch = pipeline::distributed_step(&st.memory.densities, &c)?;
            substitute(&mut batch, params);
            let ans = env.service("batch", batch)?;
            let last = ans["results"].as_array().and_then(|l| l.last()).cloned();
            let last = last.unwrap_or_default();
            if last["status"] != "ok" {
                return Err(fail(format!("step batch failed: {ans}")));
            }
            let res = json!({
                "outputs": {"state_new": {"ref": last["result"]["ref"]}},
                "result": {"status": "accepted", "dt_next": 1.0},
            });
            (res, vec![])
        }
        // Backward Euler with the kernel's Newton loop.
        ("step", _) if st.config["newton"] == true => {
            let (t, dt) = (
                params["t"].as_f64().unwrap(),
                params["dt"].as_f64().unwrap(),
            );
            let r = |id: &str| json!({"$ref": id});
            let mut batch = json!({"requests": [
                {"id": "m", "method": "core.assemble.action",
                 "params": {"op": "M", "x": "$input:state", "scale": -1.0 / dt}},
                {"id": "u1", "method": "core.nonlinear.solve", "keep": true,
                 "params": {"u": "$input:state", "t": t + dt, "terms": [[1.0 / dt, "M"]], "b": r("m")}}
            ]});
            if st.config["terms"] == false {
                let l = batch["requests"][1]["params"].as_object_mut();
                l.expect("params").retain(|k, _| k != "terms" && k != "b");
            }
            substitute(&mut batch, params);
            let ans = env.service("batch", batch)?;
            let last = &ans["results"][1];
            if last["status"] != "ok" {
                return Err(fail(format!("step batch failed: {ans}")));
            }
            let res = json!({
                "outputs": {"state_new": {"ref": last["result"]["ref"]}},
                "result": {"status": "accepted", "dt_next": dt},
            });
            (res, vec![])
        }
        ("step", _) => {
            let t = params["t"].as_f64().unwrap_or(0.0);
            let t_end = params["t_end"].as_f64().unwrap_or(f64::INFINITY);
            let want = params["dt"].as_f64().unwrap_or(0.0);
            let dt = (want * st.shrink).min(t_end - t);
            let t1 = t + dt;
            let checks = st.config["check_services"] == true && t == 0.0;
            if checks {
                services::check(env, params, values(input("state")?, "values").len())?;
            }
            let r = |id: &str| json!({"$ref": id});
            let mut batch = json!({"requests": [
                {"id": "x0", "method": "core.constraints.apply", "params": {"x": "$input:state", "t": t1}},
                {"id": "r1", "method": "core.assemble.combination",
                 "params": {"terms": [[1.0, "M"], [dt, "K"]], "mode": "action", "x": r("x0")}},
                {"id": "r2", "method": "core.assemble.action", "params": {"op": "M", "x": "$input:state"}},
                {"id": "f", "method": "core.assemble.force", "params": {"t": t1, "u": r("x0")}},
                {"id": "res", "method": "core.vector.combine",
                 "params": {"terms": [[-1.0, r("r1")], [1.0, r("r2")], [dt, r("f")]]}},
                {"id": "a", "method": "core.assemble.combination", "params": {"terms": [[1.0, "M"], [dt, "K"]]}},
                {"id": "d", "method": "core.linalg.solve", "params": {"a": r("a"), "b": r("res")}},
                {"id": "x", "method": "core.vector.combine", "params": {"terms": [[1.0, r("x0")], [1.0, r("d")]]}},
                {"id": "u1", "method": "core.constraints.apply", "params": {"x": r("x"), "t": t1}, "keep": true}
            ]});
            if st.config["jacobian"] == true {
                // Everything but M is in the rhs, linear in u with F(0) = 0.
                let l = batch["requests"].as_array_mut().expect("a list");
                l[1] = json!({"id": "r1", "method": "core.assemble.action",
                    "params": {"op": "M", "x": r("x0")}});
                l[3] = json!({"id": "f", "method": "core.assemble.jacobian",
                    "params": {"mode": "action", "t": t1, "u": r("x0"), "v": r("x0")}});
                // On the left side, unlike the load.
                l[4]["params"]["terms"][2] = json!([-dt, r("f")]);
                l[5]["params"]["terms"] = json!([[1.0, "M"], [dt, r("j")]]);
                l.insert(
                    5,
                    json!({"id": "j", "method": "core.assemble.jacobian",
                    "params": {"t": t1, "u": r("x0")}}),
                );
            }
            if st.more_services {
                // The same step, with M u from the text of its term.
                let l = batch["requests"].as_array_mut().expect("a list");
                l[2] = json!({"id": "r2", "method": "core.assemble.term",
                    "params": {"term": "w*v*dx", "out": "vector", "coefficients": {"w": "$input:state"}}});
                let emit = json!({"id": "e", "method": "core.output.emit", "params": {"t": t1, "u": "$input:state"}});
                l.insert(0, emit);
                let y = env.service(
                    "core.form.eval",
                    json!({"expr": "kappa + 2*a^2", "of": "a", "at": [1.0, 3.0]}),
                )?;
                if y["values"] != json!([3.0, 19.0]) {
                    return Err(fail(format!("core.form.eval gave {y}")));
                }
            }
            substitute(&mut batch, params);
            let ans = env.service("batch", batch)?;
            let last = ans["results"]
                .as_array()
                .and_then(|l| l.last())
                .cloned()
                .unwrap_or(Value::Null);
            if last["status"] != "ok" {
                return Err(fail(format!("step batch failed: {ans}")));
            }
            let mut res = json!({
                "outputs": {"state_new": {"ref": last["result"]["ref"]}},
                "result": {"status": "accepted", "dt_next": want},
            });
            if dt < want {
                res["result"]["dt_taken"] = json!(dt);
            }
            if checks {
                res["warnings"] = json!([{"code": "test.note", "message": "only a note"}]);
                res["metrics"] = json!({"wall_time_s": 0.25});
            }
            (res, vec![])
        }
        ("scale", _) => {
            let y: Vec<f64> = values(input("x")?, "values")
                .iter()
                .map(|x| 2.0 * x + 1.0)
                .collect();
            (json!({}), vec![("y".into(), vector(&a, &y))])
        }
        ("describe", _) => (json!({}), vec![("spec".into(), element_spec(&a))]),
        ("tabulate", _) => {
            let pts: Vec<Vec<f64>> = values(input("points")?, "values")
                .chunks_exact(2)
                .map(<[f64]>::to_vec)
                .collect();
            (json!({}), vec![("table".into(), q1_table(&a, &pts))])
        }
        ("ask", _) => {
            let mut args = params["args"].clone();
            substitute(&mut args, params);
            let ans = env.service(params["method"].as_str().unwrap_or_default(), args)?;
            (json!({"answer": ans}), vec![])
        }
        ("batch", _) => {
            let ans = env.service("batch", params["batch"].clone())?;
            (json!({"answer": ans}), vec![])
        }
        (_, "next") | ("chain", _) => {
            let rest: Vec<Value> = params["rest"].as_array().cloned().unwrap_or_default();
            match rest.split_first() {
                Some((next, more)) => {
                    let ans =
                        env.service(next.as_str().unwrap_or_default(), json!({"rest": more}))?;
                    (
                        json!({"depth": ans["depth"].as_u64().unwrap_or(0) + 1}),
                        vec![],
                    )
                }
                None => (json!({"depth": 0}), vec![]),
            }
        }
        // The number of states it got, in place of the solution.
        ("output.interpolate", _) => {
            if st.config["fail"] == true {
                return Err(fail("no output today"));
            }
            let n = values(input("values")?, "values").len();
            let u = match st.config["nan"] == true {
                true => f64::NAN,
                false => params["valid"].as_f64().unwrap_or(0.0),
            };
            (json!({}), vec![("u".into(), vector(&a, &vec![u; n]))])
        }
        (_, "params") => (json!({"params": st.config}), vec![]),
        (_, "double") => {
            let y: Vec<f64> = values(input("x")?, "values")
                .iter()
                .map(|x| 2.0 * x)
                .collect();
            (json!({}), vec![("y".into(), vector(&a, &y))])
        }
        (_, "past") => {
            let t = params["t"].as_f64().unwrap_or(f64::NAN);
            let c = params["args"][0].as_f64().unwrap_or(0.0);
            let h = params["history"].clone();
            let times = env.service("core.history.times", json!({"handle": h}))?;
            let times: Vec<f64> = serde_json::from_value(times["times"].clone())
                .map_err(|e| fail(format!("times: {e}")))?;
            // Trapezoidal rule over the entries, the newest first, and now.
            let mut at = vec![t];
            at.extend(times.iter().filter(|s| **s < t));
            let skip = times.len() + 1 - at.len();
            let mut w = vec![0.0; at.len()];
            for k in 1..at.len() {
                let half = 0.5 * (at[k - 1] - at[k]);
                w[k - 1] += half * (-c * (t - at[k - 1])).exp();
                w[k] += half * (-c * (t - at[k])).exp();
            }
            let answer = json!({"weight": w[0]});
            if w.len() == 1 {
                return Ok((answer, vec![]));
            }
            let past = json!({"handle": h, "first": skip, "weights": w[1..]});
            let sum = env.service("core.history.combine", past)?;
            let refused = env.service("core.history.close", json!({"handle": h}));
            if refused.is_ok() {
                return Err(fail("a module closed the history of the kernel"));
            }
            let mut answer = answer;
            answer["outputs"] = json!({"memory": {"ref": sum["ref"]}});
            (answer, vec![])
        }
        (_, "eval") => {
            let x = values(input("args")?, "values");
            let y: Vec<f64> = x.iter().map(|v| v * v).collect();
            (json!({}), vec![("result".into(), vector(&a, &y))])
        }
        ("write", _) => (json!({"files": []}), vec![]),
        ("leak", _) | ("crash_with_lease", _) => {
            let seg = env
                .input_segment("x")
                .ok_or_else(|| fail("no input segment"))?;
            env.service("lease.acquire", json!({"segment": seg, "mode": "read"}))?;
            if op == "crash_with_lease" {
                eprintln!("crashing while holding a lease");
                std::process::exit(3);
            }
            (json!({}), vec![])
        }
        // Notes what it heard, one line per call.
        ("test.heard", _) => {
            if st.config["fail"] == true {
                return Err(fail("this one fails"));
            }
            if st.config["write"] == true {
                env.tamper("x")?;
            }
            let x = values(input("x")?, "values");
            let line =
                json!({"by": st.module, "say": st.config["say"], "step": params["step"], "x": x});
            let to = st.config["to"].as_str().unwrap_or_default();
            let file = std::fs::OpenOptions::new()
                .append(true)
                .create(true)
                .open(to);
            let mut file = file.map_err(|e| fail(format!("{to}: {e}")))?;
            writeln!(file, "{line}").map_err(|e| fail(e.to_string()))?;
            (json!({"step": 1000}), vec![])
        }
        ("tamper", _) => {
            env.tamper("x")?;
            (json!({}), vec![])
        }
        _ => return Err(fail(format!("unknown operation {op}"))),
    })
}

/// Replaces every `"$input:<port>"` with the port's object.
fn substitute(v: &mut Value, params: &Value) {
    match v {
        Value::String(s) => {
            if let Some(port) = s.strip_prefix("$input:") {
                *v = json!({"header": params["inputs"][port]["header"]});
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| substitute(x, params)),
        Value::Object(m) => m.values_mut().for_each(|x| substitute(x, params)),
        _ => {}
    }
}

// ------------------------------------------------------------ T1

struct Conn {
    sock: UnixStream,
    buf: Vec<u8>,
    fds: VecDeque<OwnedFd>,
    next: u64,
}

impl Conn {
    fn recv(&mut self) -> Option<Message> {
        loop {
            if let Some(body) = frame::split(&mut self.buf, MAX_FRAME).expect("frame") {
                return Some(Message::from_slice(&body).expect("message"));
            }
            let mut tmp = vec![0u8; 64 * 1024];
            let (n, fds) = fdpass::recv_with_fds(self.sock.as_fd(), &mut tmp).expect("recvmsg");
            if n == 0 {
                return None;
            }
            self.fds.extend(fds);
            self.buf.extend_from_slice(&tmp[..n]);
        }
    }

    fn send(&mut self, m: &Message) {
        let f = frame::encode(&m.to_bytes(), MAX_FRAME).expect("encode");
        self.sock.write_all(&f).expect("write");
    }
}

struct T1 {
    conn: Conn,
    alloc: Allocator,
    /// Kernel segment name -> (descriptor, length, mapped read-only).
    fds: HashMap<String, (OwnedFd, usize)>,
    segs: HashMap<String, Segment>,
    input_names: BTreeMap<String, String>,
}

impl T1 {
    fn handle_note(&mut self, method: &str, params: &Value) {
        match method {
            "$/segment_open" => {
                let name = params["name"].as_str().unwrap_or_default().to_string();
                let len = params["len"].as_u64().unwrap_or(0) as usize;
                let fd = self
                    .conn
                    .fds
                    .pop_front()
                    .expect("descriptor with $/segment_open");
                self.segs.remove(&name);
                self.fds.insert(name, (fd, len));
            }
            "$/segment_closed" => {
                let n = params["name"].as_str().unwrap_or_default();
                self.fds.remove(n);
                self.segs.remove(n);
            }
            _ => {}
        }
    }

    fn map(&mut self, name: &str, writable: bool) -> Res<Segment> {
        if !writable {
            if let Some(s) = self.segs.get(name) {
                return Ok(s.clone());
            }
        }
        let (fd, len) = self
            .fds
            .get(name)
            .ok_or_else(|| fail(format!("unknown segment {name}")))?;
        let h = ShareHandle {
            name: format!("/dev/fd/{}", fd.as_raw_fd()),
            len: *len,
            sealed: false,
        };
        let s = self
            .alloc
            .open_shared(&h, writable)
            .map_err(|e| fail(format!("map {name}: {e}")))?;
        if !writable {
            self.segs.insert(name.to_string(), s.clone());
        }
        Ok(s)
    }

    /// Waits for the answer to request `id`, keeping notifications.
    fn wait(&mut self, id: &Id) -> Res<Value> {
        loop {
            match self.conn.recv() {
                Some(Message::Response { id: rid, result }) if &rid == id => return result,
                Some(Message::Notification { method, params }) => {
                    self.handle_note(&method, &params)
                }
                Some(_) => {}
                None => std::process::exit(0),
            }
        }
    }

    /// Copies an object into a kernel segment and returns its header.
    fn export(&mut self, obj: &PxfObject) -> Res<Value> {
        let mut offs = BTreeMap::new();
        let mut total = 0usize;
        for (p, a) in obj.arrays() {
            offs.insert(p.as_str().to_string(), total);
            total += a.meta().nbytes().div_ceil(64) * 64;
        }
        let r = self.service("core.memory.alloc", json!({"bytes": total.max(8)}))?;
        let name = r["segment"].as_str().unwrap_or_default().to_string();
        let seg = self.map(&name, true)?;
        {
            let mut g = seg.try_write().ok_or_else(|| fail("segment busy"))?;
            let bytes = g.bytes_mut();
            for (p, a) in obj.arrays() {
                let o = offs[p.as_str()];
                let r = a.read().map_err(|e| fail(e.to_string()))?;
                bytes[o..o + r.bytes().len()].copy_from_slice(r.bytes());
            }
        }
        let mut h = fem_pxf::shm::encode_header(obj).map_err(|e| fail(e.to_string()))?;
        for (p, o) in &offs {
            h["arrays"][p]["ref"] = json!(format!("shm://{name}/{o}"));
        }
        Ok(h)
    }
}

impl Env for T1 {
    fn service(&mut self, method: &str, params: Value) -> Res<Value> {
        self.conn.next += 1;
        let id = Id::Str(format!("m{}", self.conn.next));
        self.conn.send(&Message::Request {
            id: id.clone(),
            method: method.into(),
            params,
        });
        self.wait(&id)
    }

    fn object(&mut self, o: &PxfObject) -> Res<Value> {
        Ok(json!({"type": o.header().object_type, "header": self.export(o)?}))
    }

    fn input_segment(&self, port: &str) -> Option<String> {
        self.input_names.get(port).cloned()
    }

    fn tamper(&mut self, port: &str) -> Res<()> {
        let name = self.input_segment(port).ok_or_else(|| fail("no input"))?;
        let s = self.map(&name, true)?;
        let mut g = s.try_write().ok_or_else(|| fail("segment busy"))?;
        g.bytes_mut()[0] ^= 0xff;
        Ok(())
    }

    fn state_dir(&self) -> Option<PathBuf> {
        None
    }
}

fn t1() {
    // SAFETY: the kernel starts this program with its socket at fd 3.
    let sock = unsafe { fdpass::module_socket() };
    let mut m = T1 {
        conn: Conn {
            sock,
            buf: Vec::new(),
            fds: VecDeque::new(),
            next: 0,
        },
        alloc: heap(),
        fds: HashMap::new(),
        segs: HashMap::new(),
        input_names: BTreeMap::new(),
    };
    let mut st = State {
        matrix: None,
        more_services: false,
        shrink: 1.0,
        module: String::new(),
        config: Value::Null,
        memory: Default::default(),
    };
    // Test knobs from the slot's params: crash_on = "<operation>" exits
    // the process in that call; step_sleep_ms slows each step down;
    // fail_with = "<code>" makes every operation fail with this code.
    let mut crash_on = String::new();
    let mut fail_with = Value::Null;
    let mut step_sleep_ms = 0u64;
    // sleep_ms: every operation takes this much longer.
    let mut sleep_ms = 0u64;
    // counting = true: steps shrink with the number of steps taken, which
    // only the module knows.
    let mut counting = false;
    let mut count = 0u64;
    while let Some(msg) = m.conn.recv() {
        match msg {
            Message::Notification { method, params } => m.handle_note(&method, &params),
            Message::Response { .. } => {}
            Message::Request { id, method, params } => {
                let result: Res<Value> = match method.as_str() {
                    "initialize" => {
                        st.module = params["module"].as_str().unwrap_or_default().into();
                        Ok(json!({
                            "module": params["module"], "version": "0.1.0",
                            "kernel_api": params["kernel_api"], "transport": "shm"
                        }))
                    }
                    "configure" => {
                        st.config = params.clone();
                        crash_on = params["crash_on"].as_str().unwrap_or_default().into();
                        fail_with = params["fail_with"].clone();
                        step_sleep_ms = params["step_sleep_ms"].as_u64().unwrap_or(0);
                        sleep_ms = params["sleep_ms"].as_u64().unwrap_or(0);
                        counting = params["counting"] == true;
                        st.more_services = params["more_services"] == true;
                        Ok(json!({}))
                    }
                    "shutdown" => {
                        m.conn.send(&Message::Response {
                            id,
                            result: Ok(json!({})),
                        });
                        return;
                    }
                    "checkpoint" if counting => Ok(json!({"data": {"count": count}})),
                    "restore" if counting => {
                        count = params["data"]["count"].as_u64().unwrap_or(0);
                        Ok(json!({}))
                    }
                    "run" => {
                        let op = params["operation"].as_str().unwrap_or_default();
                        if op == "step" && counting {
                            count += 1;
                        }
                        st.shrink = 1.0 / (1.0 + 0.01 * count as f64);
                        if !crash_on.is_empty() && op == crash_on {
                            std::process::exit(9);
                        }
                        if op == "step" && step_sleep_ms > 0 {
                            std::thread::sleep(std::time::Duration::from_millis(step_sleep_ms));
                        }
                        std::thread::sleep(std::time::Duration::from_millis(sleep_ms));
                        let mut inputs = BTreeMap::new();
                        m.input_names.clear();
                        let mut err = fail_with.as_str().map(|code| RpcError {
                            data: Some(json!({"code": code, "category": "numerical", "message": "as asked"})),
                            ..fail("as asked")
                        });
                        if let Some(ins) = params["inputs"].as_object() {
                            for (port, r) in ins {
                                let h = &r["header"];
                                let mut res: BTreeMap<String, Segment> = BTreeMap::new();
                                if let Some(arrs) = h["arrays"].as_object() {
                                    for a in arrs.values() {
                                        let rf = a["ref"].as_str().unwrap_or_default();
                                        let (name, _) = fem_pxf::shm::parse_ref(rf).unwrap();
                                        m.input_names.insert(port.clone(), name.to_string());
                                        match m.map(name, false) {
                                            Ok(s) => {
                                                res.insert(name.to_string(), s);
                                            }
                                            Err(e) => err = Some(e),
                                        }
                                    }
                                }
                                match fem_pxf::shm::decode(h, &res) {
                                    Ok(o) => {
                                        inputs.insert(port.clone(), o);
                                    }
                                    Err(e) => err = Some(fail(e.to_string())),
                                }
                            }
                        }
                        match err {
                            Some(e) => Err(e),
                            None => run(&mut m, &mut st, &params, &inputs).and_then(|(mut res, outs)| {
                                let mut o = serde_json::Map::new();
                                for (port, obj) in outs {
                                    let h = m.export(&obj)?;
                                    o.insert(port, json!({"type": obj.object_type(), "schema": "1.0", "header": h}));
                                }
                                if !o.is_empty() {
                                    res["outputs"] = Value::Object(o);
                                }
                                Ok(res)
                            }),
                        }
                    }
                    other => Err(RpcError::method_not_found(other)),
                };
                m.conn.send(&Message::Response { id, result });
            }
        }
    }
}

// ------------------------------------------------------------ T0

struct T0 {
    state: Option<PathBuf>,
}

impl Env for T0 {
    fn service(&mut self, method: &str, _params: Value) -> Res<Value> {
        Err(fail(format!("T0 modules cannot call services ({method})")))
    }
    fn object(&mut self, _o: &PxfObject) -> Res<Value> {
        Err(fail("T0 modules cannot call services"))
    }
    fn input_segment(&self, _port: &str) -> Option<String> {
        None
    }
    fn tamper(&mut self, _port: &str) -> Res<()> {
        Err(fail("T0 inputs are files"))
    }
    fn state_dir(&self) -> Option<PathBuf> {
        self.state.clone()
    }
}

fn t0(dir: &Path) -> i32 {
    let params: Value = match std::fs::read(dir.join("request.json")) {
        Ok(b) => serde_json::from_slice(&b).unwrap_or(Value::Null),
        Err(e) => {
            eprintln!("request.json: {e}");
            return 2;
        }
    };
    let alloc = heap();
    let mut inputs = BTreeMap::new();
    if let Ok(rd) = std::fs::read_dir(dir.join("in")) {
        for e in rd.flatten() {
            let p = e.path();
            let port = p.file_stem().unwrap().to_string_lossy().to_string();
            match fem_pxf::hdf5::read(&p, &alloc) {
                Ok(o) => {
                    inputs.insert(port, o);
                }
                Err(e) => {
                    eprintln!("{}: {e}", p.display());
                    return 2;
                }
            }
        }
    }
    let mut env = T0 {
        state: std::env::var_os("FEM_STATE_DIR").map(PathBuf::from),
    };
    let mut st = State {
        matrix: None,
        more_services: false,
        shrink: 1.0,
        module: String::new(),
        config: Value::Null,
        memory: Default::default(),
    };
    match run(&mut env, &mut st, &params, &inputs) {
        Ok((res, outs)) => {
            let out = dir.join("out");
            std::fs::create_dir_all(&out).unwrap();
            for (port, o) in outs {
                fem_pxf::hdf5::write(&o, &out.join(format!("{port}.h5")), &Default::default())
                    .unwrap();
            }
            std::fs::write(dir.join("response.json"), res.to_string()).unwrap();
            0
        }
        Err(e) => {
            eprintln!("{}", e.message);
            1
        }
    }
}

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("t0") => std::process::exit(t0(Path::new(&args[2]))),
        _ => t1(),
    }
}
