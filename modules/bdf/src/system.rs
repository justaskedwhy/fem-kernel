//! What the reference time integrators share: the kernel services they
//! build a step from, for `M u'' + C u' + K u = F(t, u)`.

use fem_module_rt::{Cx, Obj, Out, Reply, Res, codes, fail};
use serde_json::{Value, json};

/// Names of the matrices by order of the time derivative, and what is
/// known about the rest `f`.
#[derive(Debug, Default, Clone)]
pub struct System {
    /// Matrix of `u`, `u'` and `u''`.
    pub ops: [Option<String>; 3],
    /// True when `f` is there.
    pub rest: bool,
    /// True when `f` depends on `u` nonlinearly.
    pub nonlinear: bool,
}

/// Newton settings.
#[derive(Debug, Clone, Copy)]
pub struct Newton {
    pub rtol: f64,
    pub max: usize,
}

impl Newton {
    pub fn read(p: &Value) -> Newton {
        Newton {
            rtol: p["newton_rtol"].as_f64().unwrap_or(1e-10),
            max: p["max_newton"].as_u64().unwrap_or(12) as usize,
        }
    }
}

/// `a + s b`.
pub fn axpy(a: &[f64], s: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + s * b).collect()
}

pub fn norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

impl System {
    /// Reads the `TimeSystem` (D-033).
    pub fn read(o: &Obj<'_>) -> Res<System> {
        let m = o.meta();
        let mut s = System::default();
        for a in m["atoms"].as_array().into_iter().flatten() {
            let slot = match a["order"].as_f64() {
                Some(k) if [0.0, 1.0, 2.0].contains(&k) => &mut s.ops[k as usize],
                _ => {
                    return Err(fail(
                        codes::PLAN_TIME_SYSTEM,
                        format!("no scheme for a time derivative of order {}", a["order"]),
                    ));
                }
            };
            *slot = a["matrix"].as_str().map(str::to_string);
        }
        s.rest = m["force"].is_object();
        s.nonlinear = m["force"]["nonlinear"] == true;
        Ok(s)
    }

    /// `[c, matrix]` terms, without the ones that are not there.
    fn terms(&self, c: [f64; 3]) -> Vec<Value> {
        let ops = self.ops.iter().zip(c);
        ops.filter(|(o, c)| o.is_some() && *c != 0.0)
            .map(|(o, c)| json!([c, o]))
            .collect()
    }

    /// `K x0 + C x1 + M x2 - F(t, x0)`, for the given ones.
    pub fn residual(&self, cx: &Cx<'_>, t: f64, x: [Option<&[f64]>; 3]) -> Res<Vec<f64>> {
        let n = x.iter().flatten().map(|v| v.len()).max().unwrap_or(0);
        let mut r = vec![0.0; n];
        let mut add = |y: Vec<f64>| r.iter_mut().zip(y).for_each(|(r, y)| *r += y);
        for (k, v) in x.iter().enumerate() {
            let mut c = [0.0; 3];
            c[k] = 1.0;
            let terms = self.terms(c);
            if let (Some(v), false) = (v, terms.is_empty()) {
                let a = json!({"terms": terms, "mode": "action", "x": vector(cx, v)?});
                add(cx.read("core.assemble.combination", a, "values")?);
            }
        }
        if let (Some(u), true) = (x[0], self.rest) {
            let a = json!({"t": t, "u": vector(cx, u)?});
            let force = cx.read("core.assemble.force", a, "values")?;
            add(force.iter().map(|v| -v).collect());
        }
        Ok(r)
    }

    /// `c0 (K - dF/du) + c1 C + c2 M` at `(t, u)`; gives the matrix.
    pub fn matrix(&self, cx: &Cx<'_>, c: [f64; 3], t: f64, u: &[f64]) -> Res<String> {
        let mut terms = self.terms(c);
        if self.nonlinear && c[0] != 0.0 {
            let a = json!({"t": t, "u": vector(cx, u)?});
            let j = cx.object("core.assemble.jacobian", a)?;
            terms.push(json!([c[0], j]));
        }
        cx.object("core.assemble.combination", json!({"terms": terms}))
    }
}

/// A vector as a service argument.
pub fn vector(cx: &Cx<'_>, x: &[f64]) -> Res<Value> {
    cx.share(Out::vector(x.to_vec()))
}

/// `x` with the constrained values (or rates) at `t`.
pub fn constrain(cx: &Cx<'_>, x: &[f64], t: f64, derivative: u8) -> Res<Vec<f64>> {
    let a = json!({"x": vector(cx, x)?, "t": t, "derivative": derivative});
    cx.read("core.constraints.apply", a, "values")
}

pub fn solve(cx: &Cx<'_>, a: &str, b: &[f64]) -> Res<Vec<f64>> {
    let args = json!({"a": a, "b": vector(cx, b)?});
    cx.read("core.linalg.solve", args, "values")
}

/// Past vectors, each with its time as a last entry, kept by the kernel:
/// it drops them with a rejected step and saves them in checkpoints.
#[derive(Debug, Clone, Default)]
pub struct Past {
    handle: Value,
    /// Entries kept.
    pub len: usize,
}

impl Past {
    pub fn open(cx: &Cx<'_>, name: &str, n: usize) -> Res<Past> {
        let r = cx.service("core.history.open", json!({"name": name, "len": n + 1}))?;
        let handle = r["handle"].clone();
        let i = cx.service("core.history.info", json!({ "handle": handle }))?;
        let len = i["entries"].as_u64().unwrap_or(0) as usize;
        Ok(Past { handle, len })
    }

    /// Entry `k`, 0 = newest, and its time.
    pub fn get(&self, cx: &Cx<'_>, k: usize) -> Res<(Vec<f64>, f64)> {
        let a = json!({"handle": self.handle, "k": k});
        let mut x = cx.read("core.history.read", a, "values")?;
        let t = x.pop().unwrap_or(f64::NAN);
        Ok((x, t))
    }

    /// Adds an entry and forgets all but the newest `keep`.
    pub fn push(&self, cx: &Cx<'_>, x: &[f64], t: f64, keep: usize) -> Res<()> {
        let x = [x, &[t]].concat();
        let a = json!({"handle": self.handle, "x": vector(cx, &x)?});
        cx.service("core.history.append", a)?;
        if self.len + 1 > keep {
            let a = json!({"handle": self.handle, "n": self.len + 1 - keep});
            cx.service("core.history.drop_oldest", a)?;
        }
        Ok(())
    }
}

/// The step to take: `dt`, shortened to end at `t_end` and, in exact
/// output mode, at the next output time.
#[derive(Debug, Clone, Copy)]
pub struct Step {
    pub t: f64,
    /// Asked for.
    pub wanted: f64,
    /// To take.
    pub dt: f64,
}

/// From the arguments of `init`: the kernel takes a step that ends this close
/// to an output time for one that ends on it (1e-12 of the time span or of
/// 1); half of that leaves room for the rounding of the sum.
pub fn near(cx: &Cx<'_>) -> f64 {
    let at = |k: &str| cx.param(k).as_f64().unwrap_or(0.0);
    0.5e-12 * (at("t_end") - at("t0")).abs().max(1.0)
}

impl Step {
    /// `near`: how close to an output time a step may end, from [`near`].
    pub fn read(cx: &Cx<'_>, exact: bool, near: f64) -> Res<Step> {
        let (t, wanted) = (cx.number("t")?, cx.number("dt")?);
        let mut stop = cx.number("t_end")?;
        if exact {
            stop = stop.min(cx.param("t_next_output").as_f64().unwrap_or(stop));
        }
        let left = stop - t;
        // A step that differs from the one asked for only by the rounding of
        // the times stays as it is: its matrix is still factored. Any other
        // sliver left over joins this step.
        let dt = if (wanted - left).abs() <= near.min(1e-9 * wanted) {
            wanted
        } else if left > 0.0 && wanted >= left * (1.0 - 1e-9) {
            left
        } else {
            wanted
        };
        Ok(Step { t, wanted, dt })
    }

    /// Accepted; `next` is the step to try after it.
    pub fn accept(&self, next: f64) -> Reply {
        Reply::new().value(
            "result",
            json!({"status": "accepted", "dt_taken": self.dt, "dt_next": next}),
        )
    }

    /// Asks for a step of `next` instead, unless that is so small that the
    /// time would not change.
    pub fn reject(&self, next: f64, why: &str) -> Res<Reply> {
        if self.t + next <= self.t {
            let (t, dt) = (self.t, self.dt);
            let m = format!("no step from t = {t} works, down to dt = {dt:e}: {why}");
            return Err(fail(codes::INTEGRATOR_STEP_FAILED, m));
        }
        let r = json!({"status": "rejected", "dt_next": next, "reason": why});
        Ok(Reply::new().value("result", r))
    }
}
