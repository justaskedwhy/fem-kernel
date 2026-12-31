//! `check_services = true` in the params of an integrator: before its first
//! step it calls the kernel's services with the options that the other
//! modules here leave out, and fails when an answer is not what it must be.

use serde_json::{Value, json};

use super::{Env, Res, fail, heap, substitute, vector};

struct Check<'a> {
    env: &'a mut dyn Env,
    params: &'a Value,
}

impl Check<'_> {
    fn ask(&mut self, method: &str, mut args: Value) -> Res<Value> {
        substitute(&mut args, self.params);
        self.env.service(method, args)
    }

    /// The largest value of a vector among the free dofs.
    fn max(&mut self, x: &Value) -> Res<f64> {
        let r = self.ask("core.vector.norm", json!({"x": x, "kind": "max"}))?;
        Ok(r["value"].as_f64().unwrap_or(f64::NAN))
    }

    fn is(&mut self, what: &str, x: &Value, want: f64) -> Res<()> {
        let got = self.max(x)?;
        same(what, &json!((got - want).abs() < 1e-12), &json!(true))
            .map_err(|_| fail(format!("{what}: {got}, not {want}")))
    }

    /// The call must be refused with these words.
    fn refused(&mut self, method: &str, args: Value, words: &str) -> Res<()> {
        match self.ask(method, args) {
            Err(e) if e.message.contains(words) => Ok(()),
            other => Err(fail(format!("{method}: expected {words:?}, got {other:?}"))),
        }
    }
}

fn same(what: &str, got: &Value, want: &Value) -> Res<()> {
    match got == want {
        true => Ok(()),
        false => Err(fail(format!("{what}: {got}, not {want}"))),
    }
}

pub fn check(env: &mut dyn Env, params: &Value, n: usize) -> Res<()> {
    let a = heap();
    let ones = env.object(&vector(&a, &vec![1.0; n]))?;
    let twos = env.object(&vector(&a, &vec![2.0; n]))?;
    let t = params["t"].clone();
    let mut c = Check { env, params };

    // `out`: the answer takes the place of an object.
    let x = c.ask("core.vector.combine", json!({"terms": [[2.0, ones]]}))?["ref"].clone();
    let y = c.ask(
        "core.vector.combine",
        json!({"terms": [[3.0, ones]], "out": x}),
    )?;
    same("the ref of an answer with out", &y["ref"], &x)?;
    c.is("the object after out", &x, 3.0)?;

    // One tolerance per dof.
    let wrms =
        json!({"x": ones, "kind": "wrms", "atol_dofs": twos, "rtol_dofs": twos, "ref": ones});
    let r = c.ask("core.vector.norm", wrms)?;
    same("wrms", &r["value"], &json!(0.25))?;

    // K times a constant is zero, except next to rows that were folded.
    for (constraints, zero) in [("none", true), ("homogeneous", false)] {
        let k = json!({"op": "K", "constraints": constraints, "u": ones});
        let k = c.ask("core.assemble.matrix", k)?["ref"].clone();
        let y = c.ask("core.linalg.matvec", json!({"a": k, "x": ones}))?["ref"].clone();
        let small = c.max(&y)? < 1e-10;
        same(
            &format!("K 1, constraints = {constraints}"),
            &json!(small),
            &json!(zero),
        )?;
        c.ask(
            "core.assemble.force",
            json!({"constraints": constraints, "t": t}),
        )?;
    }
    refusals(&mut c, &ones)?;

    // Several variables; a list of one value counts for every point.
    let e = json!({"expr": "p^2*q", "vars": {"p": [1.0, 2.0], "q": [3.0]}});
    let e = c.ask("core.form.eval", e)?;
    same("core.form.eval", &e["values"], &json!([3.0, 12.0]))?;

    history(&mut c, &ones, &twos)?;

    // Room for 3 by 4 numbers.
    let m = c.ask(
        "core.memory.alloc",
        json!({"bytes": 0, "dtype": "f64", "shape": [3, 4], "tag": "work"}),
    )?;
    same(
        "core.memory.alloc",
        &json!(m["len"].as_u64() >= Some(96)),
        &json!(true),
    )?;
    let little = json!({"bytes": 8, "dtype": "f64", "shape": [3, 4], "tag": "work"});
    c.refused("core.memory.alloc", little, "work")?;
    for level in ["trace", "debug", "info", "warn", "error"] {
        c.ask(
            "core.log.message",
            json!({"level": level, "message": format!("at {level}")}),
        )?;
    }
    Ok(())
}

/// What a problem in time refuses.
fn refusals(c: &mut Check<'_>, ones: &Value) -> Res<()> {
    for (method, args) in [
        ("core.assemble.force", json!({})),
        ("core.assemble.jacobian", json!({"u": ones})),
        ("core.constraints.values", json!({})),
        ("core.constraints.apply", json!({"x": ones})),
        (
            "core.nonlinear.solve",
            json!({"u": ones, "terms": [[1.0, "M"]], "b": ones}),
        ),
    ] {
        c.refused(method, args, "give t")?;
    }
    c.ask(
        "core.constraints.apply",
        json!({"x": ones, "homogeneous": true}),
    )?;
    let term = |t: &str| json!({"term": t, "out": "vector"});
    c.ask("core.assemble.term", term("2.0*v*dx"))?;
    c.refused("core.assemble.term", term("t*v*dx"), "give t")?;
    let old = json!({"u": ones, "t": 0.0, "max_iters": 3});
    c.refused(
        "core.nonlinear.solve",
        old,
        "\"max_iters\" is called \"max_iterations\" now",
    )?;
    let old = json!({"op": "M", "method": "rowsum"});
    c.refused(
        "core.assemble.lumped",
        old,
        "\"rowsum\" is called \"row_sum\" now",
    )?;
    let emit = json!({"t": 0.0, "u": ones});
    c.refused("core.output.emit", emit, "replaces the solve")
}

/// Entries of two vectors, with their steps and times.
fn history(c: &mut Check<'_>, ones: &Value, twos: &Value) -> Res<()> {
    let h = c.ask("core.history.open", json!({"name": "check", "capacity": 4}))?["handle"].clone();
    for (step, (a, b)) in [(ones, twos), (twos, ones)].into_iter().enumerate() {
        let t = 0.5 * step as f64;
        let e = json!({"handle": h, "values": {"a": a, "b": b}, "step": step, "t": t});
        c.ask("core.history.append", e)?;
    }
    let r = c.ask(
        "core.history.read",
        json!({"handle": h, "k": 0, "count": 2}),
    )?;
    let stamps = |e: &Value| json!([e["k"], e["step"], e["t"]]);
    same("the newest", &stamps(&r["entries"][0]), &json!([0, 1, 0.5]))?;
    same(
        "the one before",
        &stamps(&r["entries"][1]),
        &json!([1, 0, 0.0]),
    )?;
    c.is("a, newest", &r["entries"][0]["values"]["a"]["ref"], 2.0)?;
    c.is("b, newest", &r["entries"][0]["values"]["b"]["ref"], 1.0)?;
    c.is("b, before", &r["entries"][1]["values"]["b"]["ref"], 2.0)?;
    let r = c.ask(
        "core.history.read",
        json!({"handle": h, "k": 1, "names": ["b"]}),
    )?;
    c.is("ref", &r["ref"], 2.0)?;
    let sum = json!({"handle": h, "name": "a", "weights": [3.0, -1.0]});
    let r = c.ask("core.history.combine", sum)?;
    c.is("3 a - a", &r["ref"], 5.0)?;
    let plain = json!({"handle": h, "x": ones});
    c.refused("core.history.append", plain, "hold [\"a\", \"b\"]")?;
    let far = json!({"handle": h, "k": 1, "count": 2});
    c.refused("core.history.read", far, "")?;
    c.ask("core.history.close", json!({"handle": h}))
        .map(|_| ())
}
