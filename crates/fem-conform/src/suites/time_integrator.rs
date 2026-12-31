//! `time_integrator/1`: steps on equations with known solutions in time.

use fem_ids::codes;
use fem_pxf::PxfObject;
use serde_json::Value as Json;
use toml::{Table, Value};

use super::Suite;
use crate::ctx::{Case, Ctx, R, Record, Stop, contract, difference, ensure, largest, skip, within};
use crate::systems::refusal;
use crate::{Level, Test, always, problems};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.time_integrator.001",
        purpose: "init and step follow the protocol, and every step returns a valid StepResult",
        level: Level::Basic,
        needs: always,
        expects: codes::STEP_BAD_STATUS,
        causes: "status is not one of accepted, rejected and stop, an accepted step has no dt_taken, dt_next is missing or zero, or a step went past t_end.",
        run: protocol,
    },
    Test {
        id: "conform.time_integrator.002",
        purpose: "Steps end on the output times",
        level: Level::Basic,
        needs: exact_output,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "output = \"exact\", but the step is not shortened to t_next_output, or dt_taken is not returned.",
        run: lands,
    },
    Test {
        id: "conform.time_integrator.003",
        purpose: "A rejected step leaves no trace",
        level: Level::Basic,
        needs: adaptive,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "The module keeps values of its own from a step that it then rejects; the kernel takes back what the step put into histories and at the quadrature points.",
        run: rejects,
    },
    Test {
        id: "conform.time_integrator.004",
        purpose: "The error on u' = -u or u'' = -9u falls with the declared order",
        level: Level::Strict,
        needs: ordinary,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "A start of lower order than the scheme needs, or a load taken at the wrong time.",
        run: order_ode,
    },
    Test {
        id: "conform.time_integrator.005",
        purpose: "The time error on the heat (or the wave) equation falls with the declared order",
        level: Level::Strict,
        needs: ordinary,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Constrained values from the old time in the new state.",
        run: order_pde,
    },
    Test {
        id: "conform.time_integrator.006",
        purpose: "The solution stays bounded for a very fast decay (rate 1e6)",
        level: Level::Strict,
        needs: a_stable,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Part of the matrix K is taken at the old time.",
        run: bounded,
    },
    Test {
        id: "conform.time_integrator.007",
        purpose: "The error on an equation of order 1/2 in time (Caputo) falls with the declared order",
        level: Level::Strict,
        needs: fractional,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The history starts with the first step instead of the initial value.",
        run: caputo,
    },
    super::perf("conform.time_integrator.008"),
    Test {
        id: "conform.time_integrator.009",
        purpose: "The last step is shortened to end at t_end, and dt_taken says how long it was",
        level: Level::Basic,
        needs: ordinary,
        expects: codes::STEP_PAST_END,
        causes: "The step uses dt although less time is left up to t_end, or dt_taken is not the time that the new state is for. This holds with output = \"grid\" too.",
        run: shortened,
    },
    Test {
        id: "conform.time_integrator.010",
        purpose: "The error on u' = -u + cos(t) or u'' = -0.6 u' - 9u + cos(t) falls with the declared order",
        level: Level::Strict,
        needs: ordinary,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The force of core.assemble.force left out, taken with the wrong sign or at the wrong time: M u'' + C u' + K u = F, so F is added. Or the damping matrix C left out.",
        run: load,
    },
    Test {
        id: "conform.time_integrator.011",
        purpose: "The time error with boundary values that change in time falls with the declared order",
        level: Level::Strict,
        needs: moving,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Constrained values of the new state from the old time, or their rates left out of what the free unknowns feel.",
        run: moving_sides,
    },
];

fn accepts(cx: &Ctx, key: &str) -> Json {
    match cx.capability("accepts") {
        Json::Object(m) => m.get(key).cloned().unwrap_or_default(),
        _ => Json::Null,
    }
}

fn max_order(cx: &Ctx) -> f64 {
    accepts(cx, "max_order").as_f64().unwrap_or(2.0)
}

fn exact_output(cx: &Ctx) -> Result<(), String> {
    let exact = cx.capability("output") == "exact";
    exact.then_some(()).ok_or("output is grid".into())
}

fn adaptive(cx: &Ctx) -> Result<(), String> {
    let ok = cx.can("adaptive_dt");
    ok.then_some(()).ok_or("adaptive_dt is false".into())
}

fn ordinary(cx: &Ctx) -> Result<(), String> {
    match max_order(cx) >= 1.0 {
        true => Ok(()),
        false => Err("it accepts only orders of time derivatives below 1".into()),
    }
}

fn moving(cx: &Ctx) -> Result<(), String> {
    ordinary(cx)?;
    // As the plan reads it: a module that does not say takes them.
    match accepts(cx, "time_varying_constraints") == Json::Bool(false) {
        true => Err("time_varying_constraints is false".into()),
        false => Ok(()),
    }
}

fn a_stable(cx: &Ctx) -> Result<(), String> {
    let any = cx.cases.iter().any(|c| c.a_stable);
    any.then_some(())
        .ok_or("no [[conformance.cases]] says a_stable = true".into())
}

fn fractional(cx: &Ctx) -> Result<(), String> {
    let points = accepts(cx, "densities") == true || max_order(cx).fract() != 0.0;
    points
        .then_some(())
        .ok_or("it does not accept fractional derivatives".into())
}

/// The equation for the tests: of second order when the module takes it.
fn ode(cx: &Ctx) -> &'static str {
    match max_order(cx) >= 2.0 {
        true => "oscillation",
        false => "decay",
    }
}

fn outputs(p: &mut Table, times: &[f64]) {
    let times: Vec<Value> = times.iter().map(|t| (*t).into()).collect();
    problems::at(p, &["output", "times"]).insert("at".into(), times.into());
}

fn with(cx: &Ctx, case: &Case, mut p: Table, dt: f64, times: &[f64]) -> Table {
    problems::fill(&mut p, "time_integrator", &cx.reference(), &case.params, "");
    let t = problems::at(&mut p, &["time"]);
    t.insert("dt0".into(), dt.into());
    outputs(&mut p, times);
    p
}

/// The usual problem: one unknown field that is the same everywhere.
fn small(cx: &Ctx, case: &Case, name: &str, dt: f64) -> Table {
    let p = problems::solution(name, "tri", 1, 1);
    let mut p = with(cx, case, p, dt, &[0.5, 1.0]);
    p.remove("expect");
    p
}

/// The problem of a case, or the usual one.
fn usual(cx: &Ctx, case: &Case, dt: f64) -> R<Table> {
    match case.problem {
        None => Ok(small(cx, case, ode(cx), dt)),
        Some(_) => {
            let mut p = cx.problem(case)?;
            problems::fill(&mut p, "time_integrator", &cx.reference(), &case.params, "");
            Ok(p)
        }
    }
}

fn sample(cx: &mut Ctx) -> R {
    for case in cx.cases.clone() {
        let p = usual(cx, &case, 0.125)?;
        cx.run(&p)?;
    }
    Ok(())
}

/// The recorded steps from number `from` on.
fn steps(cx: &Ctx, from: usize) -> Vec<Record> {
    let all = cx.calls().into_iter().skip(from);
    all.filter(|c| c.name() == "step" && c.outcome.is_ok())
        .collect()
}

fn result(c: &Record) -> Json {
    let r = c.outcome.as_ref().map(|r| r.result.clone());
    let r = r.unwrap_or_default();
    r.get("result").cloned().unwrap_or(r)
}

fn number(c: &Record, key: &str) -> f64 {
    c.params.get(key).and_then(Json::as_f64).unwrap_or(f64::NAN)
}

fn status(c: &Record) -> String {
    result(c)["status"].as_str().unwrap_or("").to_string()
}

fn taken(c: &Record) -> f64 {
    result(c)["dt_taken"].as_f64().unwrap_or(f64::NAN)
}

fn protocol(cx: &mut Ctx) -> R {
    for case in cx.cases.clone() {
        let from = cx.calls().len();
        let p = usual(cx, &case, 0.125)?;
        cx.run(&p)?;
        let calls: Vec<String> = cx.calls()[from..]
            .iter()
            .filter(|c| c.method == "run")
            .map(|c| c.name().to_string())
            .collect();
        ensure(calls.first().is_some_and(|c| c == "init"), || {
            "init was not the first call".into()
        })?;
        let all = steps(cx, from);
        ensure(!all.is_empty(), || "no step was made".into())?;
        for c in &all {
            // The kernel stops the run at a bad status, too.
            let d = &result(c)["dt_next"];
            let ok = status(c) == "stop" || d.as_f64().is_some_and(|d| d > 0.0);
            ensure(ok, || format!("dt_next = {d} at t = {}", number(c, "t")))?;
            ensure(status(c) != "accepted" || taken(c) > 0.0, || {
                format!("dt_taken = {} at t = {}", taken(c), number(c, "t"))
            })?;
        }
    }
    Ok(())
}

fn lands(cx: &mut Ctx) -> R {
    for case in cx.cases.clone() {
        let from = cx.calls().len();
        // Output times that are no multiples of the step.
        let mut p = usual(cx, &case, 0.125)?;
        if case.problem.is_none() {
            outputs(&mut p, &[0.3, 0.55, 1.0]);
        }
        cx.run(&p)?;
        let all = steps(cx, from);
        let mut due: Vec<f64> = all.iter().map(|c| number(c, "t_next_output")).collect();
        due.dedup();
        for t in due {
            let ends = all.iter().filter(|c| status(c) != "rejected");
            let near = ends.map(|c| (number(c, "t") + taken(c) - t).abs());
            let off = near.fold(f64::INFINITY, f64::min);
            ensure(off <= 1e-9 * t.abs().max(1.0), || {
                format!("no step ends at the output time {t}; the nearest is {off:.3e} away")
            })?;
        }
    }
    Ok(())
}

/// Nine steps and a rest that is a tenth of one. The state has to change in
/// it by what the time that it says it took allows.
fn shortened(cx: &mut Ctx) -> R {
    for case in cx.cases.clone() {
        if case.problem.is_some() {
            continue;
        }
        let name = ode(cx);
        let mut p = small(cx, &case, name, 0.11);
        outputs(&mut p, &[1.0]);
        let from = cx.calls().len();
        cx.run(&p)?;
        let all = steps(cx, from);
        let good: Vec<&Record> = all.iter().filter(|c| status(c) == "accepted").collect();
        let [.., before, last] = good[..] else {
            return contract("a run over nine steps took fewer than two");
        };
        let end = number(last, "t") + taken(last);
        ensure((end - 1.0).abs() < 1e-9, || {
            format!("the last step ends at t = {end}, not at t_end = 1")
        })?;
        let (old, new) = (new_state(before)?, new_state(last)?);
        let rate = difference(&old, &new) / taken(last);
        let exact = match name {
            "decay" => (-1.0f64).exp(),
            _ => 3.0 * 3.0f64.sin(),
        };
        ensure(rate > exact / 3.0 && rate < 3.0 * exact, || {
            format!(
                "the last step says dt_taken = {:.3}, and the state changed in it as in {:.3}",
                taken(last),
                taken(last) * rate / exact
            )
        })?;
    }
    Ok(())
}

fn state(o: &PxfObject) -> R<Vec<f64>> {
    Ok(o.array("values")?.to_vec()?)
}

fn new_state(c: &Record) -> R<Vec<f64>> {
    match c.output("state_new") {
        Some(o) => state(o),
        None => contract("an accepted step returned no state_new"),
    }
}

fn rejects(cx: &mut Ctx) -> R {
    let mut seen = false;
    for case in cx.cases.clone() {
        if case.problem.is_some() {
            continue;
        }
        // A step as long as the whole time. The equation with a memory is
        // for modules that keep a history.
        let mut forms = vec![None];
        if fractional(cx).is_ok() {
            forms.push(Some("dt_frac(u, 0.5)*v*dx + 40*u*v*dx = 0"));
        }
        for form in forms {
            seen |= rejects_in(cx, &case, form)?;
        }
    }
    match seen {
        true => Ok(()),
        false => skip("no step of the test problems was rejected"),
    }
}

/// Whether a step was rejected. The steps after it are then those of a run
/// that starts with the step that was accepted: what the rejected one put
/// into the state, the history or the module itself would show in one.
fn rejects_in(cx: &mut Ctx, case: &Case, form: Option<&str>) -> R<bool> {
    let problem = |cx: &Ctx, dt: f64| {
        let mut p = small(cx, case, if form.is_some() { "decay" } else { ode(cx) }, dt);
        if let Some(form) = form {
            problems::at(&mut p, &["equations"]).insert("weak_form".into(), form.into());
        }
        p
    };
    let from = cx.calls().len();
    let p = problem(cx, 1.0);
    cx.run(&p)?;
    let all = steps(cx, from);
    let n = all.iter().take_while(|c| status(c) == "rejected").count();
    let Some(first) = all.get(n).filter(|_| n > 0) else {
        return Ok(false);
    };
    let from = cx.calls().len();
    let p = problem(cx, number(first, "dt"));
    cx.run(&p)?;
    let again = steps(cx, from);
    if again.first().is_none_or(|c| status(c) == "rejected") {
        return contract("a step accepted after a rejected one is rejected as the first one");
    }
    // The next length may depend on the rejection, so only as long as both
    // runs take the same steps.
    let pairs = all[n..].iter().zip(&again);
    let pairs = pairs.take_while(|(a, b)| {
        let same = |k| number(a, k) == number(b, k);
        same("t") && same("dt") && status(a) == status(b)
    });
    for (a, b) in pairs.filter(|(a, _)| status(a) != "rejected") {
        ensure(new_state(a)? == new_state(b)?, || {
            format!(
                "the step dt = {} at t = {} gives another state in a run with a rejected step before it",
                number(a, "dt"),
                number(a, "t")
            )
        })?;
    }
    Ok(true)
}

/// The state at the end of a run.
fn end_of(cx: &mut Ctx, p: &Table) -> R<Vec<f64>> {
    let from = cx.calls().len();
    cx.run(p)?;
    let all = steps(cx, from);
    match all.iter().rev().find(|c| status(c) != "rejected") {
        Some(c) => {
            let (t, end) = (number(c, "t") + taken(c), number(c, "t_end"));
            ensure((t - end).abs() < 1e-9 * end, || {
                format!("the last recorded step ends at t = {t}, not at {end}")
            })?;
            new_state(c)
        }
        None => contract("no step was accepted"),
    }
}

const HINT: &str = "no [[conformance.cases]] says which order the scheme has, for example \
order = 2, with the params that give it";

/// Runs `f` for every case with an order; one must have it.
fn orders(cx: &mut Ctx, mut f: impl FnMut(&mut Ctx, &Case, f64) -> R) -> R {
    let all: Vec<Case> = cx.cases.clone();
    let mut any = false;
    for case in &all {
        if let Some(order) = case.order {
            any = true;
            f(cx, case, order)?;
        }
    }
    ensure(any, || HINT.into())
}

fn falls(coarse: f64, fine: f64, order: f64, tol: f64, what: &str) -> R {
    // At rounding there is no order left to see.
    if fine < 1e-13 {
        return Ok(());
    }
    let got = (coarse / fine).log2();
    ensure(coarse > fine, || {
        format!("{what}: the error does not fall: {coarse:.3e}, then {fine:.3e}")
    })?;
    within((got - order).abs(), tol, || {
        format!("{what}: the order {got:.3} against {order}")
    })
}

fn order_ode(cx: &mut Ctx) -> R {
    let tol = cx.tol(0.2, 0.5);
    orders(cx, |cx, case, order| {
        let name = ode(cx);
        let exact = match name {
            "decay" => (-1.0f64).exp(),
            _ => 3.0f64.cos(),
        };
        let (coarse, fine) = halved(|n| {
            let mut p = small(cx, case, name, 1.0 / f64::from(n));
            outputs(&mut p, &[1.0]);
            let u = end_of(cx, &p)?;
            Ok(largest(&u.iter().map(|u| u - exact).collect::<Vec<_>>()))
        })?;
        falls(coarse, fine, order, tol, name)?;
        if name == "decay" {
            return Ok(());
        }
        damped(cx, case, order, tol)
    })
}

/// `u'' + 0.6 u' + 9 u = 0` from 1 at rest: a scheme may have its order only
/// without a damping term.
fn damped(cx: &mut Ctx, case: &Case, order: f64, tol: f64) -> R {
    let w = (9.0f64 - 0.09).sqrt();
    let exact = (-0.3f64).exp() * (w.cos() + 0.3 / w * w.sin());
    let errors = halved(|n| {
        let mut p = small(cx, case, "oscillation", 1.0 / f64::from(n));
        let form = "dt2(u)*v*dx + 0.6*dt(u)*v*dx + 9*u*v*dx = 0";
        problems::at(&mut p, &["equations"]).insert("weak_form".into(), form.into());
        outputs(&mut p, &[1.0]);
        let u = end_of(cx, &p)?;
        Ok(largest(&u.iter().map(|u| u - exact).collect::<Vec<_>>()))
    });
    match errors {
        Err(Stop::Fail(e)) if refusal(&e) => Ok(()),
        Err(e) => Err(e),
        Ok((coarse, fine)) => falls(coarse, fine, order, tol, "oscillation with damping"),
    }
}

/// The error in the L2 norm at the end of a solution of the pack, whose error
/// in space is zero.
fn error_of(cx: &mut Ctx, case: &Case, name: &str, n: u32) -> R<f64> {
    let p = problems::solution(name, "tri", if name.ends_with("sides") { 4 } else { 1 }, 1);
    let end = p["time"]["end"].as_float().unwrap_or(1.0);
    let p = with(cx, case, p, end / f64::from(n), &[end]);
    cx.measure(&p, "error.l2")
}

fn load(cx: &mut Ctx) -> R {
    let tol = cx.tol(0.2, 0.5);
    let second = max_order(cx) >= 2.0;
    orders(cx, |cx, case, order| {
        let mut name = match second {
            true => "damped_oscillation_with_load",
            false => "decay_with_load",
        };
        let mut errors = halved(|n| error_of(cx, case, name, n));
        if second && matches!(&errors, Err(Stop::Fail(e)) if refusal(e)) {
            // A scheme for u'' alone, which says so.
            name = "oscillation_with_load";
            errors = halved(|n| error_of(cx, case, name, n));
        }
        let (coarse, fine) = errors?;
        falls(coarse, fine, order, tol, &name.replace('_', " "))
    })
}

fn moving_sides(cx: &mut Ctx) -> R {
    let tol = cx.tol(0.2, 0.5);
    let (name, what) = match max_order(cx) >= 2.0 {
        true => ("wave_moving_sides", "the wave equation"),
        false => ("heat_moving_sides", "the heat equation"),
    };
    orders(cx, |cx, case, order| {
        let (coarse, fine) = halved(|n| error_of(cx, case, name, n))?;
        let what = format!("{what} with moving boundary values");
        falls(coarse, fine, order, tol, &what)
    })
}

/// The errors with `n` steps and with twice as many. The order that they
/// show is that of the scheme only for small steps: RK4 on u'' = -9u shows
/// 4.28 from 32 to 64 steps and 4.09 from 128 to 256. A scheme of high order is
/// near rounding by then, so its errors with fewer steps are taken.
fn halved(mut error: impl FnMut(u32) -> R<f64>) -> R<(f64, f64)> {
    let (coarse, fine) = (error(64)?, error(128)?);
    match fine > 1e-10 {
        true => Ok((fine, error(256)?)),
        false => Ok((coarse, fine)),
    }
}

fn order_pde(cx: &mut Ctx) -> R {
    let tol = cx.tol(0.2, 0.5);
    let wave = max_order(cx) >= 2.0;
    orders(cx, |cx, case, order| {
        let mut p = problems::solution("heat_2d", "tri", 4, 1);
        p.remove("expect");
        let end = if wave { 0.4 } else { 0.1 };
        if wave {
            // u'' = laplace(u) from the same start, at rest.
            let form = "dt2(u)*v*dx + inner(grad(u), grad(v))*dx = 0";
            problems::at(&mut p, &["equations"]).insert("weak_form".into(), form.into());
            let start = problems::at(&mut p, &["initial", "u"]);
            start.insert("rate".into(), 0.0.into());
        }
        // The boundary stays at zero in both.
        for b in p
            .get_mut("bc")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            if let Some(b) = b.as_table_mut() {
                b.insert("value".into(), 0.0.into());
            }
        }
        problems::at(&mut p, &["time"]).insert("end".into(), end.into());
        // The error in space is the same in all three and drops out.
        let mut u = Vec::new();
        for n in [64, 128, 256] {
            let q = with(cx, case, p.clone(), end / f64::from(n), &[end]);
            u.push(end_of(cx, &q)?);
        }
        let what = if wave {
            "the wave equation"
        } else {
            "the heat equation"
        };
        let (a, b) = (difference(&u[0], &u[1]), difference(&u[1], &u[2]));
        falls(a, b, order, tol, what)
    })
}

fn bounded(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-6, 1e-5);
    for case in cx.cases.clone().iter().filter(|c| c.a_stable) {
        // Of first order when the module takes it, else a stiff spring.
        for (name, form) in [
            ("decay", "dt(u)*v*dx + 1e6*u*v*dx = 0"),
            ("oscillation", "dt2(u)*v*dx + 1e12*u*v*dx = 0"),
        ] {
            if name == "oscillation" && max_order(cx) < 2.0 {
                continue;
            }
            let mut p = small(cx, case, name, 0.05);
            problems::at(&mut p, &["equations"]).insert("weak_form".into(), form.into());
            let from = cx.calls().len();
            match cx.run(&p) {
                Err(Stop::Fail(e)) if name == "decay" && max_order(cx) >= 2.0 && refusal(&e) => {
                    continue;
                }
                r => r.map(drop)?,
            }
            for c in steps(cx, from).iter().filter(|c| status(c) != "rejected") {
                let u = largest(&new_state(c)?);
                within((u - 1.0).max(0.0), tol, || {
                    format!("{name}: |u| = {u:.3e} at t = {}", number(c, "t") + taken(c))
                })?;
            }
        }
    }
    Ok(())
}

fn caputo(cx: &mut Ctx) -> R {
    let tol = cx.tol(0.2, 0.5);
    orders(cx, |cx, case, order| {
        // D^(1/2) u = -u: u(1) = E_(1/2)(-1) = e erfc(1).
        const EXACT: f64 = 0.427_583_576_155_807;
        let mut e = Vec::new();
        for n in [64, 128] {
            let mut p = small(cx, case, "decay", 1.0 / f64::from(n));
            let form = "dt_frac(u, 0.5)*v*dx + u*v*dx = 0";
            problems::at(&mut p, &["equations"]).insert("weak_form".into(), form.into());
            let u = end_of(cx, &p)?;
            e.push(largest(&u.iter().map(|u| u - EXACT).collect::<Vec<_>>()));
        }
        cx.metrics.insert("caputo.error".into(), e[1]);
        falls(e[0], e[1], order, tol, "the Caputo equation")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The error at t = 1 of a Runge-Kutta scheme with `stages` = `order`
    /// (its stability function is the start of the series of exp) on
    /// u'' = -9u, u(0) = 1, u'(0) = 0.
    fn runge_kutta(order: u32, n: u32) -> f64 {
        let h = 1.0 / f64::from(n);
        let (mut u, mut v) = (1.0, 0.0);
        for _ in 0..n {
            let (mut du, mut dv) = (u, v);
            for k in 1..=order {
                let c = h / f64::from(k);
                (du, dv) = (c * dv, -9.0 * c * du);
                u += du;
                v += dv;
            }
        }
        (u - 3.0f64.cos()).abs()
    }

    #[test]
    fn a_correct_runge_kutta_scheme_shows_its_order() {
        for order in 2..=6 {
            let (a, b) = halved(|n| Ok(runge_kutta(order, n))).unwrap();
            let r = falls(a, b, order.into(), 0.2, "oscillation");
            assert!(r.is_ok(), "order {order}: {} {r:?}", (a / b).log2());
            // And no other.
            let r = falls(a, b, f64::from(order) + 1.0, 0.2, "oscillation");
            assert!(r.is_err() || b < 1e-13, "order {order}: {a:e} {b:e}");
        }
        let steps = [16, 32, 64, 128, 256];
        let e = steps.map(|n| runge_kutta(4, n));
        println!(
            "{:?}",
            e.windows(2)
                .map(|w| (w[0] / w[1]).log2())
                .collect::<Vec<_>>()
        );
    }
}
