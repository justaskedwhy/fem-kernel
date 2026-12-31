//! Tests of the hooks a module answers (`[[provides.hook]]`, D-145), on top
//! of the suite of its type, and the usual calls of a `provider`.

use fem_host::CallSpec;
use fem_host::plugs::vector;
use fem_ids::codes;
use fem_pxf::PxfObject;
use fem_schema::hook::OUTPUT_INTERPOLATE;
use serde_json::json;

use crate::ctx::{Ctx, R, Rig, difference, ensure, fail, within};
use crate::suites::Suite;
use crate::suites::service::{call_all, refused};
use crate::{Level, Test};

/// Modules of type `provider`: only hooks and services.
pub const SUITE: Suite = Suite { tests: &[], sample };

/// `conform.hook.*`.
pub const TESTS: &[Test] = &[
    Test {
        id: "conform.hook.001",
        purpose: "output.interpolate answers with one finite vector for two states and for as many as the module asks for",
        level: Level::Basic,
        needs: interpolates,
        expects: codes::HOST_PORT_TYPE,
        causes: "The module counts on all its states from the first step on, or on rates that only problems of second order have.",
        run: signature,
    },
    Test {
        id: "conform.hook.002",
        purpose: "output.interpolate gives the states themselves at both ends of the step",
        level: Level::Strict,
        needs: interpolates,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The newest state comes first: values is at the end of the step, values[1] at its start.",
        run: ends,
    },
    Test {
        id: "conform.hook.003",
        purpose: "output.interpolate gives constants and straight lines exactly, for steps of any size",
        level: Level::Strict,
        needs: interpolates,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "A formula for steps of one size, or rates taken for changes over the step.",
        run: lines,
    },
];

/// The states the module asks for at the hook.
fn states(cx: &Ctx) -> Option<usize> {
    let h = cx.module.hook(OUTPUT_INTERPOLATE)?;
    Some(h.states as usize)
}

fn interpolates(cx: &Ctx) -> Result<(), String> {
    match states(cx) {
        Some(_) => Ok(()),
        None => Err(format!("the module does not answer {OUTPUT_INTERPOLATE}")),
    }
}

/// Uneven steps back from 1.
fn times(n: usize) -> Vec<f64> {
    let step = |k: usize| [0.3, 0.2, 0.1, 0.25][k % 4];
    let mut t = 1.0;
    let mut all = vec![t];
    for k in 1..n {
        t -= step(k - 1);
        all.push(t);
    }
    all
}

/// The solution and its rate of the tests: a constant and two lines.
fn exact(t: f64) -> ([f64; 3], [f64; 3]) {
    ([2.0, 1.0 - 3.0 * t, 0.5 + t], [0.0, -3.0, 1.0])
}

/// The call for the time `t` with `n` states.
fn call(rig: &Rig, t: f64, n: usize, rates: bool) -> R<CallSpec> {
    let times = times(n);
    let dt: Vec<f64> = times.windows(2).map(|w| w[0] - w[1]).collect();
    let mut spec = CallSpec::run(OUTPUT_INTERPOLATE)
        .param("t", json!(t))
        .param("valid", json!(n))
        .param("dt", json!(dt))
        .param("times", json!(times));
    for (k, t) in times.iter().enumerate() {
        let port = |p: &str| match k {
            0 => p.to_string(),
            _ => format!("{p}[{k}]"),
        };
        let (u, rate) = exact(*t);
        spec = spec.input(&port("values"), vector(rig.alloc(), &u)?.into());
        if rates {
            spec = spec.input(&port("rates"), vector(rig.alloc(), &rate)?.into());
        }
    }
    Ok(spec)
}

fn sample(cx: &mut Ctx) -> R {
    for case in cx.cases.clone() {
        let rig = cx.rig(&case.params)?;
        for n in states(cx).into_iter().flat_map(|n| [2, n]) {
            for rates in [false, true] {
                let _ = rig.call(call(&rig, 0.8, n, rates)?);
            }
        }
        call_all(cx, &rig)?;
        cx.done(rig);
    }
    Ok(())
}

/// Asks for the solution at `share` of the step, for each case and number of
/// states, without and with rates; a module may refuse one of the two.
fn each(cx: &mut Ctx, share: f64, check: &mut dyn FnMut(f64, &PxfObject) -> R) -> R {
    let most = states(cx).unwrap_or(2).max(2);
    for case in cx.cases.clone() {
        let rig = cx.rig(&case.params)?;
        for n in 2..=most {
            let mut answers = 0;
            for rates in [false, true] {
                let back = times(n);
                let t = back[1] + share * (back[0] - back[1]);
                match rig.call(call(&rig, t, n, rates)?) {
                    Ok(o) => {
                        let Some(u) = o.output("u") else {
                            let m = format!("{OUTPUT_INTERPOLATE} returned no u");
                            return fail(codes::HOST_PORT_TYPE, m);
                        };
                        check(t, u)?;
                        answers += 1;
                    }
                    Err(e) if refused(&e) => {}
                    Err(e) => return Err(e.into()),
                }
            }
            ensure(answers > 0, || {
                format!("{OUTPUT_INTERPOLATE} takes {n} states neither with rates nor without")
            })?;
        }
        cx.done(rig);
    }
    Ok(())
}

fn values(u: &PxfObject) -> R<Vec<f64>> {
    Ok(u.array("values")?.to_vec::<f64>()?)
}

fn signature(cx: &mut Ctx) -> R {
    each(cx, 0.4, &mut |_, u| {
        let u = values(u)?;
        if u.len() != 3 {
            let m = format!("u has {} values, the states have 3", u.len());
            return fail(codes::HOST_PORT_TYPE, m);
        }
        ensure(u.iter().all(|x| x.is_finite()), || {
            format!("u is not finite: {u:?}")
        })
    })
}

fn near(cx: &mut Ctx, shares: &[f64], what: &str) -> R {
    let tol = cx.tol(1e-12, 1e-10);
    for share in shares {
        each(cx, *share, &mut |t, u| {
            let off = difference(&values(u)?, &exact(t).0);
            within(off, tol, || format!("{what} at t = {t}"))
        })?;
    }
    Ok(())
}

fn ends(cx: &mut Ctx) -> R {
    near(cx, &[0.0, 1.0], "the state")
}

fn lines(cx: &mut Ctx) -> R {
    near(cx, &[0.25, 0.5, 0.9], "a constant and lines")
}
