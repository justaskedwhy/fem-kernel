//! `bc/1`: boundary values and ties between dofs.

use std::collections::BTreeSet;

use fem_ids::codes;
use fem_space::Constraints;
use serde_json::json;
use toml::Table;

use super::Suite;
use crate::ctx::{Case, Ctx, R, Record, Rig, contract, difference, ensure, largest, skip, within};
use crate::{Level, Test, always, problems};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.bc.001",
        purpose: "Values have a number per point, in the unit of the field, and are finite",
        level: Level::Basic,
        needs: dirichlet,
        expects: codes::HOST_PORT_TYPE,
        causes: "values has the shape of points instead of one row per point, or no unit.",
        run: values,
    },
    Test {
        id: "conform.bc.002",
        purpose: "Values change with time only when time_dependent is declared",
        level: Level::Basic,
        needs: dirichlet,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "The kernel asks a module without time_dependent = true only once.",
        run: in_time,
    },
    Test {
        id: "conform.bc.003",
        purpose: "Constraints set every dof at most once",
        level: Level::Basic,
        needs: ties,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "A corner belongs to two sides and gets a row from each.",
        run: once,
    },
    Test {
        id: "conform.bc.004",
        purpose: "The time derivatives of the values match finite differences",
        level: Level::Strict,
        needs: derivatives,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "derivative = 1 asks for the rate at t, not for the change since the last step.",
        run: rates,
    },
    Test {
        id: "conform.bc.005",
        purpose: "Periodic pairs are one to one",
        level: Level::Strict,
        needs: periodic,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "Points are matched with a tolerance larger than the cells, or corners are tied in a chain.",
        run: pairs,
    },
    super::perf("conform.bc.006"),
    Test {
        id: "conform.bc.007",
        purpose: "The case's problem has its known answer",
        level: Level::Strict,
        needs: always,
        expects: codes::EXPECT_FAILED,
        causes: "Values of the right shape and unit that are wrong; or [expect] in the problem of [[conformance.cases]] has the wrong value.",
        run: |cx| super::answers(cx, |cx, case| problem(cx, case).map(Some)),
    },
];

fn kinds(cx: &Ctx, any: &[&str]) -> Result<(), String> {
    match any.iter().any(|k| cx.has("kinds", k)) {
        true => Ok(()),
        false => Err(format!("kinds has no {}", any.join(" or "))),
    }
}

fn dirichlet(cx: &Ctx) -> Result<(), String> {
    kinds(cx, &["dirichlet"])
}

fn ties(cx: &Ctx) -> Result<(), String> {
    kinds(cx, &["periodic", "multipoint"])
}

fn periodic(cx: &Ctx) -> Result<(), String> {
    kinds(cx, &["periodic"])
}

fn derivatives(cx: &Ctx) -> Result<(), String> {
    match cx.capability("derivatives").as_u64() {
        Some(n) if n > 0 => Ok(()),
        _ => Err("derivatives is 0: the kernel takes differences itself".into()),
    }
}

/// The problem of a case with the module on its boundary conditions; else
/// Laplace's equation on a square.
fn problem(cx: &Ctx, case: &Case) -> R<Table> {
    let mut p = match case.problem {
        Some(_) => cx.problem(case)?,
        None => problems::solution("linear_2d", "tri", 4, 1),
    };
    if case.problem.is_none() {
        p.remove("expect");
    }
    // A problem of its own already says where the module goes.
    let uses = |b: &toml::Value| {
        let u = b.get("use").and_then(toml::Value::as_str).unwrap_or("");
        u.split('@').next() == Some(cx.module.id.as_str())
    };
    let all = p.get("bc").and_then(toml::Value::as_array);
    if !all.is_some_and(|a| a.iter().any(uses)) {
        problems::fill(&mut p, "bc", &cx.reference(), &case.params, "");
    }
    Ok(p)
}

fn each(cx: &mut Ctx, mut f: impl FnMut(&mut Ctx, &Case, &Rig) -> R) -> R {
    for case in cx.cases.clone() {
        let p = problem(cx, &case)?;
        let rig = cx.prepared(&p)?;
        f(cx, &case, &rig)?;
        cx.done(rig);
    }
    Ok(())
}

fn sample(cx: &mut Ctx) -> R {
    each(cx, |_, _, rig| {
        // All the constraints, as each solve reads them.
        rig.engine.system()?.constraints(0.0, 0)?;
        Ok(())
    })
}

fn calls(cx: &Ctx, op: &str) -> Vec<Record> {
    let mut v = cx.calls();
    v.retain(|c| c.name() == op && c.outcome.is_ok());
    v
}

fn values(cx: &mut Ctx) -> R {
    sample(cx)?;
    let n = calls(cx, "values").len();
    // Shape, unit and numbers are the kernel's own checks.
    ensure(n > 0, || "values was never called".into())
}

/// The values a recorded call gives at another time.
fn at(rig: &Rig, c: &Record, t: f64, derivative: Option<u64>) -> R<Vec<f64>> {
    let mut spec = c.spec().param("t", json!(t));
    if let Some(d) = derivative {
        spec = spec.param("derivative", json!(d));
    }
    let o = rig.output(spec, "values")?;
    Ok(o.array("values")?.to_vec()?)
}

/// Some times without a pattern, for functions with a period.
const TIMES: [f64; 3] = [0.0, 0.37, 1.9];

fn in_time(cx: &mut Ctx) -> R {
    let declared = cx.can("time_dependent");
    let mut varies = false;
    for case in cx.cases.clone() {
        let p = problem(cx, &case)?;
        let rig = cx.prepared(&p)?;
        let Some(c) = calls(cx, "values").pop() else {
            return contract("values was never called");
        };
        let first = at(&rig, &c, TIMES[0], None)?;
        for t in &TIMES[1..] {
            varies |= difference(&at(&rig, &c, *t, None)?, &first) > 0.0;
        }
        cx.done(rig);
    }
    ensure(declared || !varies, || {
        "the values change with t, but time_dependent is not declared".into()
    })?;
    if declared && !varies {
        cx.warnings
            .push("time_dependent is declared, but the values did not change with t".into());
    }
    Ok(())
}

/// The constraints the module returned in the calls so far.
fn returned(cx: &Ctx) -> R<Vec<Constraints>> {
    let mut out = Vec::new();
    for c in calls(cx, "constraints") {
        match c.output("constraints") {
            Some(o) => out.push(Constraints::from_pxf(o, "")?),
            None => return contract("the operation constraints returned none"),
        }
    }
    ensure(!out.is_empty(), || {
        "the operation constraints was never called".into()
    })?;
    Ok(out)
}

fn once(cx: &mut Ctx) -> R {
    sample(cx)?;
    for c in returned(cx)? {
        let mut seen = BTreeSet::new();
        for k in 0..c.len() {
            let (dof, masters, _) = c.row(k);
            ensure(seen.insert(dof), || format!("dof {dof} has two rows"))?;
            ensure(!masters.contains(&dof), || {
                format!("dof {dof} is tied to itself")
            })?;
        }
    }
    Ok(())
}

fn rates(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-6, 1e-5);
    const H: f64 = 1e-4;
    let highest = cx.capability("derivatives").as_u64().unwrap_or(0);
    for case in cx.cases.clone() {
        let p = problem(cx, &case)?;
        let rig = cx.prepared(&p)?;
        let Some(c) = calls(cx, "values").pop() else {
            return contract("values was never called");
        };
        for t in &TIMES[1..] {
            for d in 1..=highest {
                let below = (d > 1).then_some(d - 1);
                let near = |h: f64| at(&rig, &c, t + h, below);
                // Fourth order, so that the step can be large.
                let (a, b) = (near(H)?, near(-H)?);
                let (a2, b2) = (near(2.0 * H)?, near(-2.0 * H)?);
                let fd = |k: usize| (8.0 * (a[k] - b[k]) - (a2[k] - b2[k])) / (12.0 * H);
                let fd: Vec<f64> = (0..a.len()).map(fd).collect();
                let got = at(&rig, &c, *t, Some(d))?;
                let scale = largest(&got).max(largest(&a)).max(f64::MIN_POSITIVE);
                within(difference(&got, &fd) / scale, tol, || {
                    format!("derivative {d} at t = {t}")
                })?;
            }
        }
        cx.done(rig);
    }
    Ok(())
}

fn pairs(cx: &mut Ctx) -> R {
    sample(cx)?;
    let mut seen = 0;
    for c in returned(cx)? {
        let slaves: BTreeSet<i32> = (0..c.len()).map(|k| c.row(k).0).collect();
        let mut masters = BTreeSet::new();
        for k in 0..c.len() {
            let (dof, m, w) = c.row(k);
            // Rows with several masters are ties of another kind.
            let ([m], [w]) = (m, w) else { continue };
            seen += 1;
            ensure(!slaves.contains(m), || {
                format!("dof {dof} is tied to {m}, which is tied itself")
            })?;
            ensure(w.abs() == 1.0, || format!("dof {dof} is {w} times dof {m}"))?;
            ensure(masters.insert(*m), || {
                format!("two dofs are tied to dof {m}")
            })?;
        }
    }
    match seen {
        0 => skip("no dof has exactly one master"),
        _ => Ok(()),
    }
}
