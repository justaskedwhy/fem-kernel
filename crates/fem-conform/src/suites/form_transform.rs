//! `form_transform/1`: weak forms before and after.

use fem_ids::codes;
use serde_json::{Map, Value};
use toml::Table;

use super::Suite;
use crate::ctx::{Ctx, R, Rig, Stop, contract, ensure};
use crate::systems::{assemble, bare, refusal, same, state};
use crate::{Level, Test, always, problems};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.form_transform.001",
        purpose: "The new form passes every check of a form from a problem file, units included",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "A term with another unit than the others, or a name in the new form that the problem does not declare and storage does not either.",
        run: checks,
    },
    Test {
        id: "conform.form_transform.002",
        purpose: "The new form assembles to the same matrices and vectors",
        level: Level::Strict,
        needs: preserves,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "preserves = \"exact\" for a transform that changes the equation, or a term lost on the way.",
        run: preserved,
    },
    Test {
        id: "conform.form_transform.003",
        purpose: "Transforming the result again changes nothing",
        level: Level::Strict,
        needs: idempotent,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "Every call adds a term, also when it is there already.",
        run: twice,
    },
    super::perf("conform.form_transform.004"),
];

fn preserves(cx: &Ctx) -> Result<(), String> {
    match cx.capability("preserves").as_str() {
        Some("exact") => Ok(()),
        _ => Err("preserves is not \"exact\"".into()),
    }
}

fn idempotent(cx: &Ctx) -> Result<(), String> {
    let ok = cx.can("idempotent");
    ok.then_some(()).ok_or("idempotent is false".into())
}

/// A name, the params of the module and the problem.
pub(super) type Problem = (String, Map<String, Value>, Table);

/// The problems of the cases, else those of the pack.
pub(super) fn all_problems(cx: &Ctx) -> R<Vec<Problem>> {
    let mut out = Vec::new();
    for case in &cx.cases {
        if case.problem.is_some() {
            out.push((
                "the case's problem".into(),
                case.params.clone(),
                bare(&cx.problem(case)?),
            ));
            continue;
        }
        for (name, cell) in [
            ("poisson_2d", "tri"),
            ("elasticity_2d", "quad"),
            ("poisson_3d", "tet"),
            ("neo_hookean_2d", "tri"),
            ("heat_2d", "tri"),
        ] {
            let p = problems::solution(name, cell, 2, 1);
            out.push((name.into(), case.params.clone(), bare(&p)));
        }
        // The forms that stand alone, at two orders.
        for f in fem_fixtures::forms() {
            for degree in [1, 2] {
                let p = problems::form(f, "tri", 2, degree);
                let name = format!("{} with order {degree}", f.name);
                out.push((name, case.params.clone(), bare(&p)));
            }
        }
    }
    Ok(out)
}

/// `f` for every problem with the module in its slot, and the module's
/// system. Forms that it does not take are left out, one must be taken.
pub(super) fn each(
    cx: &mut Ctx,
    ty: &str,
    mut f: impl FnMut(&mut Ctx, &str, &Table, &Rig) -> R,
) -> R {
    let (mut taken, mut refused) = (0, None);
    for (name, params, p) in all_problems(cx)? {
        let mut own = p.clone();
        problems::fill(&mut own, ty, &cx.reference(), &params, "");
        let rig = match cx.prepared(&own) {
            Err(Stop::Fail(e)) if refusal(&e) => {
                refused = Some(e);
                continue;
            }
            r => r?,
        };
        taken += 1;
        f(cx, &name, &p, &rig)?;
        cx.done(rig);
    }
    match (taken, refused) {
        (0, Some(e)) => Err(Stop::Fail(e)),
        _ => Ok(()),
    }
}

fn sample(cx: &mut Ctx) -> R {
    each(cx, "form_transform", |_, _, _, _| Ok(()))
}

fn checks(cx: &mut Ctx) -> R {
    // The kernel parses what the module returns like the original.
    each(cx, "form_transform", |_, name, _, rig| {
        let n = rig.engine.system()?.n();
        assemble(rig, 0.0, &state(n))
            .map(drop)
            .map_err(|e| match e {
                Stop::Fail(e) => {
                    let m = format!("{name}: the new form does not assemble: {}", e.message);
                    Stop::Fail(Box::new(fem_schema::ErrorObject { message: m, ..*e }))
                }
                e => e,
            })
    })
}

fn preserved(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-12, 1e-10);
    each(cx, "form_transform", |cx, name, p, rig| {
        let kernel = cx.reference_rig(p)?;
        let u = state(kernel.engine.system()?.n());
        for t in [0.0, 0.37] {
            let what = format!("{name} at t = {t}");
            same(
                &assemble(rig, t, &u)?,
                &assemble(&kernel, t, &u)?,
                tol,
                &what,
            )?;
        }
        Ok(())
    })
}

fn twice(cx: &mut Ctx) -> R {
    let s = cx.sample()?;
    let rig = cx.rig(&cx.cases[0].params.clone())?;
    let runs = s.calls.iter().filter(|c| c.name() == "transform");
    let mut seen = 0;
    for c in runs {
        let Some(first) = c.output("form") else {
            return contract("transform returned no form");
        };
        let spec = fem_host::CallSpec::run("transform").input("form", first.clone());
        let second = rig.output(spec, "form")?;
        seen += 1;
        ensure(second.meta() == first.meta(), || {
            format!(
                "the second result differs:\n{}\n{}",
                first.meta(),
                second.meta()
            )
        })?;
    }
    ensure(seen > 0, || "the module was never called".into())
}
