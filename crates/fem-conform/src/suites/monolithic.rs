//! `monolithic/1`: a span of stages in one module.

use fem_ids::codes;
use toml::Table;

use super::Suite;
use crate::ctx::{Case, Ctx, R, ensure};
use crate::{Level, Test, always, problems};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.monolithic.001",
        purpose: "What comes out of the span passes the kernel's checks (D-014)",
        level: Level::Basic,
        needs: always,
        expects: codes::HOST_PORT_TYPE,
        causes: "solution has one object per field, in the order of their names, with a row per mesh node. A span that starts with mesh must return the mesh.",
        run: boundary,
    },
    Test {
        id: "conform.monolithic.002",
        purpose: "The problem of its span has its known answer",
        level: Level::Strict,
        needs: always,
        expects: codes::EXPECT_FAILED,
        causes: "Boundary values or coefficients of the problem are not read from params.problem.",
        run: answer,
    },
    super::perf("conform.monolithic.003"),
];

fn problem(cx: &Ctx, case: &Case) -> R<Table> {
    let mut p = match case.problem {
        Some(_) => cx.problem(case)?,
        None => {
            let mut p = problems::solution("poisson_2d", "tri", 8, 1);
            // The error of linear triangles on this mesh, with a margin.
            let e = problems::at(&mut p, &["expect"]);
            let bound: Table = [("value", 0.0), ("atol", 0.06)]
                .map(|(k, v)| (k.to_string(), toml::Value::from(v)))
                .into_iter()
                .collect();
            e.insert("error.l2".into(), bound.into());
            p
        }
    };
    problems::fill(&mut p, "monolithic", &cx.reference(), &case.params, "");
    Ok(p)
}

fn sample(cx: &mut Ctx) -> R {
    for case in cx.cases.clone() {
        let p = problem(cx, &case)?;
        cx.run(&p)?;
    }
    Ok(())
}

fn boundary(cx: &mut Ctx) -> R {
    // Mesh and solution are checked as they come in.
    let s = cx.sample()?;
    let mut runs = s.calls.iter().filter(|c| c.name() == "run");
    ensure(runs.any(|c| c.outcome.is_ok()), || {
        "run was never called".into()
    })
}

fn answer(cx: &mut Ctx) -> R {
    let mut any = false;
    for case in cx.cases.clone() {
        let p = problem(cx, &case)?;
        any |= super::expected(&cx.run(&p)?)?;
    }
    ensure(any, || "the problem of the case has no [expect]".into())
}
