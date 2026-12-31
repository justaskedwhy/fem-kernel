//! The tests: ten for every module, one file per module type, and the
//! hooks and services a module provides.

pub mod bc;
pub mod common;
pub mod element;
pub mod form_compiler;
pub mod form_transform;
pub mod formulation;
pub mod function_space;
pub mod hook;
pub mod linalg;
pub mod mesh_transform;
pub mod mesher;
pub mod monolithic;
pub mod postprocessor;
pub mod quadrature;
pub mod service;
pub mod time_integrator;
pub mod writer;

use fem_ids::codes;
use toml::Table;

use crate::Test;
use crate::ctx::{Case, Ctx, R, contract, fail, skip};

/// The tests of a module type and the calls its common tests look at.
#[derive(Clone, Copy, Debug)]
pub struct Suite {
    /// Its tests.
    pub tests: &'static [Test],
    /// Makes the usual calls.
    pub sample: fn(&mut Ctx) -> R,
}

/// Every module type with its suite.
pub const SUITES: [(&str, Suite); 15] = [
    ("bc", bc::SUITE),
    ("element", element::SUITE),
    ("form_compiler", form_compiler::SUITE),
    ("form_transform", form_transform::SUITE),
    ("formulation", formulation::SUITE),
    ("function_space", function_space::SUITE),
    ("linalg", linalg::SUITE),
    ("mesh_transform", mesh_transform::SUITE),
    ("mesher", mesher::SUITE),
    ("monolithic", monolithic::SUITE),
    ("postprocessor", postprocessor::SUITE),
    ("provider", hook::SUITE),
    ("quadrature", quadrature::SUITE),
    ("time_integrator", time_integrator::SUITE),
    ("writer", writer::SUITE),
];

/// The suite of a module type.
pub fn of(ty: &str) -> Option<Suite> {
    SUITES.iter().find(|(t, _)| *t == ty).map(|(_, s)| *s)
}

/// Every test there is.
pub fn all() -> impl Iterator<Item = &'static Test> {
    let own = SUITES.iter().flat_map(|(_, s)| s.tests);
    let provided = hook::TESTS.iter().chain(service::TESTS);
    common::TESTS.iter().chain(own).chain(provided)
}

/// Times the usual calls: seconds per operation, the best of three rounds.
pub(crate) fn timings(cx: &mut Ctx) -> R {
    for _ in 0..3 {
        let s = cx.sample_again()?;
        let mut sums = std::collections::BTreeMap::<String, (f64, usize)>::new();
        for c in s.calls.iter().filter(|c| c.method == "run") {
            let e = sums.entry(c.name().to_string()).or_default();
            *e = (e.0 + c.seconds, e.1 + 1);
        }
        for (op, (t, n)) in sums {
            let best = cx.metrics.get(&op).copied().unwrap_or(f64::INFINITY);
            cx.metrics.insert(op.clone(), best.min(t / n as f64));
            cx.metrics.insert(format!("{op}.calls"), n as f64);
        }
    }
    Ok(())
}

/// The timing test of a suite.
pub(crate) const fn perf(id: &'static str) -> Test {
    Test {
        id,
        purpose: "Seconds per call of each operation on the test problems",
        level: crate::Level::Perf,
        needs: crate::always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "Timings never fail; only a call that fails does.",
        run: timings,
    }
}

/// Whether a run measured something for its `[expect]`; an error when that
/// does not hold.
pub(crate) fn expected(o: &fem_exec::Outcome) -> R<bool> {
    let bad = o.expect.iter().filter(|e| !e.passed);
    let bad = bad.map(|e| {
        let (v, w, a) = (e.value, e.expected, e.allowed);
        format!("{} = {v}, expected {w} within {a:.1e}", e.name)
    });
    let bad: Vec<String> = bad.collect();
    match bad.is_empty() {
        true => Ok(!o.expect.is_empty()),
        false => fail(codes::EXPECT_FAILED, bad.join("; ")),
    }
}

/// Runs the problem that `make` gives for each case, and checks its
/// `[expect]`; skips when no case has one.
pub(crate) fn answers(cx: &mut Ctx, make: fn(&Ctx, &Case) -> R<Option<Table>>) -> R {
    let mut any = false;
    for case in cx.cases.clone() {
        let Some(p) = make(cx, &case)? else { continue };
        if p.get("expect")
            .and_then(toml::Value::as_table)
            .is_none_or(Table::is_empty)
        {
            continue;
        }
        if !expected(&cx.run(&p)?)? {
            return contract("the run measured nothing for the [expect] of the case's problem");
        }
        any = true;
    }
    match any {
        true => Ok(()),
        false => skip("no case has a problem with [expect]"),
    }
}

/// Whether the error catalog has `code`.
pub(crate) fn cataloged(code: &str) -> bool {
    let mut all = fem_ids::ERRORS.iter().chain(fem_ids::WARNINGS);
    all.any(|c| c.code.as_str() == code)
}
