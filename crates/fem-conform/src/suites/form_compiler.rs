//! `form_compiler/1`: compiled kernels against the reference evaluator.

use fem_ids::{codes, warnings};
use fem_schema::ErrorObject;

use super::Suite;
use super::form_transform::{all_problems, each};
use crate::ctx::{Ctx, R, Rig, contract, ensure, innermost, skip};
use crate::systems::{assemble, same, state};
use crate::{Level, Test, always, problems};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.form_compiler.001",
        purpose: "The libraries load through the C ABI and hold the kernels that were asked for",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "The library is not in the folder dir, exports no fem_module_v1, or was built for another processor.",
        run: loads,
    },
    Test {
        id: "conform.form_compiler.002",
        purpose: "Compiled kernels give what the reference evaluator gives, for every form of the pack",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Order of the basis or the coefficients: basis<i> and coef<i> follow the params basis and coefficients. The kernel falls back to its own evaluator in such a case.",
        run: agrees,
    },
    Test {
        id: "conform.form_compiler.003",
        purpose: "Calls from several threads give what one thread gives",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Work arrays that are static in the generated code.",
        run: threads,
    },
    Test {
        id: "conform.form_compiler.004",
        purpose: "The next run finds the kernels in the cache",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "The library is left out of the result, so that the kernel cannot keep it.",
        run: cached,
    },
    super::perf("conform.form_compiler.005"),
];

/// The times to compare at: at 0, a kernel that ignores the time is right.
const TIMES: [f64; 2] = [0.0, 0.37];

/// Kernels compiled, and found in the cache.
fn counts(rig: &Rig) -> (u64, u64) {
    let n = rig.prepared.as_ref().and_then(|p| p.compiled.clone());
    let n = n.unwrap_or_default();
    let of = |k: &str| n[k].as_u64().unwrap_or(0);
    (of("compiled"), of("cached"))
}

/// Why kernels were left to the reference evaluator.
fn fallbacks(rig: &Rig) -> Vec<ErrorObject> {
    let all = rig.host.warnings().into_iter();
    all.filter(|w| w.code.as_str() == warnings::FORM_COMPILER_FALLBACK.0)
        .collect()
}

fn sample(cx: &mut Ctx) -> R {
    each(cx, "form_compiler", |_, _, _, _| Ok(()))
}

/// A refusal is fine for one form, as long as the module takes another.
fn refused(w: &ErrorObject) -> bool {
    let e = innermost(w);
    [codes::MODULE_NOT_IMPLEMENTED.0, codes::FORM_UNSUPPORTED.0].contains(&e.code.as_str())
}

fn loads(cx: &mut Ctx) -> R {
    let (mut made, mut left) = (0, Vec::new());
    each(cx, "form_compiler", |_, _, _, rig| {
        made += counts(rig).0;
        for w in fallbacks(rig) {
            if !refused(&w) {
                return contract(w.message);
            }
            left.push(w.message);
        }
        Ok(())
    })?;
    match (made, left.pop()) {
        // Fine for a module that has just been started with `fem new`.
        (0, Some(w)) => {
            cx.warnings
                .push(format!("no form of the pack was compiled: {w}"));
            Ok(())
        }
        (0, None) => contract(
            "no form of the pack was compiled: cell_types, max_order and kernels leave none",
        ),
        _ => Ok(()),
    }
}

fn agrees(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-10, 1e-8);
    let mut made = 0;
    let mut left = 0;
    each(cx, "form_compiler", |cx, name, p, rig| {
        left += fallbacks(rig).len();
        // The kernel compares each kernel on a few cells before it uses it.
        if let Some(w) = fallbacks(rig).iter().find(|w| !refused(w)) {
            return contract(w.message.clone());
        }
        made += counts(rig).0;
        let kernel = cx.reference_rig(p)?;
        let u = state(kernel.engine.system()?.n());
        for t in TIMES {
            let what = format!("{name} at t = {t}");
            same(
                &assemble(rig, t, &u)?,
                &assemble(&kernel, t, &u)?,
                tol,
                &what,
            )?;
        }
        Ok(())
    })?;
    some(made, left)
}

/// A module that takes none of the forms has nothing to compare.
fn some(made: u64, refused: usize) -> R {
    match (made, refused) {
        (0, 0) => contract(
            "no form of the pack was compiled: cell_types, max_order and kernels leave none",
        ),
        (0, _) => skip("the module compiles no form of the pack"),
        _ => Ok(()),
    }
}

fn threads(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-13, 1e-11);
    let (mut made, mut left) = (0, 0);
    for (name, params, mut p) in all_problems(cx)? {
        if cx.cases.iter().all(|c| c.problem.is_none()) {
            let dim = if name.ends_with("3d") { 3 } else { 2 };
            let (cell, n) = if dim == 3 { ("tet", 4) } else { ("tri", 24) };
            problems::mesh(&mut p, cell, n, false);
        }
        problems::fill(&mut p, "form_compiler", &cx.reference(), &params, "");
        let many = cx.prepared_with(&p, 4)?;
        let one = cx.prepared_with(&p, 1)?;
        made += counts(&many).0;
        left += fallbacks(&many).len();
        let u = state(one.engine.system()?.n());
        for t in TIMES {
            let what = format!("{name} at t = {t}");
            same(
                &assemble(&many, t, &u)?,
                &assemble(&one, t, &u)?,
                tol,
                &what,
            )?;
        }
        cx.done(many);
        cx.done(one);
    }
    some(made, left)
}

fn cached(cx: &mut Ctx) -> R {
    let mut all = all_problems(cx)?;
    all.truncate(1);
    let (_, params, mut p) = all.remove(0);
    problems::fill(&mut p, "form_compiler", &cx.reference(), &params, "");
    let [a, b] = cx.prepared_twice(&p)?;
    let ((made, _), (again, found)) = (counts(&a), counts(&b));
    if made == 0 {
        return skip("no kernel was compiled for the first form of the pack");
    }
    ensure(again == made && found == made, || {
        format!("{made} kernels compiled; the next run found {found} in the cache")
    })
}
