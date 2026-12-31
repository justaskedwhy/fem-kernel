//! `formulation/1`: element matrices, against the weak form of the same
//! equation (D-134).

use fem_exec::system::At;
use fem_ids::codes;
use fem_schema::ErrorObject;
use toml::{Table, Value};

use super::Suite;
use crate::ctx::{Case, Ctx, R, Rig, Stop, contract, difference, ensure, largest, skip, within};
use crate::geo::numbers;
use crate::systems::{
    Assembled, assemble, bare, distorted, interior, refusal, same, skewness, state, weak_form,
};
use crate::{Level, Test, always, problems};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.formulation.001",
        purpose: "Matrices and vectors have the shape of the block, and every number is finite",
        level: Level::Basic,
        needs: always,
        expects: codes::HOST_PORT_TYPE,
        causes: "matrices is (cells, test dofs, trial dofs) and vectors (cells, test dofs); for block.meta.out = \"vector\" the module returned the matrix.",
        run: shapes,
    },
    Test {
        id: "conform.formulation.002",
        purpose: "The matrices are symmetric, as declared",
        level: Level::Basic,
        needs: symmetric,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "symmetric = true in the manifest for an equation with a first derivative, or test and trial functions mixed up.",
        run: symmetry,
    },
    Test {
        id: "conform.formulation.003",
        purpose: "Matrices and vectors are those of the weak form of the same equation",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Everything stands on the left side of = 0, so loads have a minus sign. The derivatives are those on the reference cell: they need jinv.",
        run: reference,
    },
    Test {
        id: "conform.formulation.004",
        purpose: "The new values at the quadrature points are those of the given expressions",
        level: Level::Strict,
        needs: stores,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "New values computed from those of the last Newton iteration instead of the last accepted solution.",
        run: points,
    },
    Test {
        id: "conform.formulation.005",
        purpose: "The operation action is the matrix times the vector",
        level: Level::Strict,
        needs: acts,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "action has the residual instead of the derivative times u.",
        run: action,
    },
    Test {
        id: "conform.formulation.006",
        purpose: "A linear solution is reproduced on a mesh of distorted cells (patch test)",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "detj left out or used once for the whole block, or gradients mapped with the transposed Jacobian.",
        run: patch,
    },
    Test {
        id: "conform.formulation.007",
        purpose: "The matrix is the derivative of the residual, by finite differences",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "A term of the tangent is missing: Newton then still converges, only slowly.",
        run: tangent,
    },
    super::perf("conform.formulation.008"),
];

fn symmetric(cx: &Ctx) -> Result<(), String> {
    let ok = cx.can("symmetric");
    ok.then_some(()).ok_or("symmetric is false".into())
}

fn acts(cx: &Ctx) -> Result<(), String> {
    let ok = cx.can("action");
    ok.then_some(()).ok_or("action is false".into())
}

fn stored(cx: &Ctx) -> Vec<String> {
    let all = cx.module.manifest.storage.iter();
    let all = all.filter(|s| s.kind.to_string() == "qp_state");
    all.map(|s| s.name.clone()).collect()
}

fn stores(cx: &Ctx) -> Result<(), String> {
    match stored(cx).is_empty() {
        true => Err("the manifest has no [[storage]] of the kind qp_state".into()),
        false => Ok(()),
    }
}

/// What the module needs before it can be tested further.
const HINT: &str = "give the module a problem of the same equation written as a weak form: \
[[conformance.cases]] problem = \"conformance/problem.toml\", or name a common one, such as \
form = \"laplace\"";

/// Whether the case says which equation it is.
fn written(case: &Case) -> bool {
    case.problem.is_some() || case.form.is_some()
}

/// A case with its problem; without one, Laplace's equation.
fn of_case(cx: &Ctx, case: &Case) -> R<Table> {
    match written(case) {
        true => cx.problem(case),
        false => Ok(problems::solution("linear_2d", "tri", 4, 1)),
    }
}

/// `p` with the module as its equation. The qp_state fields are then the
/// module's own.
fn formulated(cx: &Ctx, case: &Case, p: &Table) -> R<Table> {
    Ok(answering(cx, case, bare(p)))
}

/// The same with all that the problem says.
pub(super) fn answering(cx: &Ctx, case: &Case, mut p: Table) -> Table {
    problems::fill(&mut p, "formulation", &cx.reference(), &case.params, "");
    if let Some(f) = p.get_mut("fields").and_then(Value::as_table_mut) {
        stored(cx).iter().for_each(|n| drop(f.remove(n)));
    }
    p
}

fn size(rig: &Rig) -> R<usize> {
    Ok(rig.engine.system()?.n())
}

/// A failure of a case, with what the case itself lacks: the numbers alone
/// look like a fault of the module.
fn lacks<T>(cx: &Ctx, case: &Case, r: R<T>) -> R<T> {
    let Err(Stop::Fail(mut e)) = r else {
        return r;
    };
    if !written(case) {
        e.message.push_str(&format!(
            "\nmissing case: no [[conformance.cases]] says which equation the module has, so it \
             was tested on Laplace's equation with one unknown. If it has another one, {HINT}"
        ));
        return Err(Stop::Fail(e));
    }
    if case.dt_name.is_none() && e.code.as_str() == codes::CONFORMANCE_ACCURACY.0 {
        e.message.push_str(&format!(
            "\nthe module was called with dt = {}. If it uses it, name it in the case, for example \
             dt_name = \"step\", and write the weak form and qp_state with that name",
            case.dt
        ));
    }
    let Ok(p) = cx.problem(case) else {
        return Err(Stop::Fail(e));
    };
    let fields = p.get("fields").and_then(Value::as_table);
    let texts = p.get("equations").map(Value::to_string).unwrap_or_default();
    let uses = |name: &str| {
        let word = |c: char| !(c.is_alphanumeric() || c == '_');
        texts.split(word).any(|w| w == name)
    };
    for name in stored(cx) {
        if fields.is_none_or(|f| !f.contains_key(&name)) {
            e.message.push_str(&format!(
                "\nmissing state: the module stores {name:?}, and the problem of the case does not \
                 declare it: add [fields.{name}] with kind = \"qp_state\" and the shape of the \
                 manifest"
            ));
        } else if !uses(&name) {
            e.message.push_str(&format!(
                "\nmissing state: the module stores {name:?}, and the weak form of the case does \
                 not contain it. The test gives it numbers between 1 and 2, so the weak form has \
                 to say what the equation does with the old {name}"
            ));
        }
    }
    Err(Stop::Fail(e))
}

/// The times to compare at: a load that is wrong only later, or missing only
/// at 0, does not show at 0.
const TIMES: [f64; 2] = [0.0, 0.37];

/// Tells the module that the step of the case is being computed at `t`.
fn step(rig: &Rig, case: &Case, t: f64) {
    let dt = case.dt;
    rig.host
        .set_step(Some(fem_host::TimeStep { t, dt, step: 1 }));
}

/// The module's system for every case, assembled at `state` at each of the
/// times.
fn each(cx: &mut Ctx, mut f: impl FnMut(&mut Ctx, &Case, &Rig, f64, Assembled) -> R) -> R {
    for case in cx.cases.clone() {
        let p = of_case(cx, &case)?;
        let p = formulated(cx, &case, &p)?;
        let r = cx.prepared(&p);
        let rig = lacks(cx, &case, r)?;
        for t in TIMES {
            step(&rig, &case, t);
            let a = assemble(&rig, t, &state(size(&rig)?));
            let a = lacks(cx, &case, a)?;
            let r = f(cx, &case, &rig, t, a);
            lacks(cx, &case, r)?;
        }
        cx.done(rig);
    }
    Ok(())
}

fn sample(cx: &mut Ctx) -> R {
    each(cx, |_, _, _, _, _| Ok(()))
}

fn shapes(cx: &mut Ctx) -> R {
    // The kernel checks what each call returns.
    each(cx, |cx, _, _, _, a| {
        let zero = a.matrices.values().all(|m| largest(&m.data) == 0.0);
        ensure(!zero, || "every matrix is zero".into())?;
        let calls = cx.calls();
        let facets = |c: &crate::ctx::Record| c.operation.as_deref() == Some("local_facets");
        if cx.can("facets") && !calls.iter().any(facets) {
            cx.warnings
                .push("facets is declared, but the test problem has no facets with tags".into());
        }
        Ok(())
    })
}

fn symmetry(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-12, 1e-10);
    each(cx, |_, _, _, _, a| {
        for (n, m) in &a.matrices {
            within(skewness(m), tol, || format!("{n} against its transpose"))?;
        }
        Ok(())
    })
}

/// The kernel's own system for a case with a weak form.
fn by_kernel(cx: &mut Ctx, case: &Case) -> R<Option<Rig>> {
    if !written(case) {
        return Ok(None);
    }
    let p = cx.problem(case)?;
    match weak_form(&p) {
        Some(_) => cx.reference_rig(&bare(&p)).map(Some),
        None => contract(format!("the case's problem has no weak form: {HINT}")),
    }
}

fn reference(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-10, 1e-8);
    let mut seen = 0;
    each(cx, |cx, case, _, t, a| {
        let Some(kernel) = by_kernel(cx, case)? else {
            return Ok(());
        };
        let b = assemble(&kernel, t, &state(size(&kernel)?))?;
        seen += 1;
        same(&a, &b, tol, &format!("against the weak form at t = {t}"))
    })?;
    // A form of the pack fits every mesh.
    for case in cx.cases.clone() {
        let Some(form) = case.form.as_deref().and_then(fem_fixtures::form) else {
            continue;
        };
        for (cell, degree) in [("tri", 2), ("quad", 1), ("quad", 2), ("tet", 1), ("hex", 1)] {
            let p = problems::form(form, cell, 2, degree);
            let rig = match cx.prepared(&formulated(cx, &case, &p)?) {
                Err(Stop::Fail(e)) if refusal(&e) => continue,
                r => r?,
            };
            let kernel = cx.reference_rig(&bare(&p))?;
            let u = state(size(&kernel)?);
            for t in TIMES {
                step(&rig, &case, t);
                let (a, b) = match assemble(&rig, t, &u) {
                    Err(Stop::Fail(e)) if refusal(&e) => break,
                    a => (a?, assemble(&kernel, t, &u)?),
                };
                let what = format!("{} on {cell} with order {degree} at t = {t}", form.name);
                same(&a, &b, tol, &what)?;
            }
            cx.done(rig);
            cx.done(kernel);
        }
    }
    ensure(seen > 0, || HINT.into())
}

fn points(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-10, 1e-8);
    let mut left = stored(cx);
    each(cx, |cx, case, rig, t, _| {
        if case.qp_state.is_empty() {
            return Ok(());
        }
        let Some(kernel) = by_kernel(cx, case)? else {
            return Ok(());
        };
        let u = state(size(&kernel)?);
        let (sys, at) = (rig.engine.system()?, u.clone());
        crate::systems::fill_points(rig, &sys)?;
        let new = rig.par(move |ctx| sys.new_points(ctx, At::state(t, &at)))?;
        for (name, expr) in &case.qp_state {
            let Some((_, new)) = new.iter().find(|(n, _)| n == name) else {
                return contract(format!("no new values of {name} were asked for"));
            };
            let sys = kernel.engine.system()?;
            crate::systems::fill_points(&kernel, &sys)?;
            let (n, e, at) = (name.clone(), expr.clone(), u.clone());
            let want = kernel.par(move |ctx| sys.point_values(ctx, &n, &e, At::state(t, &at)))?;
            ensure(want.len() == new.len(), || {
                format!(
                    "{name} has {} numbers, in the weak form's problem {}: give [fields.{name}] \
                     there the degree (space = {{ degree = n }}) that the module's rule has",
                    new.len(),
                    want.len()
                )
            })?;
            within(
                difference(new, &want) / largest(&want).max(1.0),
                tol,
                || format!("the new {name} against {expr} at t = {t}"),
            )?;
            left.retain(|n| n != name);
        }
        Ok(())
    })?;
    ensure(left.is_empty(), || {
        format!(
            "no case says what the new values of {} are: [[conformance.cases]] qp_state = \
             {{ {} = \"<expression>\" }}",
            left.join(", "),
            left[0]
        )
    })
}

fn action(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-12, 1e-10);
    each(cx, |_, _, rig, t, a| {
        let sys = rig.engine.system()?;
        let n = sys.n();
        let u = state(n);
        let x = numbers(n);
        let name = match sys.forms.transient() {
            true => "the derivative of K u - F",
            false => "the Jacobian",
        };
        let want = a.matrices[name].matvec(&x);
        let got = rig.par(move |ctx| {
            let terms = match sys.forms.transient() {
                true => {
                    let k = sys.named.get("K").map(|k| (1.0, k));
                    let j = sys.rhs_jacobian.as_ref().map(|j| (-1.0, j));
                    k.into_iter().chain(j).collect()
                }
                false => vec![(1.0, &sys.jacobian)],
            };
            sys.action(ctx, &terms, &x, At::state(t, &u))
        })?;
        let scale = largest(&want).max(f64::MIN_POSITIVE);
        within(difference(&got, &want) / scale, tol, || {
            "action against matrix times vector".into()
        })
    })
}

fn patch(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-10, 1e-8);
    let mut why = None;
    for case in cx.cases.clone() {
        let own = of_case(cx, &case)?;
        let mut p = bare(&own);
        let first = cx.prepared(&formulated(cx, &case, &p)?)?;
        let dim = first.engine.system()?.mesh.dim;
        cx.done(first);
        distorted(&mut p, dim);
        // The names of the parts of its own mesh are not on this one.
        let (Ok(rig), Ok(kernel)) = (
            cx.prepared(&formulated(cx, &case, &p)?),
            cx.reference_rig(&p),
        ) else {
            why = Some("the problem of the case needs the parts of its own mesh");
            continue;
        };
        let u = affine(&kernel)?;
        step(&rig, &case, 0.0);
        let (a, b) = (assemble(&rig, 0.0, &u)?, assemble(&kernel, 0.0, &u)?);
        let sys = kernel.engine.system()?;
        let mut inner = Vec::new();
        for f in &sys.fields {
            inner.extend(interior(&f.space)?);
        }
        for (n, v) in &a.vectors {
            let size = a.matrices.values().map(|m| largest(&m.data));
            let scale = size.fold(f64::MIN_POSITIVE, f64::max);
            let inside = |v: &[f64]| {
                let v = v.iter().zip(&inner).filter(|(_, i)| **i);
                largest(&v.map(|(v, _)| *v).collect::<Vec<_>>()) / scale
            };
            if inside(&b.vectors[n]) > 1e-12 {
                why = Some("a linear function does not solve the equation of the case");
                continue;
            }
            within(inside(v), tol, || {
                format!("{n} at a linear solution, inside the domain")
            })?;
            why = None;
        }
        cx.done(rig);
        cx.done(kernel);
    }
    why.map_or(Ok(()), skip)
}

/// Every unknown a linear function of the point.
fn affine(rig: &Rig) -> R<Vec<f64>> {
    let sys = rig.engine.system()?;
    rig.par(move |ctx| {
        let mut u = Vec::with_capacity(sys.n());
        for (k, f) in sys.fields.iter().enumerate() {
            let one = f.space.interpolate(ctx, &|x: &[f64; 3], out: &mut [f64]| {
                for (c, o) in out.iter_mut().enumerate() {
                    let c = (c + k) as f64;
                    *o = 0.5 + 0.02 * (1.0 + c) * x[0] - 0.03 * x[1] + 0.01 * (c - 0.5) * x[2];
                }
            });
            u.extend(one.map_err(|e| ErrorObject::new(e.code(), e.to_string()))?);
        }
        Ok(u)
    })
}

fn tangent(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-6, 1e-5);
    const H: f64 = 1e-4;
    each(cx, |_, _, rig, t, a| {
        let u = state(size(rig)?);
        let dir = numbers(u.len());
        let at = |h: f64| -> R<Assembled> {
            let v: Vec<f64> = u.iter().zip(&dir).map(|(u, d)| u + h * 0.01 * d).collect();
            assemble(rig, t, &v)
        };
        let (up, down) = (at(H)?, at(-H)?);
        for (n, (up, down)) in up
            .vectors
            .keys()
            .zip(up.vectors.values().zip(down.vectors.values()))
        {
            let fd = up.iter().zip(down).map(|(a, b)| (a - b) / (2.0 * H * 0.01));
            let fd: Vec<f64> = fd.collect();
            let j = match n.as_str() {
                "the residual" => "the Jacobian",
                _ => "the derivative of K u - F",
            };
            let want = a.matrices[j].matvec(&dir);
            let scale = largest(&want).max(f64::MIN_POSITIVE);
            within(difference(&fd, &want) / scale, tol, || {
                format!("{j} against finite differences of {n}")
            })?;
        }
        Ok::<(), Stop>(())
    })
}
