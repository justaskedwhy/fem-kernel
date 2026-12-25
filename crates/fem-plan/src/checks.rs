//! Plan-time checks of what the problem file says against what the chosen
//! modules declare in their manifests: `params` and `[geometry]` against the
//! module's schema, boundary conditions and tags, and whether the modules of
//! a pipeline fit each other (spec "Versioning and capability negotiation").

use std::collections::BTreeMap;

use fem_form::{ExprId, NodeKind, Op, WeakForm, derivative};
use fem_host::{CallSpec, Host, ModuleRecord};
use fem_ids::{codes, warnings};
use fem_schema::generated::problem::{BcOn, ProblemFile};
use fem_schema::{Diagnostic, Severity, check_value, closest, is_cut, suggest};
use serde_json::{Map, Value as Json, json};

use crate::diag::Diags;
use crate::lower::Forms;
use crate::resolve::{Pipeline, SlotUse};
use crate::units::{UnitCtx, Val};

/// `params` of every slot against the `[parameters]` of its module, and
/// `[geometry]` against that of the mesher.
pub fn params(doc: &ProblemFile, pipe: &Pipeline, d: &mut Diags) {
    let mut seen = Vec::new();
    for u in pipe.uses() {
        // Slots the kernel made from another one, which has the same params.
        let made = u.slot == "expect.convergence" || u.slot.contains(".quadrature.");
        if made || seen.contains(&&u.slot) {
            continue;
        }
        seen.push(&u.slot);
        let at = format!("{}.params", u.slot);
        against(&u.record.manifest.parameters, &u.params, &u.record, &at, d);
    }
    if let Some(m) = &pipe.mesher {
        let own = &m.record.manifest.geometry;
        against(own, &doc.geometry, &m.record, "geometry", d);
    }
}

/// Checks `given`, the table at `at`, against a schema of `rec`'s manifest.
fn against(
    schema: &Map<String, Json>,
    given: &Map<String, Json>,
    rec: &ModuleRecord,
    at: &str,
    d: &mut Diags,
) {
    let who = rec.label();
    if schema.is_empty() {
        if !given.is_empty() {
            let (table, what) = match at {
                "geometry" => ("geometry", "this table"),
                _ => ("parameters", "the params"),
            };
            let m = format!(
                "{what} of {who} cannot be checked; its manifest declares no [{table}], so it may ignore a misspelled key"
            );
            d.warn(warnings::PLAN_UNCHECKED_PARAMS, at, m);
        }
        return;
    }
    let (schema, given) = (Json::Object(schema.clone()), Json::Object(given.clone()));
    match check_value(&schema, &given, at) {
        Ok(list) => {
            for p in list {
                let x = d.error(p.code, &p.path, format!("{who}: {}", p.message));
                x.suggestion = p.suggestion;
                x.help = p.help.map(|h| match is_cut(&h) {
                    true => format!("{h} (fem modules show {} lists them)", rec.id),
                    false => h,
                });
            }
        }
        // The registry refuses such a manifest, unless the caller made it.
        Err(e) => {
            d.error(codes::HOST_MANIFEST, at, format!("{who}: {e}"));
        }
    }
}

/// Initial values that contradict the boundary values at the start (Check
/// 10, D-036), as far as both are the same everywhere; where a boundary is,
/// and so the rest, only the mesh can say: the run compares those.
pub fn start(doc: &ProblemFile, ucx: &UnitCtx, forms: &Forms, t: f64, d: &mut Diags) {
    // Values that no point changes.
    let fixed = |v: &Val| {
        let at = |x: [f64; 3]| v.at(&x, t);
        let a = at([0.0; 3]);
        let same = [[0.31, 0.72, 0.53], [-1.3, 2.9, 0.17], [7.1, -0.4, -3.7]];
        (a.is_finite() && same.into_iter().all(|x| at(x) == a)).then_some(a)
    };
    for (k, bc) in doc.bc.iter().enumerate() {
        let field = forms.fields.iter().find(|f| f.name == bc.field);
        let (None, Some(f), Some(v)) = (&bc.use_, field, &bc.value) else {
            continue;
        };
        let start = doc.initial.get(&f.name).and_then(|g| g.extra.get("value"));
        let Some(Ok(start)) = start.map(|v| ucx.values(v, f.ncomp)) else {
            continue;
        };
        let one = bc.params.get("component").and_then(Json::as_u64);
        let given = match one {
            None => ucx.values(v, f.ncomp),
            Some(_) => ucx.value(v).map(|v| vec![v]),
        };
        let Ok(given) = given else { continue };
        let first = one.unwrap_or(0) as usize;
        for (i, b) in given.iter().enumerate() {
            let Some((a, b)) = start.get(first + i).and_then(fixed).zip(fixed(b)) else {
                continue;
            };
            if (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs())) {
                continue;
            }
            let name = match f.ncomp {
                1 => f.name.clone(),
                _ => format!("component {} of {}", first + i, f.name),
            };
            let m = format!("{name} is {b} here at the start, t = {t}, but [initial] says {a}");
            let x = d.error(codes::PLAN_INITIAL_CONDITIONS, &format!("bc[{k}].value"), m);
            x.help = Some(
                "make the two equal at the start; a boundary value may change from there with t"
                    .into(),
            );
            break;
        }
    }
}

/// Fields, values and tags of `[[bc]]` and the tags of `[[constraint]]` and
/// the integrals: everything about them that needs no mesh.
pub fn conditions(doc: &ProblemFile, ucx: &UnitCtx, pipe: &Pipeline, forms: &Forms, d: &mut Diags) {
    if pipe.spans.iter().any(|s| s.replaces("bc")) {
        return;
    }
    let tags = Tags::of(doc, pipe);
    let names: Vec<String> = forms.fields.iter().map(|f| f.name.clone()).collect();
    for (k, bc) in doc.bc.iter().enumerate() {
        let p = format!("bc[{k}]");
        let on = match &bc.on {
            BcOn::String(s) => std::slice::from_ref(s),
            BcOn::Array(a) => &a[..],
        };
        for (i, t) in on.iter().enumerate() {
            let at = match &bc.on {
                BcOn::String(_) => format!("{p}.on"),
                BcOn::Array(_) => format!("{p}.on[{i}]"),
            };
            tags.check(t, &at, d);
        }
        let Some(f) = forms.fields.iter().find(|f| f.name == bc.field) else {
            d.no_field(&format!("{p}.field"), &bc.field, &names);
            continue;
        };
        // A module's own business; the kernel checks what it answers.
        if bc.use_.is_some() {
            continue;
        }
        let known = ["component".to_string()];
        for key in bc.params.keys().filter(|k| **k != known[0]) {
            let m =
                format!("unknown key `{key}`: without a module in `use` there is only component");
            let x = d.error(codes::SCHEMA_UNKNOWN_KEY, &format!("{p}.params.{key}"), m);
            x.suggestion = suggest(key, &known).map(|s| format!("did you mean `{s}`?"));
        }
        let Some(v) = &bc.value else {
            let m = "a bc entry needs a value, or a module in `use`";
            d.error(codes::PLAN_MISSING_KEY, &p, m);
            continue;
        };
        let given = match bc.params.get("component") {
            None => ucx.values(v, f.ncomp),
            Some(c) if c.as_u64().is_some_and(|c| (c as usize) < f.ncomp) => {
                ucx.value(v).map(|v| vec![v])
            }
            Some(_) => {
                let at = format!("{p}.params.component");
                let m = format!("component must be 0 to {}", f.ncomp - 1);
                d.error(codes::PLAN_BAD_VALUE, &at, m);
                continue;
            }
        };
        let at = format!("{p}.value");
        match given {
            Ok(v) => {
                ucx.same("the boundary value", v[0].unit(), f.unit, &at, d);
            }
            Err(e) => {
                d.error(codes::PLAN_BAD_VALUE, &at, e);
            }
        }
    }
    for (k, c) in doc.constraint.iter().enumerate() {
        for (n, pair) in c.pairs.iter().enumerate() {
            for t in pair.iter() {
                tags.check(t, &format!("constraint[{k}].pairs[{n}]"), d);
            }
        }
    }
    let at = match (&doc.eigen, &doc.equations) {
        (Some(_), _) => "eigen",
        _ => "equations.weak_form",
    };
    let mut asked: Vec<&String> = forms.measures().flat_map(|m| &m.tags).collect();
    asked.sort();
    asked.dedup();
    for t in asked {
        tags.check(t, at, d);
    }
}

/// Warns about a component that nothing holds: the equations see the field
/// only through its derivatives, so they do not change when a constant is
/// added to it, and no `[[bc]]` fixes the constant.
pub fn free_motion(doc: &ProblemFile, pipe: &Pipeline, forms: &Forms, d: &mut Diags) {
    // The rigid motions of an eigenproblem are solutions like any other, and
    // what a module integrates by itself cannot be seen here.
    if forms.eigen || forms.module.is_some() || pipe.spans.iter().any(|s| s.replaces("bc")) {
        return;
    }
    for f in &forms.fields {
        let used = forms.eqs.iter().any(|e| e.form.trial.contains(&f.name));
        let sees = |e: &crate::lower::Equation| sees_value(&e.form, &f.name);
        if !used || forms.time_order(&f.name) > 0.0 || forms.eqs.iter().any(sees) {
            continue;
        }
        let mut free = vec![true; f.ncomp];
        let mut any = false;
        for bc in doc.bc.iter().filter(|bc| bc.field == f.name) {
            any = true;
            let one = bc.params.get("component").and_then(Json::as_u64);
            match one.filter(|_| bc.use_.is_none()) {
                Some(c) => free
                    .iter_mut()
                    .skip(c as usize)
                    .take(1)
                    .for_each(|x| *x = false),
                None => free.fill(false),
            }
        }
        let free: Vec<usize> = (0..f.ncomp).filter(|c| free[*c]).collect();
        if free.is_empty() {
            continue;
        }
        let name = &f.name;
        let axis = |c: &usize| match "xyz".chars().nth(*c) {
            Some(x) if f.ncomp <= 3 => format!("{x} (component {c})"),
            _ => format!("component {c}"),
        };
        let (what, hold) = if f.ncomp == 1 {
            (format!("a constant added to {name}"), name.clone())
        } else {
            let list = free.iter().map(axis).collect::<Vec<_>>().join(" and ");
            (
                format!("a shift of {name} in {list}"),
                format!("{name} there"),
            )
        };
        let m = format!(
            "nothing holds {name}; {what} changes no equation, so the solution is not unique and the matrix is singular"
        );
        let at = if any { "bc" } else { "equations.weak_form" };
        d.warn(warnings::PLAN_FREE_MOTION, at, m).help =
            Some(format!("fix {hold} on some boundary with a [[bc]]"));
    }
}

/// Does some term change when a constant is added to `field`? In doubt yes.
fn sees_value(form: &WeakForm, field: &str) -> bool {
    /// What a node is to the field.
    #[derive(Copy, Clone, PartialEq)]
    enum Of {
        /// It does not have the field in it.
        None,
        /// The field times a number: its derivatives do not see a constant.
        Plain,
        /// Only derivatives of the field.
        Slope,
        /// Its value depends on the value of the field.
        Value,
    }
    let g = &form.graph;
    // Arguments come before the nodes that use them.
    let mut of: Vec<Of> = Vec::with_capacity(g.len());
    for n in g.nodes() {
        let at = |a: &ExprId| of[a.index()];
        let is = match &n.kind {
            NodeKind::Trial(name) if name == field => Of::Plain,
            NodeKind::Op(op, args) => {
                let most = |k: Of| args.iter().any(|a| at(a) == k);
                let number = |a: &ExprId| matches!(g.node(*a).kind, NodeKind::Const(_));
                let linear = match op {
                    Op::Neg | Op::Restrict(_) => true,
                    Op::Mul => args.iter().any(number),
                    _ => false,
                };
                if most(Of::Value) {
                    Of::Value
                } else if !most(Of::Plain) {
                    if most(Of::Slope) { Of::Slope } else { Of::None }
                } else {
                    match op {
                        Op::Grad | Op::Div | Op::Curl | Op::Jump => Of::Slope,
                        _ if linear => Of::Plain,
                        _ => Of::Value,
                    }
                }
            }
            NodeKind::Time(_, a) if at(a) != Of::None => Of::Value,
            _ => Of::None,
        };
        of.push(is);
    }
    let seen = |t: &fem_form::Term| matches!(of[t.expr.index()], Of::Plain | Of::Value);
    form.terms.iter().any(seen)
}

/// The tags the mesh will have, when the mesher's manifest says so.
struct Tags {
    /// `None`: only the mesh itself can say it.
    known: Option<Vec<String>>,
    who: String,
}

impl Tags {
    /// From `x-tags` in the mesher's `[geometry]` schema: `names` is the key
    /// of the table whose keys are the tags; without that table there are
    /// those of `default`, a list, or lists by the value of another key.
    fn of(doc: &ProblemFile, pipe: &Pipeline) -> Tags {
        let none = Tags {
            known: None,
            who: String::new(),
        };
        let Some(m) = &pipe.mesher else { return none };
        // Another mesh may have other tags.
        let keeps = |t: &SlotUse| t.record.capability("keeps_tags") == Some(&json!(true));
        let other = pipe.spans.iter().any(|s| s.replaces("mesh_transform"));
        let Some(x) = m.record.manifest.geometry.get("x-tags") else {
            return none;
        };
        if other || !pipe.transforms.iter().all(keeps) {
            return none;
        }
        let names = x.get("names").and_then(Json::as_str);
        let given = names.and_then(|n| doc.geometry.get(n)?.as_object());
        let list = |v: &Json| -> Option<Vec<String>> {
            let l = v.as_array()?.iter().filter_map(Json::as_str);
            Some(l.map(str::to_string).collect())
        };
        let default = || -> Option<Vec<String>> {
            let v = x.get("default")?;
            let Some(by) = v.as_object() else {
                return list(v);
            };
            let (key, lists) = by.iter().next()?;
            list(lists.get(doc.geometry.get(key)?.as_str()?)?)
        };
        Tags {
            known: match given {
                Some(t) => Some(t.keys().cloned().collect()),
                None => default(),
            },
            who: m.record.label(),
        }
    }

    fn check(&self, tag: &str, at: &str, d: &mut Diags) {
        let Some(known) = &self.known else { return };
        if known.iter().any(|k| k == tag) || tag.parse::<i32>().is_ok() {
            return;
        }
        let m = format!("tag \"{tag}\" is not one that {} makes here", self.who);
        let x = d.error(codes::PLAN_UNKNOWN_TAG, at, m);
        x.suggestion = suggest(tag, known).map(|s| format!("did you mean \"{s}\"?"));
        x.help = Some(match known.is_empty() {
            true => "it makes no tags".into(),
            false => format!("its tags are {}", closest(tag, known)),
        });
    }
}

/// Settings that ask for something the chosen modules or the problem do not
/// have: they would be accepted and do nothing.
pub fn settings(doc: &ProblemFile, pipe: &Pipeline, forms: &Forms, d: &mut Diags) {
    let asked = doc.output.as_ref().and_then(|o| o.node_ordering.as_deref());
    let known = pipe.orderings.names();
    if let Some(o) = asked.filter(|o| !known.iter().any(|k| k == o)) {
        let m = format!("there is no node ordering {o:?}");
        let x = d.error(codes::PLAN_BAD_VALUE, "output.node_ordering", m);
        x.help = Some(format!(
            "it can be {}, or one from a file in [mesh] node_orderings",
            known.join(", ")
        ));
        return;
    }
    for w in pipe.writers.iter().filter(|_| asked.is_some()) {
        let own = w.record.capability("node_ordering").and_then(Json::as_str);
        let asked = asked.unwrap_or_default();
        if let Some(own) = own.filter(|o| *o != asked) {
            let m = format!(
                "{} takes meshes in the {own} node ordering (capability node_ordering), not {asked}",
                w.record.label()
            );
            let x = d.error(codes::PLAN_PORT_MISMATCH, "output.node_ordering", m);
            x.help = Some("leave the key out: every writer then gets the ordering it takes".into());
        }
    }
    let on = doc.failure.as_ref().and_then(|f| f.on_numerical);
    let retry = on.is_some_and(|o| o.to_string() == "retry_smaller_dt");
    if retry && pipe.integrator.is_none() {
        let m = "retry_smaller_dt needs a [time_integrator], whose steps can be repeated with a smaller dt";
        d.error(codes::PLAN_UNUSED_KEY, "failure.on_numerical", m);
    }
    // A timeout is for the calls of a module (D-081).
    let no_module = |t: bool, u: bool| t && !u;
    let mut alone = Vec::new();
    for (k, bc) in doc.bc.iter().enumerate() {
        if no_module(bc.timeout.is_some(), bc.use_.is_some()) {
            alone.push(format!("bc[{k}]"));
        }
    }
    let eq = doc.equations.as_ref();
    if eq.is_some_and(|e| no_module(e.timeout.is_some(), e.use_.is_some())) {
        alone.push("equations".into());
    }
    for at in alone {
        let m = "timeout limits the calls of a module, and there is no module in `use` here";
        d.error(codes::PLAN_UNUSED_KEY, &format!("{at}.timeout"), m);
    }
    // Slots by name: which others a module asks for shows only in the run.
    let idle = [
        ("linalg.eigen", !forms.eigen),
        ("linalg.default", forms.eigen),
        ("time_integrator", !forms.transient()),
    ];
    for u in pipe.uses() {
        let never = idle.iter().any(|(s, idle)| *idle && u.slot == *s);
        if never && !u.params.is_empty() {
            let m = format!(
                "these params do nothing; this problem never runs {}",
                u.record.label()
            );
            d.warn(warnings::PLAN_IDLE_PARAMS, &format!("{}.params", u.slot), m);
        }
    }
}

/// Do the modules fit each other and the problem? Cell types and orders of
/// the elements, degrees of the quadrature rules, and the kinds of matrices
/// the linear solvers take.
pub fn pairing(pipe: &Pipeline, forms: &Forms, d: &mut Diags) {
    // Two names of one cell, such as quad and quad4, are the same.
    let cells = |u: &SlotUse| -> Vec<String> {
        let l = u.record.capability("cell_types").and_then(Json::as_array);
        let l = l.into_iter().flatten().filter_map(Json::as_str);
        l.map(|n| match pipe.cells.resolve(n) {
            Ok((id, ..)) => pipe.cells.get(id).shape().to_string(),
            Err(_) => n.to_string(),
        })
        .collect()
    };
    let made = pipe.mesher.as_ref().map(|m| (m, cells(m)));
    let fits = |u: &SlotUse, d: &mut Diags| {
        let (Some((m, made)), own) = (&made, cells(u)) else {
            return;
        };
        if made.is_empty() || own.is_empty() || made.iter().any(|c| own.contains(c)) {
            return;
        }
        let m = format!(
            "{} works on {} cells, but {} makes {}",
            u.record.label(),
            own.join(", "),
            m.record.label(),
            made.join(", ")
        );
        d.error(codes::PLAN_PORT_MISMATCH, &u.slot, m);
    };
    let limit = |u: &SlotUse, key: &str| -> u64 {
        // The interface's own default.
        u.record.capability(key).and_then(Json::as_u64).unwrap_or(1)
    };
    for f in &forms.fields {
        let Some(s) = pipe.spaces.get(&f.name) else {
            continue;
        };
        for u in s.element.iter().chain(&s.quadrature) {
            fits(u, d);
        }
        if let Some(u) = &s.element {
            let max = limit(u, "max_order");
            if u64::from(f.degree) > max {
                let m = format!(
                    "{} has elements up to order {max} (capability max_order), the field {} has degree {}",
                    u.record.label(),
                    f.name,
                    f.degree
                );
                let at = format!("fields.{}.space.degree", f.name);
                d.error(codes::PLAN_PORT_MISMATCH, &at, m);
            }
        }
        if let Some(u) = &s.quadrature {
            // Test times trial function; coefficients add to it.
            let (max, need) = (limit(u, "max_degree"), 2 * u64::from(f.degree));
            if need > max {
                let m = format!(
                    "{} has rules up to degree {max} (capability max_degree); the matrices of {}, of degree {}, need at least degree {need}",
                    u.record.label(),
                    f.name,
                    f.degree
                );
                d.error(codes::PLAN_PORT_MISMATCH, &u.slot, m);
            }
        }
    }
    matrices(pipe, forms, d);
}

/// A solver for symmetric matrices only, and a problem whose matrix is not.
/// The matrices themselves are checked again before the solver sees them,
/// which also covers what cannot be said here.
fn matrices(pipe: &Pipeline, forms: &Forms, d: &mut Diags) {
    let slot = match forms.eigen {
        true => "eigen",
        // An explicit step solves with the mass matrix alone.
        false if forms.transient() => return,
        false => "default",
    };
    let Some(u) = pipe.linalg.get(slot) else {
        return;
    };
    if takes_general(&u.record) || forms.module.is_some() {
        return;
    }
    if symmetric(forms) == Some(false) {
        let kinds = matrix_kinds(&u.record);
        let m = format!(
            "{} solves with {} matrices only (capability matrix_kinds), and the matrix of this weak form is not symmetric",
            u.record.label(),
            kinds.join(" and ")
        );
        let x = d.error(codes::PLAN_PORT_MISMATCH, &format!("{}.use", u.slot), m);
        x.help = Some("use a solver for general matrices, such as fem.ref.direct".into());
    }
}

/// Whether the matrices of the forms are symmetric; `None` when that shows
/// only in the run.
pub fn symmetric(forms: &Forms) -> Option<bool> {
    if forms.module.is_some() {
        return None;
    }
    let fields: Vec<(String, usize)> = forms
        .fields
        .iter()
        .map(|f| (f.name.clone(), f.ncomp))
        .collect();
    let value = |name: &str, x: &[f64], out: &mut [f64]| -> bool {
        let Some((_, v)) = forms.coeffs.get(name).filter(|c| c.1.len() == out.len()) else {
            return false;
        };
        out.iter_mut().zip(v).for_each(|(o, v)| *o = v.at(x, 0.0));
        true
    };
    let dims = (forms.symbols.dim.into(), forms.symbols.gdim.into());
    let matrices: Vec<Vec<&fem_form::WeakForm>> = match forms.eigen {
        true => {
            let atoms = forms.eqs.iter().flat_map(|e| &e.time.atoms);
            atoms.map(|a| vec![&a.form]).collect()
        }
        false => vec![forms.eqs.iter().map(|e| &e.form).collect()],
    };
    let all = matrices
        .iter()
        .map(|m| fem_form::symmetric(m, &fields, dims, &value));
    // One that is not decides, whatever is known of the others.
    let all: Vec<Option<bool>> = all.collect();
    match all.contains(&Some(false)) {
        true => Some(false),
        false => all.into_iter().collect::<Option<Vec<_>>>().map(|_| true),
    }
}

/// Asks the mesher whether its params fit each other and the geometry
/// (operation `check`), so that what it cannot mesh is found before the run
/// (D-154).
pub fn mesher(host: &Host, doc: &ProblemFile, pipe: &Pipeline, d: &mut Diags) {
    let Some(m) = &pipe.mesher else {
        return;
    };
    let mine = |p: &str| p.starts_with("mesher") || p.starts_with("geometry");
    let known = |x: &Diagnostic| x.severity == Severity::Error && mine(&x.path);
    if m.record.capability("checks") != Some(&true.into()) || d.list.0.iter().any(known) {
        return;
    }
    let geometry = Json::Object(doc.geometry.clone().into_iter().collect());
    let ask = CallSpec::run("check").param("geometry", geometry);
    let r = host
        .start(&m.module_ref, &m.slot, Json::Object(m.params.clone()))
        .and_then(|id| host.call(id, ask));
    let said = match r {
        Ok(o) => o.result["problems"].clone(),
        Err(e) => {
            d.object(&e, "mesher");
            return;
        }
    };
    for p in said.as_array().into_iter().flatten() {
        let text = |k: &str| p[k].as_str().map(str::to_string);
        let at = text("at").unwrap_or_default();
        let (code, path) = match at.starts_with("geometry") {
            true => (codes::MESHER_GEOMETRY_INVALID, at),
            false if at.is_empty() => (codes::PLAN_BAD_VALUE, "mesher".into()),
            false => (codes::PLAN_BAD_VALUE, format!("mesher.{at}")),
        };
        let what = text("message").unwrap_or_else(|| p.to_string());
        let said = format!("{}: {what}", m.record.label());
        d.error(code, &path, said).help = text("hint");
    }
}

/// The `matrix_kinds` of a solver.
pub fn matrix_kinds(rec: &ModuleRecord) -> Vec<String> {
    let l = rec.capability("matrix_kinds").and_then(Json::as_array);
    let l = l.into_iter().flatten().filter_map(Json::as_str);
    let l: Vec<String> = l.map(str::to_string).collect();
    match l.is_empty() {
        // The interface's default.
        true => vec!["general".into()],
        false => l,
    }
}

/// It takes matrices of every kind.
pub fn takes_general(rec: &ModuleRecord) -> bool {
    matrix_kinds(rec).iter().any(|k| k == "general")
}

/// Warns when a Jacobian needs the derivative of a module's operator that
/// has none, so that finite differences stand in for it (D-086).
pub fn finite_differences(forms: &Forms, d: &mut Diags) {
    if forms.module.is_some() {
        return;
    }
    let mut found: BTreeMap<String, ()> = BTreeMap::new();
    for e in &forms.eqs {
        let form = match forms.transient() {
            true => e.time.rhs.as_ref(),
            false => Some(&e.form),
        };
        for f in form.into_iter().flat_map(|w| {
            let all = forms.fields.iter();
            all.filter_map(|f| derivative(w, &f.name).ok())
        }) {
            for n in f.graph.nodes() {
                if let NodeKind::Op(Op::Fd(name, _), _) = &n.kind {
                    found.insert(name.clone(), ());
                }
            }
        }
    }
    for name in found.into_keys() {
        let m = format!(
            "the operator {name} has no derivative; the Jacobian uses finite differences for it (allow_fd in its manifest), and Newton may converge more slowly"
        );
        d.warn(warnings::FORM_FINITE_DIFFERENCE, "equations.weak_form", m);
    }
}

/// The operators of the equations (D-032, D-139): the modules that provide
/// them take part in the run, and those on the history of a field have one.
pub fn operators(host: &Host, pipe: &Pipeline, forms: &Forms, steps: bool, d: &mut Diags) {
    let at = "equations.weak_form";
    let used = forms.operators();
    let modules = host.registry().modules();
    let all = modules.flat_map(|m| m.operators().map(move |o| (m, o)));
    for (m, o) in all.filter(|(_, o)| used.contains(&o.name)) {
        let there = pipe.providers.iter().any(|u| u.record.id == m.id);
        if o.entry.eval_service.is_some() && !there {
            let e = d.error(
                codes::PLAN_SERVICE_MISSING,
                at,
                format!(
                    "the operator {} is used, but its module takes no part in the problem",
                    o.id
                ),
            );
            e.help = Some(format!(
                "add\n[[service_provider]]\nuse = \"{}@^{}.{}\"",
                m.id, m.version.major, m.version.minor
            ));
        }
        if o.in_time() && !steps {
            d.error(
                codes::PLAN_TIME_SYSTEM,
                at,
                format!(
                    "the operator {} acts on the history of a field, and this problem has no time steps",
                    o.id
                ),
            )
            .help = Some("give [time] an end and a dt0".into());
        }
    }
}
