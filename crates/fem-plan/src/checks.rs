//! Plan-time checks of what the problem file says against what the chosen
//! modules declare in their manifests: `params` and `[geometry]` against the
//! module's schema, boundary conditions and tags, and whether the modules of
//! a pipeline fit each other (spec "Versioning and capability negotiation").

use std::collections::BTreeMap;

use fem_form::{NodeKind, Op, derivative};
use fem_host::{ModuleRecord, Registry};
use fem_ids::{codes, warnings};
use fem_schema::generated::manifest::Operator;
use fem_schema::generated::problem::{BcOn, ProblemFile};
use fem_schema::{check_value, suggest};
use serde_json::{Map, Value as Json, json};

use crate::diag::Diags;
use crate::lower::Forms;
use crate::resolve::{Pipeline, SlotUse};
use crate::units::UnitCtx;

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
                "geometry" => ("geometry", "this table is"),
                _ => ("parameters", "these params are"),
            };
            let m = format!(
                "{who} declares no [{table}] in its manifest, so {what} not checked; the module may ignore keys of it"
            );
            d.warn(codes::PLAN_PROBLEM, at, m);
        }
        return;
    }
    let (schema, given) = (Json::Object(schema.clone()), Json::Object(given.clone()));
    match check_value(&schema, &given, at) {
        Ok(list) => {
            for p in list {
                let x = d.error(p.code, &p.path, format!("{who}: {}", p.message));
                x.suggestion = p.suggestion;
                x.help = p.help;
            }
        }
        // The registry refuses such a manifest, unless the caller made it.
        Err(e) => {
            d.error(codes::HOST_MANIFEST, at, format!("{who}: {e}"));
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
            let m = format!("{} is not an unknown field", bc.field);
            let x = d.error(codes::PLAN_PROBLEM, &format!("{p}.field"), m);
            x.suggestion = suggest(&bc.field, &names).map(|s| format!("did you mean `{s}`?"));
            x.help = Some(format!("the unknowns are {}", names.join(", ")));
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
            d.error(codes::PLAN_PROBLEM, &p, m);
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
                d.error(codes::PLAN_PROBLEM, &at, m);
                continue;
            }
        };
        let at = format!("{p}.value");
        match given {
            Ok(v) => {
                ucx.same("the boundary value", v[0].unit(), f.unit, &at, d);
            }
            Err(e) => {
                d.error(codes::PLAN_PROBLEM, &at, e);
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
        let x = d.error(codes::PLAN_PROBLEM, at, m);
        x.suggestion = suggest(tag, known).map(|s| format!("did you mean \"{s}\"?"));
        x.help = Some(match known.is_empty() {
            true => "it makes no tags".into(),
            false => format!("its tags are {}", known.join(", ")),
        });
    }
}

/// Settings that ask for something the chosen modules or the problem do not
/// have: they would be accepted and do nothing.
pub fn settings(doc: &ProblemFile, pipe: &Pipeline, forms: &Forms, d: &mut Diags) {
    let asked = doc.output.as_ref().and_then(|o| o.node_ordering);
    for w in pipe.writers.iter().filter(|_| asked.is_some()) {
        let own = w.record.capability("node_ordering").and_then(Json::as_str);
        let asked = asked.map(|o| o.to_string()).unwrap_or_default();
        if let Some(own) = own.filter(|o| *o != asked) {
            let m = format!(
                "{} takes meshes in the {own} node ordering (capability node_ordering), not {asked}",
                w.record.label()
            );
            let x = d.error(codes::PLAN_PORT_MISMATCH, "output.node_ordering", m);
            x.help = Some("leave the key out: every writer then gets the ordering it takes".into());
        }
    }
    if let Some(u) = &pipe.formulation {
        if u.record.capability("assembles_global") == Some(&Json::Bool(true)) {
            d.error(
                codes::PLAN_NOT_SUPPORTED,
                "equations.use",
                format!(
                    "{} assembles the global system itself (capability assembles_global), which is not supported yet: formulation/1 has no operation for it",
                    u.record.label()
                ),
            );
        }
    }
    let on = doc.failure.as_ref().and_then(|f| f.on_numerical);
    let retry = on.is_some_and(|o| o.to_string() == "retry_smaller_dt");
    if retry && pipe.integrator.is_none() {
        let m = "retry_smaller_dt needs a [time_integrator], whose steps can be repeated with a smaller dt";
        d.error(codes::PLAN_PROBLEM, "failure.on_numerical", m);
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
                "this problem never runs {}, so its params do nothing",
                u.record.label()
            );
            d.warn(codes::PLAN_PROBLEM, &format!("{}.params", u.slot), m);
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
    let not =
        |m: &Vec<&fem_form::WeakForm>| fem_form::symmetric(m, &fields, dims, &value) == Some(false);
    if matrices.iter().any(not) {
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

/// Refuses operators that say they act on time: the kernel evaluates every
/// operator at the points of a cell (D-032).
pub fn time_operators(reg: &Registry, forms: &Forms, d: &mut Diags) {
    let provided = reg.modules().filter_map(|m| {
        let p = m.manifest.provides.as_ref()?;
        Some(p.operator.iter())
    });
    let on_time = |o: &&Operator| o.class.is_some_and(|c| c.to_string() == "time");
    for o in provided.flatten().filter(on_time) {
        let name = o.name.to_string();
        let used = forms.eqs.iter().any(|e| {
            let mut nodes = e.form.graph.nodes().iter();
            nodes.any(|n| matches!(&n.kind, NodeKind::Op(Op::Ext(x), _) if *x == name))
        });
        if used {
            d.error(
                codes::PLAN_NOT_SUPPORTED,
                "equations.weak_form",
                format!(
                    "the operator {name} acts on time (class = \"time\" in its manifest), which is not supported yet: no service gives it earlier states"
                ),
            );
        }
    }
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
            "the operator {name} has no derivative, so the Jacobian uses finite differences for it (allow_fd in its manifest); Newton may converge more slowly"
        );
        d.warn(warnings::FORM_FINITE_DIFFERENCE, "equations.weak_form", m);
    }
}
