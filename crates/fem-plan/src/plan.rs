//! Phases 2 to 6 in order: resolve, check, lower, graph, reserve. Runs no
//! module (D-091) but the form_transform ones, whose result the rest
//! follows from, and a mesher that counts its cells for the memory
//! estimate: `fem check` is this and nothing more.

use std::sync::Arc;

use fem_host::Host;
use fem_ids::codes;
use fem_schema::generated::problem::ProblemFile;
use serde_json::{Value, json};

use crate::checks;
use crate::diag::Diags;
use crate::estimate::{Estimate, estimate};
use crate::expect::{Adapt, Expectations};
use crate::formulation::ModuleForm;
use crate::graph::{self, TaskGraph};
use crate::load::{MemLimit, Problem};
use crate::lower::{self, Forms};
use crate::resolve::{self, NewtonSettings, Pipeline, SlotUse, Times};
use crate::rewrite::Rewriter;
use crate::units::{UnitCtx, Val};

/// Everything a run needs besides the loaded problem.
#[derive(Debug)]
pub struct Plan {
    /// The modules of every slot.
    pub pipe: Pipeline,
    /// The lowered forms, for the mesh's likely dimension.
    pub forms: Forms,
    /// Module operators and macros, to lower again on the real mesh.
    pub names: lower::Names,
    /// The time axis.
    pub times: Option<Times>,
    /// `[nonlinear]` (D-128).
    pub nonlinear: NewtonSettings,
    /// The `[expect]` table.
    pub expect: Expectations,
    /// The `[adapt]` table.
    pub adapt: Option<Adapt>,
    /// What runs, in what order: fem-exec runs from this (D-131).
    pub graph: TaskGraph,
    /// What the run will hold, when the problem file tells.
    pub estimate: Option<Estimate>,
    /// Objects made in shared memory, for modules that are processes.
    pub shared: std::collections::BTreeSet<String>,
    /// plan.json.
    pub json: Value,
}

/// Plans a loaded problem with the modules of `host`, for a run on
/// `cores` cores. Problems go to `d`; `None` when the forms could not be
/// lowered at all.
pub fn plan(
    problem: &Problem,
    host: &Arc<Host>,
    ucx: &UnitCtx,
    cores: usize,
    d: &mut Diags,
) -> Option<Plan> {
    // Phase 2 and 3: resolve and check.
    let pipe = resolve::resolve(&problem.doc, host, d);
    checks::params(&problem.doc, &pipe, d);
    // Phase 4: lower (for the mesher's dimension; lowered again on the
    // real mesh).
    let (coeffs, tables) = lower::coefficients(&problem.doc, ucx, d);
    let ops = lower::module_ops(host.registry(), ucx);
    let mut macros: Vec<(String, String)> = problem
        .doc
        .macros
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for u in pipe.uses() {
        macros.extend(
            u.record
                .manifest
                .macros
                .iter()
                .map(|(k, v)| (k.clone(), v.clone())),
        );
    }
    macros.sort();
    let rewriter = Rewriter::start(host, &pipe.form_transforms, d);
    let formulation = pipe.formulation.as_ref().and_then(|u| {
        let m = ModuleForm::new(&u.record);
        m.map_err(|e| {
            d.error(
                codes::PLAN_PROBLEM,
                "equations.use",
                format!("{}: {e}", u.record.label()),
            )
        })
        .ok()
    });
    if let Some(m) = &formulation {
        if !m.writes.is_empty() && !m.is_asked() {
            d.warn(
                fem_ids::warnings::PLAN_STATE_KEPT,
                "equations.use",
                format!(
                    "{} stays as it starts; {} is not asked for new values, because it has no term rest",
                    m.writes.join(", "),
                    m.label
                ),
            );
        }
    }
    let names = lower::Names {
        formulation,
        ops,
        macros,
        tables,
        rewriter: rewriter.map(Arc::new),
    };
    let facts = checks::mesher(host, &problem.doc, ucx, &pipe, d);
    // Lowered for the mesh's likely dimension now and again on the real mesh:
    // the first dimension in which the forms make sense; if there is none,
    // the messages of the first one.
    let lower_in = |dim: u8| {
        let mut d = Diags::new(d.sources.clone());
        let fields = lower::field_defs(&problem.doc, &pipe.uses(), ucx, dim, &mut d);
        let doc = &problem.doc;
        let forms = lower::lower(doc, ucx, &fields, &coeffs, &names, dim, dim, &mut d);
        (d, forms)
    };
    let dims = mesher_dims(&pipe, &problem.doc);
    let first = lower_in(dims[0]);
    let (tried, forms) = if first.0.has_errors() {
        let mut others = dims[1..].iter().map(|n| lower_in(*n));
        others.find(|t| !t.0.has_errors()).unwrap_or(first)
    } else {
        first
    };
    for x in tried.list.0 {
        d.list.push(x);
    }
    let forms = forms?;
    let stepped = forms.stepped();
    let times = resolve::times(&problem.doc, ucx, stepped, d);
    if problem.doc.time.is_none() && !stepped {
        checks::no_time(&problem.doc, ucx, &forms, d);
    }
    let bc_varies = problem.doc.bc.iter().any(|b| {
        b.value
            .as_ref()
            .and_then(|v| ucx.values(v, UnitCtx::components(v)).ok())
            .is_some_and(|v| v.iter().any(Val::depends_on_t))
    }) || pipe.bcs.iter().any(|u| {
        let c = u.record.capability("time_dependent");
        c.and_then(serde_json::Value::as_bool) == Some(true)
    });
    resolve::check_forms(
        &problem.doc,
        host,
        ucx,
        &pipe,
        &forms,
        times.as_ref(),
        bc_varies,
        d,
    );
    checks::conditions(&problem.doc, ucx, &pipe, &forms, d);
    facts.regions(&problem.doc, &pipe, (&forms, ucx), d);
    d.degrees = forms.degrees(facts.simplices());
    facts.points(&pipe, ucx, d);
    checks::unused_coefficients(&problem.doc, &pipe, &names, d);
    if let Some(t) = &times {
        checks::start(&problem.doc, ucx, &forms, t.start, d);
    }
    checks::free_motion(&problem.doc, &pipe, &forms, d);
    checks::pairing(&pipe, &forms, &facts.cells, d);
    checks::settings(&problem.doc, &pipe, &forms, d);
    checks::unused_tables(&problem.doc, &forms, d);
    checks::finite_differences(&forms, d);
    checks::operators(host, &pipe, &forms, times.is_some(), d);
    if let Some(s) = pipe.solver().filter(|_| problem.resume) {
        let m = format!(
            "{} solves on its own; there is no checkpoint to go on from",
            s.slot.record.label()
        );
        d.error(codes::PLAN_SPAN, &s.slot.slot, m);
    }
    let nonlinear = resolve::newton(&problem.doc, &forms, d);

    let unknowns: Vec<_> = forms
        .fields
        .iter()
        .map(|f| (f.name.clone(), f.unit, f.ncomp))
        .collect();
    let modules: Vec<String> = pipe
        .postprocessors
        .iter()
        .map(|u| u.short().to_string())
        .collect();
    let eigen = forms.eigen.then(|| forms.eigen_unit()).flatten();
    let expect = Expectations::read(
        &problem.doc,
        ucx,
        &unknowns,
        &modules,
        times.as_ref(),
        eigen,
        d,
    );

    let adapt = Adapt::read(&problem.doc, &pipe, &forms, d);

    // Phase 5: the graph, with the core grants (D-091).
    let graph = graph::build(&graph::Inputs {
        pipe: &pipe,
        forms: &forms,
        times: times.as_ref(),
        study: expect.study.as_ref(),
        adapt: adapt.as_ref(),
        resume: problem.resume,
        cores,
    });
    let mut json = plan_json(problem, &pipe, &forms, times.as_ref(), &graph, cores);
    let shared = graph.shared(&|slot| {
        let all = pipe.uses();
        let u = all.into_iter().find(|u| u.slot == slot)?;
        host.planned_tier(&u.record)
    });
    json["memory"]["shared"] = json!(shared);
    // How far [adapt] gets shows only in the run: the first mesh counts.
    let study = expect.study.as_ref().filter(|_| adapt.is_none());
    let mut estimate = estimate(
        host,
        &problem.doc.geometry,
        ucx.length_unit(),
        &pipe,
        &forms,
        study,
        dims[0],
    );
    if let (Some(e), Some(t)) = (&mut estimate, &times) {
        e.keep_outputs(t, !pipe.writers.is_empty());
    }
    if let Some(e) = &estimate {
        json["memory"]["estimate"] = e.json();
    }
    if !forms.stepped() && !forms.eigen {
        json["nonlinear"] = json!({
            "rtol": nonlinear.rtol, "atol": nonlinear.atol,
            "max_iterations": nonlinear.max_iterations,
            "line_search": nonlinear.line_search, "jacobian_every": nonlinear.jacobian_every,
        });
    }
    Some(Plan {
        pipe,
        forms,
        names,
        times,
        nonlinear,
        expect,
        adapt,
        graph,
        estimate,
        shared,
        json,
    })
}

/// The dimensions the mesh may have, likeliest first. The mesh itself says it
/// in the end; before that a named shape or the mesher's `dims` do.
fn mesher_dims(pipe: &Pipeline, doc: &ProblemFile) -> Vec<u8> {
    match doc.geometry.get("shape").and_then(|s| s.as_str()) {
        Some("interval") => return vec![1],
        Some("square" | "rectangle") => return vec![2],
        Some("cube" | "box") => return vec![3],
        _ => {}
    }
    let of = |m: &SlotUse| -> Vec<u64> {
        m.record
            .capability("dims")
            .and_then(|v| Some(v.as_array()?.iter().filter_map(Value::as_u64).collect()))
            .unwrap_or_default()
    };
    let known = pipe.mesher.as_ref().map(of).unwrap_or_default();
    let mut dims: Vec<u8> = [2u8, 3, 1]
        .into_iter()
        .filter(|d| known.is_empty() || known.contains(&u64::from(*d)))
        .collect();
    if dims.is_empty() {
        dims.push(2);
    }
    dims
}

fn plan_json(
    problem: &Problem,
    pipe: &Pipeline,
    forms: &Forms,
    times: Option<&Times>,
    graph: &TaskGraph,
    cores: usize,
) -> Value {
    let s = &problem.settings;
    let system = |ts: &fem_form::TimeSystem| {
        let atoms: Vec<Value> = ts
            .atoms
            .iter()
            .map(|a| json!({"order": a.order, "terms": a.terms, "form": a.form.text()}))
            .collect();
        json!({"atoms": atoms, "rhs": ts.rhs.as_ref().map(|r| r.text()), "densities": ts.densities.len()})
    };
    let equations: Vec<Value> = forms
        .eqs
        .iter()
        .map(
            |e| json!({"field": e.key, "weak_form": e.form.text(), "time_system": system(&e.time)}),
        )
        .filter(|_| forms.module.is_none())
        .collect();
    let fields: Vec<Value> = forms
        .fields
        .iter()
        .map(|f| {
            let kind = if f.aux { "aux" } else { "unknown" };
            json!({"name": f.name, "kind": kind, "components": f.ncomp, "degree": f.degree, "units": f.unit.canonical()})
        })
        .chain(forms.points.iter().map(|f| {
            json!({"name": f.name, "kind": "qp_state", "components": f.ncomp, "degree": f.degree, "units": f.unit.canonical()})
        }))
        .collect();
    json!({
        "plan_version": 2,
        "problem": {"path": problem.path.display().to_string(), "hash": problem.hash.to_hex()},
        "stages": pipe.stages.iter().map(|(s, by)| json!({"stage": s, "by": by})).collect::<Vec<_>>(),
        "modules": pipe.uses().iter().map(|u| json!({
            "slot": u.slot, "stage": u.stage, "module": u.record.label(),
            "hash": u.record.hash.to_hex(), "params": u.params,
        })).collect::<Vec<_>>(),
        "fields": fields,
        "forms": {
            "weak_form": forms.text(),
            "jacobian": lower::jacobian_text(forms),
            "equations": equations,
            "orders": forms.orders,
            "classical": forms.classical(),
            "nonlinear": forms.nonlinear,
            "linear": forms.linear,
            "operators": forms.operators(),
        },
        "time": times.map(|t| json!({
            "start": t.start, "end": t.end, "dt0": t.dt0, "max_rejects": t.max_rejects,
            "outputs": t.outputs, "every_steps": t.every_steps,
            "checkpoint_every": t.checkpoint_every, "checkpoint_steps": t.checkpoint_steps,
        })),
        "graph": graph::to_json(graph),
        "memory": {
            "budget": match s.budget {
                MemLimit::Bytes(b) => json!(b),
                MemLimit::Percent(p) => json!(format!("{p}%")),
            },
            "estimate": Value::Null,
        },
        "grants": {
            "cores": cores, "scheduler_threads": 1, "io_threads": s.io_threads,
            "stages": graph.walk().iter().map(|n| json!({
                "id": n.id.to_string(), "name": n.name, "stage": n.stage, "cores": n.grant,
            })).collect::<Vec<_>>(),
        },
    })
}
