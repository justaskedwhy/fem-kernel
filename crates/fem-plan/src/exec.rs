//! Phases 2 to 8 in order, and the scheduler: the mesh stage, the system,
//! the stationary Newton loop or the time loop (D-099 to D-103), outputs,
//! checkpoints and the report. One scheduler thread (the caller's) makes
//! every module call and submits every kernel task (D-052, D-053).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use fem_host::{CallSpec, Host, HostConfig, ModulesLock, Registry, UnitsCheck, UpdatePolicy};
use fem_ids::{ObjectId, codes, warnings};
use fem_mesh::{Mesh, RefCellRegistry};
use fem_pxf::PxfObject;
use fem_runtime::{Determinism, Runtime, RuntimeConfig};
use fem_schema::ErrorObject;
use fem_store::{Owner, Store, StoreConfig};
use fem_units::Unit;
use serde_json::{Value, json};

use crate::diag::Diags;
use crate::engine::{Engine, LinalgSlot, Res, store_err};
use crate::expect::{ExpectResult, Expectations, Level, Quantity, Vary};
use crate::load::Problem;
use crate::lower::{self, Forms};
use crate::resolve::{self, Pipeline, SlotUse, Times};
use crate::runfolder::{RunFolder, rfc3339};
use crate::system::System;
use crate::units::{UnitCtx, Val};
use crate::{Outcome, OutputRecord, PlanOptions, Status};

/// One output kept in the store until the report (D-079: it may spill).
struct Kept {
    name: String,
    t: f64,
    step: u64,
    id: ObjectId,
}

struct Run {
    opts: PlanOptions,
    problem: Problem,
    folder: RunFolder,
    ucx: UnitCtx,
    host: Arc<Host>,
    eng: Arc<Engine>,
    pipe: Pipeline,
    forms: Forms,
    times: Option<Times>,
    d: Diags,
    errors: Vec<ErrorObject>,
    kept: Vec<Kept>,
    /// Module operators and macros, for lowering on the real mesh.
    ops: Vec<fem_form::OpSig>,
    macros: Vec<(String, String)>,
    expect: Expectations,
    expect_results: Vec<ExpectResult>,
    /// State and time at the end of the current level.
    last: Option<(Vec<f64>, f64)>,
    levels: Vec<Level>,
    steps: u64,
    started: String,
    clock: Instant,
    plan: Value,
    stats: BTreeMap<&'static str, Value>,
}

fn mesher_dim(pipe: &Pipeline) -> u8 {
    pipe.mesher
        .as_ref()
        .and_then(|m| m.record.capability("dims"))
        .and_then(|v| v.as_array().and_then(|a| a.first()).and_then(Value::as_u64))
        .map(|d| d.clamp(1, 3) as u8)
        .unwrap_or(2)
}

/// Runs the phases after Load. `dry` = `fem check`.
pub fn drive(opts: PlanOptions, problem: Problem, folder: RunFolder, dry: bool) -> Outcome {
    let file = crate::load::display_name(&problem.path);
    let mut d = Diags::new(&file, &problem.text);
    let started = rfc3339();
    let clock = Instant::now();
    let _ = folder.write("problem.toml", problem.text.as_bytes());
    let s = &problem.settings;
    let ucx = match UnitCtx::new(problem.doc.units.as_ref()) {
        Ok(u) => u,
        Err(e) => {
            d.error(codes::UNITS_SYNTAX, "units", e);
            return finish_failed(opts, problem, folder, d, started, dry);
        }
    };
    // Runtime: one shared pool, two I/O threads (D-052, D-071, D-073).
    let mut rc = match s.threads {
        Some(n) => RuntimeConfig::with_cores(n),
        None => RuntimeConfig::auto(),
    };
    rc.io_threads = s.io_threads.min(rc.cores.max(1)).max(1);
    if s.deterministic {
        rc.determinism = Determinism::Full { chunk: 1024 };
    }
    let rt = match Runtime::new(rc) {
        Ok(r) => r,
        Err(e) => {
            d.error(e.code(), "runtime", e.to_string());
            return finish_failed(opts, problem, folder, d, started, dry);
        }
    };
    let project = opts.project();
    let mut sc = StoreConfig::new(folder.path("spill"), project.join(".fem").join("cache"));
    sc.limit = s.budget;
    let store = match Store::new(sc) {
        Ok(st) => st,
        Err(e) => {
            d.error(e.code(), "memory", e.to_string());
            return finish_failed(opts, problem, folder, d, started, dry);
        }
    };
    let grant = rt.budget_cores();
    let mut eng = Engine::new(rt.clone(), store, grant);
    // Modules (D-087): --module-dir, [modules] search_path, then the
    // standard places.
    let mut extra = opts.module_dirs.clone();
    extra.extend(s.search_path.iter().cloned());
    let sp = crate::tools::search_path(&project, &extra, opts.isolated);
    let registry = match Registry::scan(&sp) {
        Ok(r) => r,
        Err(errs) => {
            for e in errs {
                d.object(&e, "modules");
            }
            Registry::from_records(Vec::new())
        }
    };
    let lock_path = project.join("modules.lock");
    let lock = match ModulesLock::load(&lock_path) {
        Ok(l) => Some(l),
        Err(e) => {
            d.object(&e, "modules");
            None
        }
    };
    if lock_path.exists() {
        if let Ok(b) = std::fs::read(&lock_path) {
            let _ = folder.write("modules.lock", &b);
        }
    }
    let mut hc = HostConfig::new(folder.root.clone());
    hc.dev = s.dev;
    hc.lock = lock;
    hc.update = UpdatePolicy::parse(&s.update).unwrap_or(UpdatePolicy::Locked);
    hc.batch_max_entries = s.batch_max_entries;
    hc.threads = grant as u32;
    hc.units_check = match ucx.check {
        crate::units::Check::Error => UnitsCheck::Error,
        crate::units::Check::Warn => UnitsCheck::Warn,
        crate::units::Check::Off => UnitsCheck::Off,
    };
    // Rates and times in the run's time unit.
    if let Some(e) = problem.doc.time.as_ref().and_then(|t| t.end.as_ref()) {
        if let Ok((_, u)) = ucx.time(e) {
            eng.time_unit = u;
        }
    }
    let eng = Arc::new(eng);
    let host = Arc::new(Host::new(hc, registry, rt, eng.alloc.clone()));
    if let Err(e) = crate::services::register(&host, &eng) {
        d.object(&e, "");
    }

    // Phase 2 and 3: resolve and check.
    let pipe = resolve::resolve(&problem.doc, &host, &mut d);
    {
        let mut g = eng.linalg.lock().unwrap_or_else(|e| e.into_inner());
        for (n, u) in &pipe.linalg {
            g.insert(
                n.clone(),
                LinalgSlot {
                    module_ref: u.module_ref.clone(),
                    params: u.params.clone(),
                    instance: None,
                    setup: None,
                    setups: 0,
                    solves: 0,
                },
            );
        }
    }
    // Phase 4: lower (for the mesher's dimension; lowered again on the
    // real mesh).
    let dim = mesher_dim(&pipe);
    let coeffs = lower::coefficients(&problem.doc, &ucx, &mut d);
    let field = lower::field_def(&problem.doc, &ucx, dim, &mut d);
    let ops = lower::module_ops(host.registry(), &ucx);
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
    let forms = field.as_ref().and_then(|f| {
        lower::lower(
            &problem.doc,
            &ucx,
            f,
            &coeffs,
            &ops,
            &macros,
            dim,
            dim,
            &mut d,
        )
    });
    let Some(forms) = forms else {
        return finish_failed(opts, problem, folder, d, started, dry);
    };
    let transient = forms.max_order > 0.0 || !forms.time.densities.is_empty();
    let times = resolve::times(&problem.doc, &ucx, transient, &mut d);
    let bc_varies = problem.doc.bc.iter().any(|b| {
        b.value
            .as_ref()
            .and_then(|v| ucx.value(v).ok())
            .is_some_and(|v| v.depends_on_t())
    });
    resolve::check_forms(
        &problem.doc,
        &ucx,
        &pipe,
        &forms,
        times.as_ref(),
        bc_varies,
        &mut d,
    );

    let expect = Expectations::read(
        &problem.doc,
        &ucx,
        &[(
            forms.field.name.clone(),
            forms.field.unit,
            forms.field.ncomp,
        )],
        times.as_ref(),
        &mut d,
    );

    // Phase 5 and 6: graph and reserve.
    let graph = crate::graph::build(&pipe, &forms, times.as_ref());
    let plan = plan_json(&problem, &pipe, &forms, times.as_ref(), &graph, &eng, s);
    let _ = folder.write(
        "plan.json",
        serde_json::to_string_pretty(&plan)
            .unwrap_or_default()
            .as_bytes(),
    );
    for w in host.warnings() {
        d.warn(crate::diag::static_code(&w.code), "", w.message.clone());
    }
    let mut run = Run {
        opts,
        problem,
        folder,
        ucx,
        host,
        eng,
        pipe,
        forms,
        times,
        d,
        errors: vec![],
        kept: vec![],
        ops,
        macros,
        expect,
        expect_results: vec![],
        last: None,
        levels: vec![],
        steps: 0,
        started,
        clock,
        plan,
        stats: BTreeMap::new(),
    };
    let deny = run.opts.deny_warnings && run.d.list.counts().1 > 0;
    if run.d.has_errors() || deny {
        if deny {
            run.d.error(
                codes::PLAN_PROBLEM,
                "",
                "warnings are errors (--deny-warnings)",
            );
        }
        return run.finish(Status::PlanFailed, dry);
    }
    if dry {
        return run.finish(Status::Planned, true);
    }
    // Phase 7: execute.
    let status = match run.execute() {
        Ok(s) => s,
        Err(e) => {
            let st = Status::of_error(&e);
            run.errors.push(e);
            st
        }
    };
    let status = match status {
        Status::Ok => run.check_expectations(),
        s => s,
    };
    run.host.shutdown_all();
    // Phase 8: report.
    let status = match run.write_results() {
        Ok(()) => status,
        Err(e) => {
            run.errors.push(e);
            if status == Status::Ok {
                Status::KernelFailed
            } else {
                status
            }
        }
    };
    run.finish(status, false)
}

fn finish_failed(
    opts: PlanOptions,
    problem: Problem,
    folder: RunFolder,
    d: Diags,
    started: String,
    dry: bool,
) -> Outcome {
    let rec = json!({
        "run_version": 1,
        "run_id": folder.id,
        "kernel": {"version": env!("CARGO_PKG_VERSION"), "kernel_api": fem_host::KERNEL_API},
        "problem": {"path": problem.path.display().to_string(), "hash": problem.hash.to_hex(), "overrides": problem.overrides},
        "started": started,
        "finished": rfc3339(),
        "status": "plan_failed",
        "exit_code": 1,
        "dry_run": dry,
        "errors": d.notes(fem_schema::Severity::Error).iter().map(|(c, m)| json!({"code": c, "message": m})).collect::<Vec<_>>(),
        "warnings": d.notes(fem_schema::Severity::Warning).iter().map(|(c, m)| json!({"code": c, "message": m})).collect::<Vec<_>>(),
    });
    let _ = folder.write(
        "run.json",
        serde_json::to_string_pretty(&rec)
            .unwrap_or_default()
            .as_bytes(),
    );
    let _ = opts;
    Outcome {
        status: Status::PlanFailed,
        run_dir: Some(folder.root.clone()),
        diags: d,
        errors: vec![],
        warnings: vec![],
        expect: vec![],
        plan: None,
        record: Some(rec),
        outputs: vec![],
        steps: 0,
    }
}

fn plan_json(
    problem: &Problem,
    pipe: &Pipeline,
    forms: &Forms,
    times: Option<&Times>,
    graph: &crate::graph::TaskGraph,
    eng: &Engine,
    s: &crate::load::Settings,
) -> Value {
    let ts = &forms.time;
    let atoms: Vec<Value> = ts
        .atoms
        .iter()
        .map(|a| json!({"order": a.order, "terms": a.terms, "form": a.form.text()}))
        .collect();
    let classical = ts
        .classical
        .as_ref()
        .map(|c| json!({"M": c.m, "C": c.c, "K": c.k}));
    json!({
        "plan_version": 1,
        "problem": {"path": problem.path.display().to_string(), "hash": problem.hash.to_hex()},
        "stages": pipe.stages.iter().map(|(s, by)| json!({"stage": s, "by": by})).collect::<Vec<_>>(),
        "modules": pipe.uses().iter().map(|u| json!({
            "slot": u.slot, "stage": u.stage, "module": u.record.label(),
            "hash": u.record.hash.to_hex(), "params": u.params,
        })).collect::<Vec<_>>(),
        "field": {"name": forms.field.name, "components": forms.field.ncomp, "degree": forms.field.degree, "units": forms.field.unit.canonical()},
        "forms": {
            "weak_form": forms.form.text(),
            "jacobian": forms.jacobian.text(),
            "time_system": {"atoms": atoms, "classical": classical, "rhs": ts.rhs.as_ref().map(|r| r.text()), "densities": ts.densities.len()},
            "nonlinear": forms.nonlinear,
        },
        "time": times.map(|t| json!({
            "start": t.start, "end": t.end, "dt0": t.dt0, "max_rejects": t.max_rejects,
            "outputs": t.outputs, "every_steps": t.every_steps,
            "checkpoint_every": t.checkpoint_every, "checkpoint_steps": t.checkpoint_steps,
        })),
        "graph": crate::graph::to_json(graph),
        "memory": {
            "budget": s.budget,
            "estimate": "sized after the mesh stage (mesh size is known only then): pattern, state, outputs and kernel scratch are reserved before the solve starts",
        },
        "grants": {"cores_per_kernel_task": eng.grant, "scheduler_threads": 1, "io_threads": s.io_threads},
    })
}

impl Run {
    fn cancelled(&self) -> u8 {
        self.opts
            .cancel
            .as_ref()
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(0)
    }

    fn execute(&mut self) -> Res<Status> {
        let mut mesh = self.generate()?;
        for t in self.pipe.transforms.clone() {
            mesh = self.transform(&t, mesh)?;
        }
        let study = self.expect.study.clone();
        let levels = study.as_ref().map_or(1, |s| s.levels);
        let times = self.times.clone();
        for k in 0..levels {
            if k > 0 {
                // The outputs of the finest level are the run's outputs.
                for o in self.kept.drain(..) {
                    let _ = self.eng.store().drop_ref(o.id);
                }
                self.steps = 0;
                match study.as_ref().map(|s| s.vary) {
                    Some(Vary::Dt) => {
                        if let (Some(t), Some(first)) = (&mut self.times, &times) {
                            t.dt0 = first.dt0 / (1u64 << k) as f64;
                        }
                    }
                    _ => {
                        let r = self.pipe.refine.clone().expect("checked");
                        mesh = self.transform(&r, mesh)?;
                    }
                }
            }
            let sys = match self.system(&mesh)? {
                Some(s) => s,
                None => return Ok(Status::PlanFailed),
            };
            let status = if self.times.is_some() {
                self.time_loop(&sys)?
            } else {
                self.stationary(&sys)?
            };
            if status != Status::Ok {
                return Ok(status);
            }
            self.measure(&sys)?;
        }
        Ok(Status::Ok)
    }

    /// Stage mesh: the mesher's mesh as an object.
    fn generate(&mut self) -> Res<Arc<PxfObject>> {
        let m = self.pipe.mesher.clone().expect("checked");
        let id = self
            .host
            .start(&m.module_ref, "mesher", Value::Object(m.params.clone()))?;
        let mut spec = CallSpec::run("generate")
            .param("geometry", Value::Object(self.problem.doc.geometry.clone()));
        spec.stage = Some(fem_ids::StageId::new("mesh"));
        let out = self.host.call(id, spec)?;
        let mesh = mesh_output(&out, &m, "mesh")?;
        // Converted once, here (D-017).
        let from = mesh.meta()["node_ordering"].as_str().unwrap_or("pxf-1");
        if from == "pxf-1" {
            return Ok(mesh);
        }
        fem_mesh::Orderings::builtin()
            .convert(
                &mesh,
                from,
                "pxf-1",
                &RefCellRegistry::builtin(),
                &self.eng.alloc,
            )
            .map(Arc::new)
            .map_err(|e| {
                ErrorObject::new(e.code(), e.to_string())
                    .with_stage("mesh")
                    .with_module(m.record.id.as_str())
            })
    }

    /// Stage mesh_transform: one module over the mesh (D-097).
    fn transform(&mut self, m: &SlotUse, mesh: Arc<PxfObject>) -> Res<Arc<PxfObject>> {
        let id = self
            .host
            .start(&m.module_ref, &m.slot, Value::Object(m.params.clone()))?;
        let mut spec = CallSpec::run("apply").input("mesh", mesh);
        spec.stage = Some(fem_ids::StageId::new("mesh_transform"));
        let out = self.host.call(id, spec)?;
        mesh_output(&out, m, "mesh_transform")
    }

    /// The discretized system on a mesh; `None` after plan errors that
    /// needed the mesh.
    fn system(&mut self, mesh_obj: &PxfObject) -> Res<Option<Arc<System>>> {
        let mesh = Mesh::from_pxf(
            PxfObject::assemble(mesh_obj.header().clone(), mesh_obj.arrays().clone())
                .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?,
            &RefCellRegistry::builtin(),
        )
        .map_err(|e| {
            let m = self.pipe.mesher.as_ref().expect("checked");
            ErrorObject::new(e.code(), e.to_string())
                .with_stage("mesh")
                .with_module(m.record.id.as_str())
        })?;
        let mesh = Arc::new(mesh);
        self.stats.insert("cells", json!(mesh.num_cells()));
        if mesh.length_unit() != self.ucx.length_unit()
            && self.ucx.check != crate::units::Check::Off
        {
            let msg = format!(
                "the mesh is in {} but the problem's length unit is {} (D-015)",
                mesh.length_unit().canonical(),
                self.ucx.length_unit().canonical()
            );
            if self.ucx.check == crate::units::Check::Error {
                return Err(ErrorObject::new(codes::UNITS_MISMATCH, msg).with_stage("mesh"));
            }
            self.host
                .warn(ErrorObject::new(warnings::UNITS_MISMATCH, msg));
        }
        // Lower again on the real dimensions, then the system.
        let mut d = std::mem::take(&mut self.d);
        let forms = lower::lower(
            &self.problem.doc,
            &self.ucx,
            &self.forms.field,
            &self.forms.coeffs,
            &self.ops,
            &self.macros,
            mesh.dim,
            mesh.gdim,
            &mut d,
        );
        let doc = self.problem.doc.clone();
        let sys = forms.and_then(|f| {
            let ucx = UnitCtx::new(doc.units.as_ref()).ok()?;
            let mesh = mesh.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let r = self.eng.par("system", move |ctx| {
                let mut d2 = Diags::default();
                let s = System::build(ctx, mesh, f, &doc, &ucx, &mut d2);
                let _ = tx.send(d2);
                Ok(s.map(Arc::new))
            });
            if let Ok(d2) = rx.recv() {
                for x in d2.list.0 {
                    d.list.push(x);
                }
            }
            r.ok().flatten()
        });
        self.d = d;
        let Some(sys) = sys else {
            return Ok(None);
        };
        if self.d.has_errors() {
            return Ok(None);
        }
        self.stats.insert("dofs", json!(sys.n()));
        self.stats.insert("nnz", json!(sys.pattern.nnz()));
        // Reserve (D-055): the pattern's values, a few vectors and the
        // scratch of the largest plan must fit next to what is live.
        let scratch: u64 = sys
            .plans
            .values()
            .map(|p| p.scratch as u64)
            .max()
            .unwrap_or(0);
        let need = sys.pattern.nnz() as u64 * 8 * 2 + sys.n() as u64 * 8 * 8 + scratch;
        {
            let mut st = self.eng.store();
            match st.reserve(need, Owner::Kernel("solve")) {
                Ok(r) => drop(r),
                Err(e) => {
                    return Err(ErrorObject::new(
                        codes::PLAN_BUDGET,
                        format!(
                            "the solve needs about {need} bytes, which does not fit the budget: {e}"
                        ),
                    )
                    .with_hint("raise --mem or [memory] budget"));
                }
            }
        }
        *self.eng.sys.write().unwrap_or_else(|e| e.into_inner()) = Some(sys.clone());
        Ok(Some(sys))
    }

    /// Measures what `[expect]` asks for at the end of a level.
    fn measure(&mut self, sys: &Arc<System>) -> Res<()> {
        let Some((u, t)) = self.last.take() else {
            return Ok(());
        };
        let mut values = BTreeMap::new();
        for q in self.expect.final_quantities() {
            let v = self.quantity(sys, &q, &u, t)?;
            values.insert(q, v);
        }
        tracing::info!(target: "plan", cells = sys.mesh.num_cells(), dofs = sys.n(), values = ?values, "level done");
        self.levels.push(Level {
            cells: sys.mesh.num_cells(),
            dim: sys.mesh.dim,
            dofs: sys.n(),
            dt: self.times.as_ref().map(|t| t.dt0),
            values,
        });
        self.last = Some((u, t));
        Ok(())
    }

    fn quantity(&self, sys: &Arc<System>, q: &Quantity, u: &[f64], t: f64) -> Res<f64> {
        Ok(match q {
            Quantity::ErrorL2(f) | Quantity::ErrorH1(f) => {
                let exact = self.expect.exact[f].clone();
                let (s, u) = (sys.clone(), u.to_vec());
                let (l2, h1) = self.eng.par("error norm", move |ctx| {
                    crate::norms::errors(ctx, &s.space, &u, &exact, t)
                })?;
                if matches!(q, Quantity::ErrorL2(_)) {
                    l2
                } else {
                    h1
                }
            }
            Quantity::Max(_) => u.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            Quantity::Min(_) => u.iter().copied().fold(f64::INFINITY, f64::min),
            Quantity::NewtonIterations => self
                .stats
                .get("newton_iterations")
                .and_then(Value::as_f64)
                .unwrap_or(f64::NAN),
        })
    }

    /// The `[expect]` checks, after the last level.
    fn check_expectations(&mut self) -> Status {
        let mut at = BTreeMap::new();
        for e in self.expect.entries.clone() {
            if let Some(t) = e.at {
                match self.quantity_at(&e.quantity, t) {
                    Ok(v) => {
                        at.insert(e.name.clone(), v);
                    }
                    Err(e) => self.errors.push(e),
                }
            }
        }
        self.expect_results = self.expect.check(&self.levels, &at);
        if self.expect.study.is_some() {
            let rows: Vec<Value> = self
                .levels
                .iter()
                .map(|l| {
                    let v: serde_json::Map<String, Value> = l
                        .values
                        .iter()
                        .map(|(q, v)| (q.to_string(), json!(v)))
                        .collect();
                    json!({"cells": l.cells, "dofs": l.dofs, "dt": l.dt, "values": v})
                })
                .collect();
            self.stats.insert("convergence", json!(rows));
        }
        let failed: Vec<String> = self
            .expect_results
            .iter()
            .filter(|r| !r.passed)
            .map(|r| r.to_string())
            .collect();
        if failed.is_empty() {
            return Status::Ok;
        }
        self.errors.extend(
            failed
                .into_iter()
                .map(|m| ErrorObject::new(codes::EXPECT_FAILED, m).with_stage("postprocess")),
        );
        Status::ExpectFailed
    }

    /// A quantity of the output written at time `t`.
    fn quantity_at(&self, q: &Quantity, t: f64) -> Res<f64> {
        let sys = self.eng.system()?;
        let k = self
            .kept
            .iter()
            .min_by(|a, b| (a.t - t).abs().total_cmp(&(b.t - t).abs()))
            .ok_or_else(|| ErrorObject::new(codes::EXPECT_FAILED, "the run wrote no output"))?;
        let (id, t) = (k.id, k.t);
        let obj = self
            .eng
            .with_store_ctx("expect", move |st, ctx| st.get(ctx, id).map_err(store_err))?;
        let u = fem_assembly::vector_from_pxf(&obj)
            .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        self.quantity(&sys, q, &u, t)
    }

    fn initial(&self, sys: &System) -> Option<(Val, bool)> {
        let ini = self.problem.doc.initial.get(&sys.forms.field.name)?;
        let v = ini
            .extra
            .get("value")
            .and_then(|v| self.ucx.value(v).ok())?;
        let interp = serde_json::to_value(ini.method).ok() == Some(json!("interpolate"));
        Some((v, interp))
    }

    fn output(&mut self, sys: &System, u: &[f64], t: f64, step: u64) -> Res<()> {
        let name = format!("{}_{:06}", sys.forms.field.name, self.kept.len());
        let obj = self.eng.vector(u, sys.forms.field.unit)?;
        let mut meta = obj.meta().clone();
        meta["t"] = json!(t);
        meta["step"] = json!(step);
        meta["field"] = json!(sys.forms.field.name);
        let obj = fem_assembly::vector_to_pxf(&self.eng.alloc, u, sys.forms.field.unit, meta)
            .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        let id = self.eng.keep(Arc::new(obj), Owner::Kernel("output"))?;
        self.kept.push(Kept { name, t, step, id });
        Ok(())
    }

    fn stationary(&mut self, sys: &Arc<System>) -> Res<Status> {
        let t = self
            .problem
            .doc
            .time
            .as_ref()
            .and_then(|x| x.start.as_ref())
            .and_then(|q| self.ucx.time(q).ok())
            .map(|x| x.0)
            .unwrap_or(0.0);
        let u0 = match self.initial(sys) {
            Some((v, _)) => sys.interpolate(&v, t)?,
            None => vec![0.0; sys.n()],
        };
        let (u, it, res, ok) = self
            .eng
            .newton(&self.host, None, "default", u0, t, 0.0, 1e-10, 25)?;
        self.stats.insert("newton_iterations", json!(it));
        self.stats.insert("newton_residuals", json!(res));
        if !ok {
            return Err(ErrorObject::new(
                codes::NONLINEAR_NOT_CONVERGED,
                format!("Newton did not converge in {it} iterations (residuals {res:?})"),
            )
            .with_stage("solve"));
        }
        self.output(sys, &u, t, 0)?;
        self.last = Some((u, t));
        Ok(Status::Ok)
    }

    fn project(&self, sys: &Arc<System>, v: &Val, t: f64, interp: bool) -> Res<Vec<f64>> {
        let u = if interp {
            sys.interpolate(v, t)?
        } else {
            let s = sys.clone();
            let vv = v.clone();
            let (a, b) = self
                .eng
                .par("project", move |ctx| s.projection_system(ctx, &vv, t))?;
            let a = Arc::new(
                a.to_pxf(&self.eng.alloc, Unit::ONE, true)
                    .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?,
            );
            let b = self.eng.vector(&b, Unit::ONE)?;
            let (x, _) = self
                .eng
                .linalg_solve(&self.host, None, "default", &a, b, None)?;
            fem_assembly::vector_from_pxf(&x)
                .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?
        };
        sys.apply_constraints(&u, t, 0, false)
    }

    fn time_loop(&mut self, sys: &Arc<System>) -> Res<Status> {
        let times = self.times.clone().expect("transient");
        let integ = self.pipe.integrator.clone().expect("checked");
        let t0 = times.start;
        // Initial data (D-036): projected (default) or interpolated; it
        // must match the constraints at t0.
        let (v0, interp) = self
            .initial(sys)
            .ok_or_else(|| ErrorObject::new(codes::PLAN_INITIAL_CONDITIONS, "no initial value"))?;
        for bc in &sys.bcs {
            for x in &bc.points {
                let (a, b) = (v0.at(x, t0), bc.value.at(x, t0));
                if (a - b).abs() > 1e-9 * (1.0 + a.abs().max(b.abs())) {
                    return Err(ErrorObject::new(
                        codes::PLAN_INITIAL_CONDITIONS,
                        format!("the initial value {a} does not match the boundary value {b} at {x:?}, t = {t0} (D-036)"),
                    )
                    .with_stage("solve"));
                }
            }
        }
        let mut u = self.project(sys, &v0, t0, interp)?;
        self.output(sys, &u, t0, 0)?;
        let mut next_out = 1usize;
        let id = self.host.start(
            &integ.module_ref,
            &integ.slot,
            Value::Object(integ.params.clone()),
        )?;
        // TimeSystem is not a PXF object type: like every non-PXF port it
        // travels as a param (fem-host check_ports).
        let mut init = CallSpec::run("init")
            .param("t0", json!(t0))
            .param("t_end", json!(times.end))
            .param("system", time_system(&sys.forms));
        init.stage = Some(fem_ids::StageId::new("solve"));
        self.host.call(id, init)?;
        let exact = integ.record.capability("output").and_then(Value::as_str) == Some("exact");
        let tol = 1e-12 * (times.end - t0).abs().max(1.0);
        let (mut t, mut dt) = (t0, times.dt0);
        let mut rejects = 0u64;
        let mut last_cp = (t0, 0u64);
        let mut cps: Vec<std::path::PathBuf> = Vec::new();
        let unit = sys.forms.field.unit;
        while t < times.end - tol {
            match self.cancelled() {
                0 => {}
                1 => {
                    self.checkpoint(&u, t, dt, &mut cps, times.checkpoint_keep)?;
                    return Ok(Status::Interrupted);
                }
                _ => return Ok(Status::Interrupted),
            }
            let t_next_output = times.outputs.get(next_out).copied().unwrap_or(times.end);
            let state = self.eng.vector(&u, unit)?;
            let stage = self.eng.store().begin_step().map_err(store_err)?;
            let mut spec = CallSpec::run("step")
                .param("t", json!(t))
                .param("dt", json!(dt))
                .param("t_next_output", json!(t_next_output))
                .param("t_end", json!(times.end))
                .input("state", state);
            spec.stage = Some(fem_ids::StageId::new("solve"));
            let out = match self.host.call(id, spec) {
                Ok(o) => o,
                Err(e) => {
                    stage.discard(&mut self.eng.store());
                    let _ = self.checkpoint(&u, t, dt, &mut cps, times.checkpoint_keep);
                    return Err(e);
                }
            };
            let r = if out.result.get("result").is_some() {
                &out.result["result"]
            } else {
                &out.result
            };
            let status = r["status"].as_str().unwrap_or_default().to_string();
            let dt_next = r["dt_next"].as_f64();
            match status.as_str() {
                "accepted" | "stop" => {
                    let taken = r["dt_taken"].as_f64().unwrap_or(dt);
                    let t_new = t + taken;
                    if t_new > times.end + tol {
                        stage.discard(&mut self.eng.store());
                        return Err(ErrorObject::new(
                            codes::STEP_PAST_END,
                            format!(
                                "{} stepped to t = {t_new}, past t_end = {} (D-103)",
                                integ.record.label(),
                                times.end
                            ),
                        )
                        .with_module(integ.record.id.as_str()));
                    }
                    let new = out.output("state_new").cloned().ok_or_else(|| {
                        ErrorObject::new(codes::HOST_PORT_TYPE, "step returned no state_new")
                            .with_module(integ.record.id.as_str())
                    });
                    let new = match new.and_then(|o| {
                        fem_assembly::vector_from_pxf(&o)
                            .map_err(|e| ErrorObject::new(e.code(), e.to_string()))
                    }) {
                        Ok(v) if v.len() == u.len() => v,
                        Ok(v) => {
                            stage.discard(&mut self.eng.store());
                            return Err(ErrorObject::new(
                                codes::HOST_PORT_TYPE,
                                format!("state_new has {} values for {} dofs", v.len(), u.len()),
                            ));
                        }
                        Err(e) => {
                            stage.discard(&mut self.eng.store());
                            return Err(e);
                        }
                    };
                    self.eng.with_store_ctx("commit", move |st, ctx| {
                        stage.commit(st, ctx).map_err(store_err)
                    })?;
                    self.steps += 1;
                    rejects = 0;
                    let prev = std::mem::replace(&mut u, new);
                    // Outputs in (t, t_new] (D-103).
                    while let Some(&o) = times.outputs.get(next_out) {
                        if o > t_new + tol {
                            break;
                        }
                        if (o - t_new).abs() <= tol {
                            self.output(sys, &u, o, self.steps)?;
                        } else if exact {
                            return Err(ErrorObject::new(codes::STEP_OUTPUT_TIME_MISSED, format!("{} declares output = \"exact\" but stepped from {t} to {t_new} over output time {o}", integ.record.label())).with_module(integ.record.id.as_str()));
                        } else if times.interpolate {
                            let w = (o - t) / taken;
                            let ui: Vec<f64> =
                                prev.iter().zip(&u).map(|(a, b)| a + w * (b - a)).collect();
                            self.output(sys, &ui, o, self.steps)?;
                        } else {
                            let (src, ts) = if o - t < t_new - o {
                                (&prev, t)
                            } else {
                                (&u, t_new)
                            };
                            let src = src.clone();
                            self.host.warn(ErrorObject::new(warnings::OUTPUT_SNAPPED, format!("output at t = {o} written from the step at t = {ts} (off_grid = snap, D-103)")));
                            self.output(sys, &src, o, self.steps)?;
                        }
                        next_out += 1;
                    }
                    if let Some(n) = times.every_steps {
                        if self.steps % n == 0 {
                            self.output(sys, &u, t_new, self.steps)?;
                        }
                    }
                    t = t_new;
                    dt = dt_next.unwrap_or(dt);
                    let due = times
                        .checkpoint_steps
                        .is_some_and(|n| self.steps - last_cp.1 >= n)
                        || times
                            .checkpoint_every
                            .is_some_and(|e| t - last_cp.0 >= e - tol);
                    if due {
                        self.checkpoint(&u, t, dt, &mut cps, times.checkpoint_keep)?;
                        last_cp = (t, self.steps);
                    }
                    if status == "stop" {
                        self.stats.insert(
                            "stopped_by_integrator",
                            json!(r.get("reason").cloned().unwrap_or(Value::Null)),
                        );
                        break;
                    }
                }
                "rejected" => {
                    stage.discard(&mut self.eng.store());
                    rejects += 1;
                    if rejects > times.max_rejects {
                        return Err(ErrorObject::new(codes::STEP_REJECTED_TOO_OFTEN, format!("{} rejected {rejects} steps in a row at t = {t} ([time] max_rejects = {})", integ.record.label(), times.max_rejects)).with_module(integ.record.id.as_str()));
                    }
                    dt = dt_next.unwrap_or(dt * 0.5);
                }
                other => {
                    stage.discard(&mut self.eng.store());
                    return Err(ErrorObject::new(
                        codes::STEP_BAD_STATUS,
                        format!(
                            "{} returned status \"{other}\"; expected accepted, rejected or stop",
                            integ.record.label()
                        ),
                    )
                    .with_module(integ.record.id.as_str()));
                }
            }
            if dt <= 0.0 || !dt.is_finite() {
                return Err(ErrorObject::new(
                    codes::STEP_BAD_STATUS,
                    format!("dt_next = {dt} is not a positive number"),
                )
                .with_module(integ.record.id.as_str()));
            }
        }
        self.last = Some((u, t));
        Ok(Status::Ok)
    }

    /// A checkpoint between steps (D-099): the state and every history.
    fn checkpoint(
        &mut self,
        u: &[f64],
        t: f64,
        dt: f64,
        cps: &mut Vec<std::path::PathBuf>,
        keep: usize,
    ) -> Res<()> {
        let sys = self.eng.system()?;
        let dir = self
            .folder
            .path("checkpoints")
            .join(format!("step_{:06}", self.steps));
        let obj = self.eng.vector(u, sys.forms.field.unit)?;
        let id = self.eng.keep(obj, Owner::Kernel("state"))?;
        let d2 = dir.clone();
        self.eng.with_store_ctx("checkpoint", move |st, ctx| {
            let hs = st.history_ids();
            st.checkpoint(ctx, &d2, &[id], &hs).map_err(store_err)
        })?;
        let _ = self.eng.store().drop_ref(id);
        let meta = json!({"t": t, "dt": dt, "step": self.steps, "state": id.0});
        std::fs::write(dir.join("loop.json"), meta.to_string())
            .map_err(|e| ErrorObject::new(codes::STORE_CHECKPOINT, e.to_string()))?;
        cps.push(dir);
        while cps.len() > keep.max(1) {
            let old = cps.remove(0);
            let _ = std::fs::remove_dir_all(old);
        }
        Ok(())
    }

    /// results.h5: every output, one group each, read back from the store
    /// (spilled ones are mapped from their spill files).
    fn write_results(&mut self) -> Res<()> {
        if self.kept.is_empty() {
            return Ok(());
        }
        let path = self.folder.path("results.h5");
        let mut objs = Vec::with_capacity(self.kept.len());
        for k in &self.kept {
            let id = k.id;
            let obj = self
                .eng
                .with_store_ctx("report", move |st, ctx| st.get(ctx, id).map_err(store_err))?;
            let opts = fem_pxf::hdf5::H5Options {
                name: Some(k.name.clone()),
                ..Default::default()
            };
            objs.push((obj, opts));
        }
        let items: Vec<_> = objs.iter().map(|(o, p)| (&**o, p.clone())).collect();
        fem_pxf::hdf5::append_all(&items, &path)
            .map_err(|e| ErrorObject::new(e.code(), e.to_string()))
    }

    fn finish(self, status: Status, dry: bool) -> Outcome {
        for w in self.eng.store().take_warnings() {
            self.host.warn(ErrorObject::new(w.code, w.message));
        }
        let warnings = self.host.warnings();
        let outputs: Vec<OutputRecord> = self
            .kept
            .iter()
            .map(|k| OutputRecord {
                name: k.name.clone(),
                t: k.t,
                step: k.step,
                hash: self
                    .eng
                    .store()
                    .hash_of(k.id)
                    .map(|h| h.to_hex())
                    .unwrap_or_default(),
            })
            .collect();
        let note = |c: &str, m: &str, module: Option<&String>| {
            let mut v = json!({"code": c, "message": m});
            if let Some(m) = module {
                v["module"] = json!(m);
            }
            v
        };
        let mut errs: Vec<Value> = self
            .d
            .notes(fem_schema::Severity::Error)
            .iter()
            .map(|(c, m)| note(c, m, None))
            .collect();
        errs.extend(
            self.errors
                .iter()
                .map(|e| note(e.code.as_str(), &e.message, e.module.as_ref())),
        );
        let mut warns: Vec<Value> = self
            .d
            .notes(fem_schema::Severity::Warning)
            .iter()
            .map(|(c, m)| note(c, m, None))
            .collect();
        warns.extend(
            warnings
                .iter()
                .map(|e| note(e.code.as_str(), &e.message, e.module.as_ref())),
        );
        let (budget, peak) = {
            let st = self.eng.store();
            (st.budget().limit(), st.budget().peak())
        };
        let spill_dir = self.folder.path("spill");
        let spilled: u64 = std::fs::read_dir(&spill_dir)
            .map(|r| {
                r.flatten()
                    .filter_map(|e| e.metadata().ok())
                    .map(|m| m.len())
                    .sum()
            })
            .unwrap_or(0);
        let modules: Vec<Value> = self
            .pipe
            .uses()
            .iter()
            .map(|u| {
                let tier = self
                    .host
                    .instances()
                    .iter()
                    .find(|i| i.record.id == u.record.id)
                    .map(|i| format!("{:?}", i.tier()))
                    .or_else(|| u.record.drivers().first().map(|d| d.tier.to_string()))
                    .unwrap_or_else(|| "T1".into());
                json!({
                    "id": u.record.id.as_str(), "version": u.record.version.to_string(),
                    "hash": u.record.hash.to_hex(), "tier": tier, "slot": u.slot,
                    "license": u.record.license, "interface": format!("{}/1.0", u.record.module_type()),
                    "params": u.params,
                })
            })
            .collect();
        let calls: Vec<Value> = self
            .host
            .call_log()
            .iter()
            .map(|c| {
                let mut v = json!({
                    "call": c.call.0, "module": c.module, "method": c.method,
                    "inputs": c.inputs.iter().cloned().collect::<BTreeMap<_, _>>(),
                    "duration_s": c.duration_s, "ok": c.ok,
                });
                if let Some(s) = &c.stage {
                    v["stage"] = json!(s);
                }
                if let Some(p) = c.parent {
                    v["parent"] = json!(p.0);
                }
                v
            })
            .collect();
        let settings: Vec<Value> = self
            .problem
            .settings
            .list
            .iter()
            .map(|s| json!({"key": s.key, "value": s.value, "source": s.source.name()}))
            .collect();
        let rec = json!({
            "run_version": 1,
            "run_id": self.folder.id,
            "kernel": {"version": env!("CARGO_PKG_VERSION"), "kernel_api": fem_host::KERNEL_API, "pxf": "1.0"},
            "problem": {"path": self.problem.path.display().to_string(), "hash": self.problem.hash.to_hex(), "overrides": self.problem.overrides},
            "started": self.started,
            "finished": rfc3339(),
            "status": status.name(),
            "exit_code": status.exit_code(),
            "dry_run": dry,
            "dev": self.problem.settings.dev,
            "settings": settings,
            "modules": modules,
            "calls": calls,
            "steps": self.steps,
            "outputs": outputs.iter().map(|o| json!({"path": format!("results.h5#/objects/{}", o.name), "step": o.step, "t": o.t, "hash": o.hash})).collect::<Vec<_>>(),
            "memory": {"budget": budget, "peak": peak, "spilled": spilled},
            "expect": self.expect_results.iter().map(ExpectResult::to_json).collect::<Vec<_>>(),
            "warnings": warns,
            "errors": errs,
        });
        // run.json follows schemas/run/1.0.json.
        if let Err(e) = serde_json::from_value::<fem_schema::generated::run::RunRecord>(rec.clone())
        {
            tracing::error!(target: "plan", "run.json does not match its schema: {e}");
        }
        let _ = self.folder.write(
            "run.json",
            serde_json::to_string_pretty(&rec)
                .unwrap_or_default()
                .as_bytes(),
        );
        let linalg: Value = self
            .eng
            .linalg
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(k, s)| (k.clone(), json!({"setups": s.setups, "solves": s.solves})))
            .collect::<serde_json::Map<_, _>>()
            .into();
        let report = json!({
            "status": status.name(),
            "wall_s": self.clock.elapsed().as_secs_f64(),
            "steps": self.steps,
            "memory": {"budget": budget, "peak": peak, "spilled_bytes": spilled},
            "linalg": linalg,
            "stats": self.stats,
            "modules": modules,
            "warnings": warns,
            "errors": errs,
        });
        if !dry {
            let _ = self.folder.write(
                "report.json",
                serde_json::to_string_pretty(&report)
                    .unwrap_or_default()
                    .as_bytes(),
            );
        }
        Outcome {
            status,
            run_dir: Some(self.folder.root.clone()),
            diags: self.d,
            errors: self.errors,
            warnings,
            expect: self.expect_results,
            plan: Some(self.plan),
            record: Some(rec),
            outputs,
            steps: self.steps,
        }
    }
}

/// The `mesh` output of a mesher or a mesh transform.
fn mesh_output(out: &fem_host::CallOutput, m: &SlotUse, stage: &str) -> Res<Arc<PxfObject>> {
    out.output("mesh").cloned().ok_or_else(|| {
        ErrorObject::new(
            codes::HOST_PORT_TYPE,
            format!("{} returned no mesh", m.record.label()),
        )
        .with_stage(stage)
    })
}

/// The TimeSystem for the integrator's init (D-033). There is no PXF
/// schema for it yet, so it goes as a meta-only object `TimeSystem/1.0`:
/// atoms (order, operator name M/C/K, text), the rhs text and flags.
fn time_system(forms: &Forms) -> Value {
    let ts = &forms.time;
    let cv = ts.classical.as_ref();
    let name_of = |i: usize| -> Option<&'static str> {
        let cv = cv?;
        if cv.m == Some(i) {
            Some("M")
        } else if cv.c == Some(i) {
            Some("C")
        } else if cv.k == Some(i) {
            Some("K")
        } else {
            None
        }
    };
    json!({
        "atoms": ts.atoms.iter().enumerate().map(|(i, a)| json!({"order": a.order, "op": name_of(i), "form": a.form.text()})).collect::<Vec<_>>(),
        "rhs": ts.rhs.as_ref().map(|r| r.text()),
        "nonlinear_rhs": forms.nonlinear,
        "densities": ts.densities.len(),
        "classical": cv.is_some(),
        "convention": "sum of atoms + rhs = 0",
        "field": forms.field.name,
    })
}
