//! A run from the loaded problem on: plans it, runs the plan's graph and
//! writes the record. The modules below hold what the boxes of the graph
//! do. One scheduler thread (the caller's) makes every module call and
//! submits every kernel task (D-052, D-053).

mod adapt;
mod build;
mod checkpoint;
mod outputs;
mod points;
mod results;
mod solve;
mod span;
mod stages;
mod watch;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use fem_host::{
    CallSpec, Host, HostConfig, ModulesLock, Registry, SearchPath, UnitsCheck, UpdatePolicy,
    list_item,
};
use fem_ids::{ObjectId, codes, warnings};
use fem_mesh::Mesh;
use fem_pxf::PxfObject;
use fem_runtime::{Affinity, Determinism, Runtime, RuntimeConfig};
use fem_schema::ErrorObject;
use fem_shm::HugePages;
use fem_store::{Owner, Store, StoreConfig};
use fem_units::Unit;
use serde_json::{Value, json};

use self::build::Build;
use self::outputs::{Due, Written};
use self::solve::{Loads, TimeLoop};
use self::stages::{NodeRuns, Running};
use crate::engine::{Clock, Engine, LinalgSlot, Newton, Res, store_err};
use crate::expect::{ExpectResult, Level};
use crate::sched::{Flow, Scheduler};
use crate::system::System;
use crate::watchdog::{LastWords, Watchdog, Watched};
use crate::{Outcome, OutputRecord, PlanOptions, Status};
use fem_plan::Plan;
use fem_plan::diag::Diags;
use fem_plan::expect::{Expectations, Quantity};
use fem_plan::files::FileSource;
use fem_plan::graph::{NodeId, TaskGraph};
use fem_plan::load::{MemLimit, Problem, Settings};
use fem_plan::lower::{self, Forms};
use fem_plan::resolve::{Pipeline, SlotUse, Times};
use fem_plan::runfolder::{RunFolder, rfc3339};
use fem_plan::units::{UnitCtx, Val};

fn asm_err(e: fem_assembly::AssemblyError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

fn pxf_err(e: fem_pxf::PxfError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

/// One output. It is in the store until it is in results.h5 (D-167).
struct Kept {
    name: String,
    /// The unknown it holds; `None` for what was derived from them.
    field: Option<usize>,
    t: f64,
    step: u64,
    /// The output time it stands for, when it is not `t`.
    asked: Option<f64>,
    id: ObjectId,
    /// It is still in the store.
    here: bool,
    /// Its hash, once it is written.
    hash: Option<String>,
}

struct Run {
    opts: PlanOptions,
    problem: Arc<Problem>,
    /// What to run, in what order.
    graph: Arc<TaskGraph>,
    folder: RunFolder,
    ucx: Arc<UnitCtx>,
    host: Arc<Host>,
    eng: Arc<Engine>,
    pipe: Pipeline,
    forms: Forms,
    times: Option<Times>,
    d: Diags,
    errors: Vec<ErrorObject>,
    kept: Vec<Kept>,
    /// How many of them are in results.h5.
    saved: usize,
    /// Those among them that are still in the store.
    held: Vec<usize>,
    /// How often results.h5 was written.
    writes: u64,
    /// Files the writers wrote.
    files: Vec<std::path::PathBuf>,
    /// Module operators and macros, for lowering on the real mesh.
    names: lower::Names,
    expect: Expectations,
    adapt: Option<fem_plan::expect::Adapt>,
    /// What `[adapt]` knows of the current mesh and the one before.
    adapting: adapt::Adapting,
    /// Bytes the plan expects the run to hold; 0 when not known.
    estimate: u64,
    expect_results: Vec<ExpectResult>,
    /// Eigenvalues of an eigenvalue problem.
    eigenvalues: Vec<f64>,
    /// Time and scalars of the postprocessors, by output number.
    scalars: BTreeMap<usize, (f64, BTreeMap<String, f64>)>,
    /// Units of them that the modules told, by name.
    scalar_units: BTreeMap<String, String>,
    /// Running postprocessors and writers, by slot name.
    started_slots: BTreeMap<String, fem_host::InstanceId>,
    /// How the run stands; the report takes it over.
    status: Status,
    /// The level of a convergence study, and the one after it.
    level: usize,
    next_level: usize,
    /// dt0 of the first level.
    first_dt: f64,
    /// The mesh in the kernel's node ordering.
    mesh: Option<Arc<PxfObject>>,
    /// The system while its parts are made.
    build: Build,
    /// The solution of the stationary form, and its time.
    u: Vec<f64>,
    t: f64,
    newton: Option<Newton>,
    loads: Loads,
    /// K, M and the free dofs of an eigenvalue problem, then its modes.
    matrices: Option<(Arc<PxfObject>, Arc<PxfObject>, Vec<i32>)>,
    modes: Option<(Arc<PxfObject>, Vec<i32>)>,
    time: Option<TimeLoop>,
    /// What a module that replaces the solve gave, one per field.
    solved: Vec<Arc<PxfObject>>,
    /// Solutions to write, and the outputs the last `output` wrote.
    due: Vec<Due>,
    written: Vec<Written>,
    /// Objects of the graph that are in the store now.
    objects: BTreeMap<&'static str, Vec<ObjectId>>,
    /// Outputs only the report still reads, not hinted yet.
    settled: Vec<ObjectId>,
    /// What every node cost.
    nodes: BTreeMap<NodeId, NodeRuns>,
    /// What the modules kept at the checkpoint resumed from, until they
    /// have it back.
    saved_modules: (PathBuf, Vec<Value>),
    /// The run and the checkpoint `--resume` goes on from.
    resume_from: Option<(PathBuf, PathBuf)>,
    /// The files the problem reads, with their hashes.
    inputs: BTreeMap<String, String>,
    /// What to give `fem run` to go on from this run.
    command: Vec<String>,
    /// The run resumed from, when its results are unverified.
    unverified_start: Option<String>,
    /// State and time at the end of the current level.
    last: Option<(Vec<f64>, f64)>,
    levels: Vec<Level>,
    steps: u64,
    started: String,
    clock: Instant,
    plan: Value,
    stats: BTreeMap<&'static str, Value>,
    /// Nodes that run now, for their memory.
    running: Vec<Running>,
    /// How often the kept results of pure services were of use.
    cached: BTreeMap<String, Arc<crate::pure::Count>>,
    /// Modules that changed since the last run of this problem.
    changed: Vec<Value>,
    /// Looks after the memory of the process.
    watchdog: Option<Watchdog>,
}

/// The runtime as `[runtime]` asks for it (D-071, D-072, D-094).
fn runtime_config(s: &Settings) -> Result<RuntimeConfig, fem_runtime::RuntimeError> {
    let mut rc = match s.threads {
        Some(n) => RuntimeConfig::with_cores(n),
        None => RuntimeConfig::auto(),
    };
    rc.io_threads = s.io_threads.min(rc.cores.max(1)).max(1);
    if s.deterministic {
        let chunk = s.chunk.unwrap_or(fem_runtime::DEFAULT_CHUNK);
        rc.determinism = Determinism::Full { chunk };
    }
    rc.affinity = Affinity::parse(&s.affinity)?;
    rc.module_reserve = s.module_reserve;
    Ok(rc)
}

/// The store as `[memory]` asks for it (D-065, D-074).
fn store_config(s: &Settings, spill: PathBuf, cache: PathBuf) -> StoreConfig {
    let mut sc = StoreConfig::new(spill, cache);
    sc.limit = match s.budget {
        MemLimit::Bytes(b) => b,
        MemLimit::Percent(p) => fem_store::share_of_ram(p / 100.0),
    };
    sc.huge_pages = match s.huge_pages.as_str() {
        "transparent" => HugePages::Transparent,
        "reserved" => HugePages::Reserved,
        _ => HugePages::Off,
    };
    sc.huge_pages_min = s.huge_pages_min;
    sc
}

/// Runs the phases after Load. `dry` = `fem check`.
///
/// `last_words`: the process is the run's own, so that all of its memory
/// counts and it may be ended. Without them nobody watches it.
pub fn drive(
    mut opts: PlanOptions,
    problem: Problem,
    folder: RunFolder,
    dry: bool,
    last_words: Option<LastWords>,
) -> Outcome {
    let cancel = opts.cancel.get_or_insert_default().clone();
    let mut run = match begin(opts, problem, folder, dry) {
        Ok(r) => r,
        Err(o) => return *o,
    };
    if dry {
        return run.finish(Status::Planned, true);
    }
    run.pin_modules();
    run.watchdog = last_words.and_then(|last_words| {
        Watchdog::start(Watched {
            host: run.host.clone(),
            budget: run.eng.store().budget().clone(),
            cancel,
            folder: run.folder.clone(),
            record: run.record_start(),
            estimate: run.estimate,
            diags: run.d.clone(),
            last_words,
        })
    });
    // Phase 7: execute, then phase 8: report, whatever happened.
    let mut sched = Scheduler::new(run.eng.rt.clone());
    run.status = match run.execute(&mut sched) {
        Ok(s) => s,
        Err(e) => {
            let e = run.bad_coefficient(e);
            let st = Status::of_error(&e);
            run.errors.push(e);
            st
        }
    };
    if let Some(e) = run.watchdog.as_ref().and_then(Watchdog::exceeded) {
        // What was stopped for it says nothing of its own.
        let stopped = |e: &ErrorObject| e.code.as_str() == codes::RUNTIME_CANCELLED.as_str();
        run.errors.retain(|e| !e.chain().any(stopped));
        run.errors.insert(0, e);
        run.status = Status::OutOfMemory;
    }
    let panicked = |e: &ErrorObject| e.code.as_str() == codes::RUNTIME_PANICKED.as_str();
    for e in &mut run.errors {
        if e.hint.is_none() && e.chain().any(panicked) {
            e.hint = Some(please_report(Some(&run.folder)));
        }
    }
    if run.status != Status::OutOfMemory && run.cancelled() > 0 {
        // The user stopped it; the module whose call ended for it did
        // nothing wrong.
        let stopped = |e: &ErrorObject| e.code.as_str() == codes::RUNTIME_CANCELLED.as_str();
        let before = run.errors.len();
        run.errors.retain(|e| !e.chain().any(stopped));
        if run.errors.len() < before && run.errors.is_empty() {
            run.status = Status::Interrupted;
        }
    }
    let g = run.graph.clone();
    let last = g.nodes.len() - 1..g.nodes.len();
    if let Err(e) = sched.run(&mut run, &g, last) {
        if run.status == Status::Ok {
            run.status = Status::of_error(&e);
        }
        // A full disk stops the run, and then its last write too.
        if !run.errors.iter().any(|x| x.message == e.message) {
            run.errors.push(e);
        }
    }
    let status = run.status;
    run.finish(status, false)
}

/// A run stopped before the solve: its system can be assembled at will.
/// The modules of the run stay up until it is dropped.
pub struct Prepared {
    /// The host with the modules started so far.
    pub host: Arc<Host>,
    /// The runtime, the memory and the system.
    pub engine: Arc<Engine>,
    /// Kernels of the system that a form compiler made, and how many of
    /// them stayed with the reference evaluator.
    pub compiled: Option<Value>,
}

impl std::fmt::Debug for Prepared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Prepared")
            .field("host", &self.host)
            .finish()
    }
}

impl Drop for Prepared {
    fn drop(&mut self) {
        self.host.shutdown_all();
    }
}

/// Runs the boxes up to the assembly plans and the compiled kernels.
pub fn prepare(
    opts: PlanOptions,
    problem: Problem,
    folder: RunFolder,
) -> Result<Prepared, Box<Outcome>> {
    let mut run = begin(opts, problem, folder, false)?;
    let g = run.graph.clone();
    let built = |n: &fem_plan::graph::Node| {
        let compile = matches!(&n.kind, fem_plan::graph::NodeKind::Call { method, .. } if method == "compile");
        compile || n.name == "plans"
    };
    let Some(last) = g.nodes.iter().rposition(built) else {
        let m = "this problem has no system of its own before its first loop";
        run.errors.push(ErrorObject::new(codes::PLAN_PROBLEM, m));
        return Err(Box::new(run.finish(Status::PlanFailed, false)));
    };
    let mut sched = Scheduler::new(run.eng.rt.clone());
    match sched.run(&mut run, &g, 0..last + 1) {
        Ok(Flow::Stop(s)) => return Err(Box::new(run.finish(s, false))),
        Ok(_) => {}
        Err(e) => {
            let s = Status::of_error(&e);
            run.errors.push(e);
            return Err(Box::new(run.finish(s, false)));
        }
    }
    Ok(Prepared {
        compiled: run.stats.remove("compiled_kernels"),
        host: run.host.clone(),
        engine: run.eng.clone(),
    })
}

/// Phases 2 to 6; gives the outcome when they end the run.
fn begin(
    opts: PlanOptions,
    problem: Problem,
    folder: RunFolder,
    dry: bool,
) -> Result<Run, Box<Outcome>> {
    let mut d = Diags::new(problem.sources.clone());
    // Old keys, and a file written for a newer kernel (D-070).
    let old = fem_schema::diag::usage_toml::<fem_schema::ProblemFile>("", &problem.text);
    d.extend(old);
    let started = rfc3339();
    let clock = Instant::now();
    let _ = folder.write("problem.toml", problem.text.as_bytes());
    let mut ucx = match UnitCtx::new(problem.doc.units.as_ref()) {
        Ok(u) => u,
        Err(e) => {
            d.error(e.code, e.path, e.message);
            return Err(Box::new(finish_failed(
                opts, problem, folder, d, started, dry,
            )));
        }
    };
    d.units = ucx.table.clone();
    let mut problem = problem;
    if let Some(doc) = ucx.params_of(&problem.doc) {
        problem.doc = doc;
    }
    let s = &problem.settings;
    // Runtime: one shared pool, two I/O threads (D-052, D-071, D-073).
    let rt = match runtime_config(s).and_then(Runtime::new) {
        Ok(r) => r,
        Err(e) => {
            d.error(e.code(), "runtime", e.to_string());
            return Err(Box::new(finish_failed(
                opts, problem, folder, d, started, dry,
            )));
        }
    };
    let project = opts.project();
    let cache = project.join(".fem").join("cache");
    let sc = store_config(s, folder.path("spill"), cache);
    let store = match Store::new(sc) {
        Ok(st) => st,
        Err(e) => {
            d.error(e.code(), "memory", e.to_string());
            return Err(Box::new(finish_failed(
                opts, problem, folder, d, started, dry,
            )));
        }
    };
    let grant = rt.budget_cores();
    let mut eng = Engine::new(rt.clone(), store, grant);
    ucx.files = Some(FileSource {
        dir: problem.dir.clone(),
    });
    // Modules (D-087): --module-dir, [modules] search_path, then the
    // standard places.
    let mut extra = opts.module_dirs.clone();
    extra.extend(s.search_path.iter().cloned());
    let sp = SearchPath::of_project(&project, &extra, opts.isolated);
    let (registry, errs) = Registry::scan_all(&sp);
    for e in errs {
        d.object(&e, "modules");
    }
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
    hc.hash_outputs = s.dev || s.validate >= fem_plan::load::Validate::Strict;
    hc.lock = lock;
    hc.update = UpdatePolicy::parse(&s.update).unwrap_or(UpdatePolicy::Locked);
    hc.batch_max_entries = s.batch_max_entries;
    hc.max_depth = s.max_service_depth;
    // While a module computes the kernel waits, so it may use every core,
    // the ones kept back for it included (D-094).
    hc.threads = rt.config().cores as u32;
    hc.cancel = opts.cancel.clone();
    hc.given = opts.given.clone();
    hc.observer = opts.observer.clone();
    hc.allow = problem
        .doc
        .diagnostics
        .iter()
        .flat_map(|x| x.allow.clone())
        .collect();
    hc.keep = s.keep_intermediates && !dry;
    hc.calls_kept = (!hc.keep).then_some(CALLS_KEPT);
    d.allow(&hc.allow);
    hc.units_check = match ucx.check {
        fem_plan::units::Check::Error => UnitsCheck::Error,
        fem_plan::units::Check::Warn => UnitsCheck::Warn,
        fem_plan::units::Check::Off => UnitsCheck::Off,
    };
    hc.units = ucx.table.clone();
    hc.time_unit = ucx.time_unit().to_string();
    // Rates and times in the run's time unit.
    eng.time_unit = ucx.time_unit();
    eng.validate = s.validate;
    let eng = Arc::new(eng);
    let host = Arc::new(Host::new(hc, registry, rt, eng.alloc.clone()));
    if let Err(e) = crate::services::register(&host, &eng) {
        d.object(&e, "");
    }

    // Phases 2 to 6.
    let Some(plan) = fem_plan::plan(&problem, &host, &ucx, grant, &mut d) else {
        return Err(Box::new(finish_failed(
            opts, problem, folder, d, started, dry,
        )));
    };
    let Plan {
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
        json: mut plan,
    } = plan;
    // Check 14: the solve must have a chance to fit.
    let limit = eng.store().budget().limit();
    plan["memory"]["budget_bytes"] = json!(limit);
    let mut estimate = estimate;
    if let Some(e) = &mut estimate {
        e.cap_outputs(eng.store().budget().spill_at());
        plan["memory"]["estimate"] = e.json();
    }
    if let Some(m) = fem_store::machine() {
        let of = m
            .limit
            .as_ref()
            .map_or("the memory of the machine".into(), |f| {
                format!("the limit of this container or job ({})", f.display())
            });
        let (part, all) = (
            fem_plan::estimate::bytes(limit),
            fem_plan::estimate::bytes(m.bytes),
        );
        tracing::info!(target: "plan", budget = limit, memory = m.bytes, "memory: the budget is {part} of {all}, {of}");
    }
    let bytes = fem_plan::estimate::bytes;
    let ram = fem_store::share_of_ram(1.0);
    let total = estimate.as_ref().map_or(0, |e| e.total());
    let help = fem_plan::estimate::try_budget(total, ram);
    if let Some(e) = estimate.as_ref().filter(|e| e.total() > limit) {
        // Only about: the run may still fit, and is stopped if not (D-153).
        if e.least <= limit {
            let m = format!(
                "the run will hold about {}, more than the budget of {}",
                bytes(e.total()),
                bytes(limit)
            );
            let x = d.warn(warnings::MEMORY_HIGH, "memory.budget", m);
            x.help = Some(format!("{help}. A run that passes its budget is stopped"));
        }
    }
    if let Some(e) = estimate.filter(|e| e.least > limit) {
        let m = format!(
            "the solve needs at least {} for its {} unknowns, the budget is {}",
            bytes(e.least),
            e.dofs,
            bytes(limit)
        );
        let x = d.error(codes::PLAN_BUDGET, "memory.budget", m);
        x.help = Some(help);
    }
    for (module, service) in &pipe.dear {
        tracing::info!(target: "plan", "{service} of {module} is pure and expensive: `cache = [\"{service}\"]` in its [[service_provider]] keeps the results from run to run");
    }
    // Not in dev mode: a module that is being written is not pure yet.
    let mut cached = BTreeMap::new();
    for c in pipe.cached.iter().filter(|_| !problem.settings.dev) {
        let count = Arc::new(crate::pure::Count::default());
        cached.insert(c.name.clone(), count.clone());
        let keep = |inner| crate::pure::keep(inner, c.clone(), eng.clone(), count);
        if let Err(e) = host.wrap_service(&c.name, keep) {
            d.object(&e, "service_provider");
        }
    }
    let _ = eng.nonlinear.set(nonlinear);
    let start = problem.doc.time.as_ref().and_then(|x| x.start.clone());
    // Its unit was checked by the plan.
    let start = start.and_then(|q| ucx.time(&q, "time.start", &mut Diags::default()));
    let start = start.map_or(0.0, |x| x.0);
    let _ = eng.clock.set(Clock {
        start,
        end: times.as_ref().map_or(start, |t| t.end),
        runs: times.is_some(),
        solver: pipe.solver().map(|s| s.slot.record.id.clone()),
    });
    let _ = eng.shared.set(shared);
    {
        let mut g = eng.linalg.lock().unwrap_or_else(|e| e.into_inner());
        for (n, u) in &pipe.linalg {
            g.insert(
                n.clone(),
                LinalgSlot {
                    module_ref: u.module_ref.clone(),
                    params: u.params.clone(),
                    fallback: u.fallback.clone(),
                    instance: None,
                    setup: None,
                    setups: 0,
                    solves: 0,
                    iterations: 0,
                    methods: BTreeMap::new(),
                    fell_back: 0,
                    indefinite: 0,
                },
            );
        }
    }
    for u in pipe.uses() {
        // What the module says it needs, for the warnings about memory
        // (D-066). The manifest was checked when it was read.
        let hint = u
            .record
            .manifest
            .memory
            .as_ref()
            .and_then(|m| m.hint.as_ref());
        let hint = hint.and_then(|h| serde_json::to_value(h).ok());
        if let Some(b) = hint.and_then(|h| fem_plan::load::parse_bytes(&h).ok()) {
            eng.store().set_hint(Owner::Module(u.record.id.clone()), b);
        }
    }
    let _ = folder.write(
        "plan.json",
        serde_json::to_string_pretty(&plan)
            .unwrap_or_default()
            .as_bytes(),
    );
    for w in host.warnings() {
        d.warned(&w);
    }
    for u in pipe.uses() {
        if let Some(other) = host.registry().hidden(&u.record.id) {
            let m = format!(
                "{} comes from {}, not from {}: the folders of --module-dir and [modules] search_path go first",
                u.record.label(),
                u.record.root.display(),
                other.display()
            );
            d.note(warnings::REGISTRY_ID_HIDDEN, &u.slot, m);
        }
    }
    let changed = crate::since::changed(&opts.runs(), &folder.root, &problem.path, &pipe.uses());
    let inputs = match dry {
        true => BTreeMap::new(),
        false => fem_plan::goon::input_files(&problem.text, &problem.dir),
    };
    let command = Run::command(&opts);
    let mut run = Run {
        first_dt: times.as_ref().map_or(0.0, |t| t.dt0),
        opts,
        problem: Arc::new(problem),
        graph: Arc::new(graph),
        folder,
        ucx: Arc::new(ucx),
        host,
        eng,
        pipe,
        forms,
        times,
        d,
        errors: vec![],
        kept: vec![],
        saved: 0,
        held: vec![],
        writes: 0,
        files: vec![],
        names,
        eigenvalues: vec![],
        scalars: BTreeMap::new(),
        scalar_units: BTreeMap::new(),
        started_slots: BTreeMap::new(),
        status: Status::Ok,
        level: 0,
        next_level: 0,
        mesh: None,
        build: Build::default(),
        saved_modules: Default::default(),
        resume_from: None,
        inputs,
        command,
        unverified_start: None,
        u: vec![],
        t: 0.0,
        newton: None,
        loads: Loads::default(),
        matrices: None,
        modes: None,
        time: None,
        solved: vec![],
        due: vec![],
        written: vec![],
        objects: BTreeMap::new(),
        settled: vec![],
        nodes: BTreeMap::new(),
        expect,
        adapt,
        adapting: Default::default(),
        estimate: total,
        expect_results: vec![],
        last: None,
        levels: vec![],
        steps: 0,
        started,
        clock,
        plan,
        stats: BTreeMap::new(),
        running: vec![],
        cached,
        changed: vec![],
        watchdog: None,
    };
    run.d.sift();
    let deny = run.opts.deny_warnings && run.d.list.counts().1 > 0;
    // Said after the count: an update that was asked for is no mistake. In
    // dev mode modules change all the time, so only the report has it.
    for c in changed.iter().filter(|_| !run.problem.settings.dev) {
        run.d
            .warn(warnings::REGISTRY_HASH_CHANGED, "", crate::since::text(c));
    }
    run.changed = changed;
    run.d.sift();
    if run.d.has_errors() || deny {
        if deny {
            run.d.error(
                codes::PLAN_PROBLEM,
                "",
                "warnings are errors (--deny-warnings)",
            );
        }
        // Too little memory has its own exit code.
        let mut all = run.d.of(fem_schema::Severity::Error);
        let memory = all.all(|e| e.code == codes::PLAN_BUDGET) && !deny;
        drop(all);
        let status = match memory {
            true => Status::OutOfMemory,
            false => Status::PlanFailed,
        };
        return Err(Box::new(run.finish(status, dry)));
    }
    Ok(run)
}

/// The findings before the run, for the log: they come before there is a
/// module or a node that could say them.
fn log_all(d: &Diags) {
    for (x, line) in d.list.0.iter().zip(d.json_lines()) {
        let code = x.code.as_str();
        match x.severity {
            fem_schema::Severity::Error => {
                tracing::error!(target: "plan", code, finding = %line, "{}", x.message)
            }
            fem_schema::Severity::Warning => {
                tracing::warn!(target: "plan", code, finding = %line, "{}", x.message)
            }
            _ => tracing::info!(target: "plan", code, finding = %line, "{}", x.message),
        }
    }
}

/// A finding of the plan phase, for run.json.
pub(crate) fn plan_note(all: &Diags, d: &fem_schema::Diagnostic) -> Value {
    let mut v = json!({"code": d.code.as_str(), "message": d.message});
    if let Some(place) = all.marked(d) {
        v["place"] = place;
    }
    if !d.path.is_empty() {
        v["at"] = json!(d.path);
    }
    let hints = [&d.suggestion, &d.help].into_iter().flatten();
    // The notes say what is installed, or how to define a name.
    let hints: Vec<&str> = hints.chain(&d.notes).map(String::as_str).collect();
    if !hints.is_empty() {
        // A blank line between two of them: each may have several lines.
        v["hint"] = json!(hints.join("\n\n"));
    }
    v
}

/// An error or a warning of the run, for run.json.
pub(crate) fn note(e: &ErrorObject) -> Value {
    let mut v = json!({"code": e.code.as_str(), "message": e.message});
    let texts = [
        ("module", &e.module),
        ("stage", &e.stage),
        ("hint", &e.hint),
    ];
    for (k, t) in texts {
        if let Some(t) = t {
            v[k] = json!(t);
        }
    }
    if !e.details.is_empty() {
        v["details"] = json!(e.details);
    }
    let causes: Vec<Value> = std::iter::successors(e.cause.as_deref(), |e| e.cause.as_deref())
        .map(|c| {
            let mut v = note(c);
            v.as_object_mut().map(|m| m.remove("causes"));
            v
        })
        .collect();
    if !causes.is_empty() {
        v["causes"] = json!(causes);
    }
    v
}

/// Keeps an attempt that ended before there was a run folder: a file that
/// cannot be read as a problem. `fem diagnose` finds it.
pub(crate) fn keep_failed(opts: &PlanOptions, out: &Outcome, dry: bool) {
    let d = &out.diags;
    let Ok(text) = std::fs::read(&opts.problem) else {
        return;
    };
    let hash = fem_ids::Hash256(*blake3::hash(&text).as_bytes());
    let Ok(folder) = RunFolder::create(&opts.checks(), None, &hash) else {
        return;
    };
    let _ = folder.write("problem.toml", &text);
    let path = opts.problem.display().to_string();
    let mut rec = failed_record(&folder, &path, hash, &opts.overrides, d, &rfc3339(), dry);
    if out.status != Status::PlanFailed {
        rec["status"] = json!(out.status.name());
        rec["exit_code"] = json!(out.status.exit_code());
        rec["errors"] = out.errors.iter().map(note).collect();
    }
    let _ = folder.write("run.json", &rec.to_string().into_bytes());
    RunFolder::keep_newest(&opts.checks(), CHECKS_KEPT);
}

/// Does `f`. A panic in it is a bug of the kernel: it becomes the outcome,
/// and the record in the run folder.
pub(crate) fn caught<R>(
    folder: Option<&RunFolder>,
    opts: &PlanOptions,
    f: impl FnOnce() -> Result<R, Box<Outcome>>,
) -> Result<R, Box<Outcome>> {
    let started = rfc3339();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    let payload = match r {
        Ok(r) => return r,
        Err(p) => p,
    };
    let e = fem_runtime::TaskError::Panicked {
        message: fem_runtime::panic_text(&*payload),
    };
    let e = ErrorObject::new(e.code(), e.to_string()).with_hint(please_report(folder));
    let mut out = Outcome::failed(Diags::default());
    out.status = Status::KernelFailed;
    if let Some(folder) = folder {
        let read = |n: &str| std::fs::read(folder.path(n)).unwrap_or_default();
        let hash = fem_ids::Hash256(*blake3::hash(&read("problem.toml")).as_bytes());
        let path = opts.problem.display().to_string();
        let set = &opts.overrides;
        let mut rec = failed_record(folder, &path, hash, set, &out.diags, &started, false);
        rec["status"] = json!(out.status.name());
        rec["exit_code"] = json!(out.status.exit_code());
        rec["errors"] = json!([note(&e)]);
        let text = serde_json::to_string_pretty(&rec).unwrap_or_default();
        let _ = folder.write("run.json", text.as_bytes());
        out.record = Some(rec);
        out.run_dir = Some(folder.root.clone());
    }
    out.errors.push(e);
    Err(Box::new(out))
}

/// What to do about a bug of the kernel.
pub(crate) fn please_report(folder: Option<&RunFolder>) -> String {
    let send = match folder {
        Some(f) => format!("problem.toml and log.jsonl of {}", f.root.display()),
        None => "your problem file".into(),
    };
    format!(
        "please report it at {}/issues, with {send}",
        env!("CARGO_PKG_REPOSITORY")
    )
}

/// run.json of a problem that could not be planned.
fn failed_record(
    folder: &RunFolder,
    problem: &str,
    hash: fem_ids::Hash256,
    overrides: &[String],
    d: &Diags,
    started: &str,
    dry: bool,
) -> Value {
    let found = |s| d.of(s).map(|x| plan_note(d, x)).collect::<Vec<_>>();
    json!({
        "run_version": 1,
        "run_id": folder.id,
        "kernel": {"version": env!("CARGO_PKG_VERSION"), "kernel_api": fem_host::KERNEL_API},
        "problem": {"path": problem, "hash": hash.to_hex(), "overrides": overrides},
        "started": started,
        "finished": rfc3339(),
        "status": "plan_failed",
        "exit_code": 1,
        "dry_run": dry,
        "errors": found(fem_schema::Severity::Error),
        "warnings": found(fem_schema::Severity::Warning),
    })
}

/// How many calls run.json lists, half of them the first ones and half the
/// last ones; all with --keep-intermediates.
const CALLS_KEPT: usize = 100;

/// How many folders of `fem check` to keep: the last one is of use, and
/// some others may still be written.
pub(crate) const CHECKS_KEPT: usize = 5;

fn finish_failed(
    opts: PlanOptions,
    problem: Problem,
    folder: RunFolder,
    d: Diags,
    started: String,
    dry: bool,
) -> Outcome {
    let path = problem.path.display().to_string();
    let (hash, set) = (problem.hash, &problem.overrides);
    let rec = failed_record(&folder, &path, hash, set, &d, &started, dry);
    let _ = folder.write(
        "run.json",
        serde_json::to_string_pretty(&rec)
            .unwrap_or_default()
            .as_bytes(),
    );
    let _ = opts;
    log_all(&d);
    Outcome {
        status: Status::PlanFailed,
        run_dir: Some(folder.root.clone()),
        diags: d,
        errors: vec![],
        warnings: vec![],
        expect: vec![],
        plan: None,
        record: Some(rec),
        unverified: vec![],
        outputs: vec![],
        steps: 0,
    }
}

impl Run {
    fn cancelled(&self) -> u8 {
        self.opts
            .cancel
            .as_ref()
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(0)
    }

    /// Phase 7: everything in the graph but its last node, the report.
    fn execute(&mut self, sched: &mut Scheduler) -> Res<Status> {
        if let Some(from) = &self.opts.resume {
            // Before anything is computed for it.
            match self.find_checkpoint(from) {
                Ok(found) => self.resume_from = Some(found),
                // Nothing ran: the command asks for what is not there.
                Err(e) => {
                    self.errors.push(e);
                    return Ok(Status::PlanFailed);
                }
            }
        }
        let g = self.graph.clone();
        match sched.run(self, &g, 0..g.nodes.len() - 1)? {
            Flow::Stop(s) => Ok(s),
            _ => Ok(Status::Ok),
        }
    }

    /// Levels of the convergence study, or the most `[adapt]` may need; 1
    /// without either.
    fn level_count(&self) -> usize {
        if let Some(a) = &self.adapt {
            return a.levels;
        }
        self.expect.study.as_ref().map_or(1, |s| s.levels)
    }

    fn more_levels(&mut self) -> Flow {
        if self.next_level > 0 && self.last_level() {
            return Flow::EndLoop;
        }
        self.level = self.next_level;
        self.next_level += 1;
        self.adapting.begin();
        if self.level > 0 {
            // The outputs of the finest level are the run's outputs.
            for o in self.kept.drain(..).filter(|o| o.here) {
                let _ = self.eng.store().drop_ref(o.id);
            }
            self.held.clear();
            if std::mem::take(&mut self.saved) > 0 {
                let _ = std::fs::remove_file(self.folder.path("results.h5"));
            }
            self.objects.clear();
            self.settled.clear();
            self.written.clear();
            self.time = None;
            self.steps = 0;
            self.scalars.clear();
            self.eng.close_histories();
        }
        Flow::Next
    }

    /// Measures what `[expect]` asks for at the end of a level.
    fn measure(&mut self) -> Res<Flow> {
        let sys = &self.eng.system()?;
        self.note_mesh(sys.mesh.num_cells(), sys.n());
        let Some((u, t)) = self.last.take() else {
            return Ok(Flow::Next);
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
        Ok(Flow::Next)
    }

    fn quantity(&self, sys: &Arc<System>, q: &Quantity, u: &[f64], t: f64) -> Res<f64> {
        Ok(match q {
            Quantity::ErrorL2(f) | Quantity::ErrorGrad(f) => {
                let exact = self.expect.exact[f].clone();
                let within = self.expect.within.clone();
                let field = sys.field(f).expect("checked");
                let (s, u) = (field.space.clone(), u[field.range()].to_vec());
                let rules = field.foreign_rules();
                let (l2, h1) = self.eng.par("error norm", move |ctx| {
                    crate::norms::errors(
                        ctx,
                        &s,
                        &u,
                        (&exact, within.as_ref()),
                        t,
                        rules.as_deref(),
                    )
                })?;
                if matches!(q, Quantity::ErrorL2(_)) {
                    l2
                } else {
                    h1
                }
            }
            Quantity::Max(f, part) | Quantity::Min(f, part) => {
                let field = sys.field(f).expect("checked");
                let (s, u) = (field.space.clone(), u[field.range()].to_vec());
                let (rules, part) = (field.foreign_rules(), *part);
                let (min, max) = self.eng.par("largest value", move |ctx| {
                    crate::norms::range(ctx, &s, &u, part, rules.as_deref())
                })?;
                if matches!(q, Quantity::Max(..)) {
                    max
                } else {
                    min
                }
            }
            Quantity::NewtonIterations => self.stat("newton_iterations"),
            Quantity::EnergyDrift => self.stat("energy_drift"),
            Quantity::EigenValue(k) => self.eigenvalues.get(*k).copied().unwrap_or(f64::NAN),
            Quantity::ErrorEigen => {
                let exact = &self.expect.exact[fem_plan::expect::EIGEN];
                let errors = exact.iter().enumerate().map(|(k, v)| {
                    let (want, got) = (v.at(&[], 0.0), self.eigenvalues.get(k));
                    got.map_or(f64::INFINITY, |g| ((g - want) / want).abs())
                });
                errors.fold(0.0, f64::max)
            }
            Quantity::Scalar(n) => self
                .scalars
                .values()
                .min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs()))
                .and_then(|(_, m)| m.get(n))
                .copied()
                .ok_or_else(|| {
                    ErrorObject::new(
                        codes::EXPECT_FAILED,
                        format!("no postprocessor returned {n}"),
                    )
                })?,
        })
    }

    fn stat(&self, key: &str) -> f64 {
        let v = self.stats.get(key).and_then(Value::as_f64);
        v.unwrap_or(f64::NAN)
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
        self.expect_results = crate::expect::check(&self.expect, &self.levels, &at);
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

    /// Writes the modules of this run that modules.lock does not have yet
    /// into it, so that a later run knows what this one used (D-105). Not
    /// those that only run in dev mode: they are still being written.
    fn pin_modules(&self) {
        if self.opts.isolated {
            return;
        }
        let path = self.opts.project().join("modules.lock");
        let pin = || -> Res<()> {
            // Read again: another run may have written it since.
            let mut lock = ModulesLock::load(&path)?;
            let dev = self.host.unverified();
            let given = |id: &fem_ids::ModuleId| self.opts.given.iter().any(|g| g.record.id == *id);
            let mut new = 0;
            for u in self.pipe.uses() {
                let r = &u.record;
                if lock.get(&r.id).is_none() && !dev.contains(&r.label()) && !given(&r.id) {
                    lock.pin(r);
                    new += 1;
                }
            }
            if new > 0 {
                lock.save(&path)?;
                if let Ok(b) = std::fs::read(&path) {
                    let _ = self.folder.write("modules.lock", &b);
                }
                tracing::info!(target: "plan", "{new} module(s) added to {}", path.display());
            }
            Ok(())
        };
        if let Err(e) = pin() {
            self.host.warn(e);
        }
    }

    /// A quantity of the output written at time `t`.
    fn quantity_at(&self, q: &Quantity, t: f64) -> Res<f64> {
        let sys = self.eng.system()?;
        let fields = || self.kept.iter().filter(|k| k.field.is_some());
        let t = fields()
            .min_by(|a, b| (a.t - t).abs().total_cmp(&(b.t - t).abs()))
            .ok_or_else(|| ErrorObject::new(codes::EXPECT_FAILED, "the run wrote no output"))?
            .t;
        let mut u = vec![0.0; sys.n()];
        for k in fields().filter(|k| k.t == t) {
            let obj = self.kept_object(k)?;
            let v = fem_assembly::vector_from_pxf(&obj)
                .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
            u[sys.fields[k.field.expect("filtered")].range()].copy_from_slice(&v);
        }
        self.quantity(&sys, q, &u, t)
    }

    /// Phase 8, which also ends a run that failed or was stopped.
    fn report(&mut self) -> Res<Flow> {
        if self.status == Status::Ok {
            self.status = self.check_expectations();
        }
        let same = self.host.compare_outputs();
        self.host.shutdown_all();
        self.save_outputs()?;
        same?;
        Ok(Flow::Next)
    }

    /// Why the results are unverified (D-023): modules without a passing
    /// conformance record, or the run this one goes on from. Empty = every
    /// module is tested.
    fn unverified(&self) -> Vec<String> {
        let mut why = self.host.unverified();
        why.extend(self.unverified_start.clone());
        why
    }

    /// What each module cost, every call counted.
    fn module_calls(&self) -> Value {
        let (all, _) = self.host.call_totals();
        let one = |(id, s): (String, fem_host::ModuleTotal)| {
            let mut v = json!({"module": id, "calls": s.calls, "services": s.services,
                "seconds": s.seconds, "around_s": s.around_s,
                "bytes_in": s.bytes.0, "bytes_out": s.bytes.1});
            if let Some(p) = s.peak_memory {
                v["peak_memory"] = json!(p);
            }
            v
        };
        all.into_iter().map(one).collect()
    }

    /// Leases given to module calls, and the ones still held: there are
    /// none when all went well.
    fn leases(&self) -> Value {
        let held = self.host.allocator().leases();
        // Guards without a lease are the kernel's own.
        let held = held
            .iter()
            .filter_map(|l| Some((l, l.holder?)))
            .map(|(l, h)| {
                json!({"segment": l.segment.0, "lease": h.0,
                   "mode": format!("{:?}", l.mode).to_lowercase(),
                   "seconds": l.since.elapsed().as_secs_f64()})
            });
        json!({"given": self.host.arbiter().given(), "held": held.collect::<Vec<_>>()})
    }

    /// Modules that say that the same inputs may give other results (D-054).
    fn nondeterministic(&self) -> Vec<String> {
        let uses = self.pipe.uses();
        let no = |u: &&&SlotUse| u.record.capability("deterministic") == Some(&json!(false));
        let mut all: Vec<String> = uses.iter().filter(no).map(|u| u.record.label()).collect();
        all.sort();
        all.dedup();
        all
    }

    /// The fields of run.json that are known before the run.
    fn record_start(&self) -> Value {
        json!({
            "run_version": 1,
            "run_id": self.folder.id,
            "kernel": {"version": env!("CARGO_PKG_VERSION"), "kernel_api": fem_host::KERNEL_API, "pxf": "1.0"},
            "problem": {"path": self.problem.path.display().to_string(), "hash": self.problem.hash.to_hex(), "overrides": self.problem.overrides},
            "started": self.started,
            "inputs": self.inputs,
        })
    }

    fn finish(mut self, mut status: Status, dry: bool) -> Outcome {
        let process_peak = self.watchdog.take().map(Watchdog::end);
        log_all(&self.d);
        for w in self.eng.store().take_warnings() {
            let e = ErrorObject::new(w.code, w.message);
            self.host.warn(e.with_hint(w.hint));
        }
        // What the plan said already is said once.
        let planned = |w: &ErrorObject| {
            let all = &self.d.list.0;
            all.iter()
                .any(|p| p.code.as_str() == w.code.as_str() && p.message == w.message)
        };
        if status == Status::Ok && !dry {
            // Which solvers modules ask for shows only here.
            let g = self.eng.linalg.lock().unwrap_or_else(|e| e.into_inner());
            for (name, _) in g.iter().filter(|(_, s)| s.instance.is_none()) {
                if !["default", "eigen"].contains(&name.as_str()) {
                    let m = fem_plan::checks::unused_solver(name);
                    self.host
                        .warn(ErrorObject::new(warnings::PLAN_UNUSED_TABLE, m));
                }
            }
        }
        let mut warnings = self.host.warnings();
        warnings.retain(|w| !planned(w));
        if self.opts.deny_warnings && status == Status::Ok {
            let is_warning = |code: &str| {
                let c = fem_ids::catalog_entry(code);
                c.is_none_or(|c| c.level != fem_ids::Level::Info)
            };
            // An update of a module that was asked for is no mistake.
            let plan = self.d.of(fem_schema::Severity::Warning);
            let plan = plan.map(|w| w.code.as_str());
            let plan = plan.filter(|c| *c != warnings::REGISTRY_HASH_CHANGED.as_str());
            let run = warnings.iter().map(|w| w.code.as_str());
            let n = plan.chain(run.filter(|c| is_warning(c))).count();
            if n > 0 {
                let s = if n == 1 { "" } else { "s" };
                let m =
                    format!("the run gave {n} warning{s}, which --deny-warnings does not allow");
                let e = ErrorObject::new(codes::PLAN_PROBLEM, m);
                self.errors
                    .push(e.with_hint("the results are written; [diagnostics] allow = [\"<code>\"] is for a warning that is fine"));
                status = Status::WarningsDenied;
            }
        }
        let unverified = self.unverified();
        let tested = unverified.is_empty();
        let outputs: Vec<OutputRecord> = self
            .kept
            .iter()
            .filter(|k| k.field.is_some())
            .map(|k| OutputRecord {
                name: k.name.clone(),
                t: k.t,
                asked: k.asked,
                step: k.step,
                hash: k.hash.clone().unwrap_or_else(|| {
                    let h = self.eng.store().hash_of(k.id);
                    h.map(|h| h.to_hex()).unwrap_or_default()
                }),
            })
            .collect();
        let found = |severity| self.d.of(severity).map(|x| plan_note(&self.d, x));
        let mut errs: Vec<Value> = found(fem_schema::Severity::Error).collect();
        errs.extend(self.errors.iter().map(note));
        let mut warns: Vec<Value> = found(fem_schema::Severity::Warning).collect();
        warns.extend(warnings.iter().map(note));
        let (budget, peak, spills) = {
            let st = self.eng.store();
            let named = |id| self.kept.iter().find(|k| k.id == id);
            let names = st.spills().iter().filter_map(|id| named(*id));
            let names: Vec<&str> = names.map(|k| k.name.as_str()).collect();
            (st.budget().limit(), st.budget().peak(), json!(names))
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
                    "manifest_hash": c.manifest, "params": c.params,
                    "bytes_in": c.bytes.0, "bytes_out": c.bytes.1,
                });
                if !c.seeds.is_empty() {
                    v["seeds"] = json!(c.seeds);
                }
                if let Some(p) = c.peak_memory {
                    v["peak_memory"] = json!(p);
                }
                if c.service.is_none() {
                    v["around_s"] = json!(c.around_s);
                }
                if let Some(s) = &c.stage {
                    v["stage"] = json!(s);
                }
                if let Some((version, by)) = &c.service {
                    v["version"] = json!(version);
                    v["provider"] = json!(by);
                }
                if let Some(p) = c.parent {
                    v["parent"] = json!(p.0);
                }
                if !c.metrics.is_empty() {
                    v["metrics"] = json!(c.metrics);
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
        let record = |o: &OutputRecord| {
            let mut v = json!({"path": format!("results.h5#/objects/{}", o.name), "step": o.step, "t": o.t, "hash": o.hash, "modules_tested": tested});
            if let Some(t) = o.asked {
                v["t_requested"] = json!(t);
            }
            v
        };
        let mut rec = self.record_start();
        let rest = json!({
            "finished": rfc3339(),
            "status": status.name(),
            "exit_code": status.exit_code(),
            "dry_run": dry,
            "dev": self.problem.settings.dev,
            "modules_tested": tested,
            "result_checks": self.problem.settings.validate.name(),
            "settings": settings,
            "modules": modules,
            "calls": calls,
            "calls_left_out": self.host.call_totals().1,
            "module_calls": self.module_calls(),
            "steps": self.steps,
            "outputs": outputs.iter().map(record).collect::<Vec<_>>(),
            "memory": {"budget": budget, "peak": peak, "spilled": spilled},
            "expect": self.expect_results.iter().map(ExpectResult::to_json).collect::<Vec<_>>(),
            "warnings": warns,
            "errors": errs,
        });
        if let (Value::Object(rec), Value::Object(rest)) = (&mut rec, rest) {
            rec.extend(rest);
        }
        if let Some(p) = process_peak {
            rec["memory"]["process_peak"] = json!(p);
        }
        // run.json follows schemas/run/1.0.json.
        if let Err(e) = serde_json::from_value::<fem_schema::generated::run::RunRecord>(rec.clone())
        {
            tracing::error!(target: "plan", "run.json does not match its schema: {e}");
        }
        let text = |v: &Value| serde_json::to_string_pretty(v).unwrap_or_default();
        let mut failed = self.folder.write("run.json", text(&rec).as_bytes()).err();
        let linalg: Value = self
            .eng
            .linalg
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(k, s)| {
                (
                    k.clone(),
                    json!({"setups": s.setups, "solves": s.solves, "iterations": s.iterations,
                           "methods": s.methods, "fell_back": s.fell_back,
                           "not_positive_definite": s.indefinite}),
                )
            })
            .collect::<serde_json::Map<_, _>>()
            .into();
        // The writers' files with their checksums (writer/1).
        let files: Vec<Value> = self
            .files
            .iter()
            .map(|p| {
                let bytes = std::fs::read(p).unwrap_or_default();
                let path = p.strip_prefix(&self.folder.root).unwrap_or(p);
                json!({"path": path.display().to_string(), "bytes": bytes.len(), "modules_tested": tested,
                       "blake3": fem_ids::Hash256(*blake3::hash(&bytes).as_bytes()).to_hex()})
            })
            .collect();
        // Declared topology is built up front, so this list is empty unless
        // a declaration is missing (D-077).
        if let Ok(sys) = self.eng.system() {
            let late = sys.fields.first().map(|f| f.space.topology().undeclared());
            let late = late.unwrap_or_default();
            self.stats.insert("undeclared_topology", json!(late));
        }
        let report = json!({
            "modules_tested": tested,
            "result_checks": self.problem.settings.validate.name(),
            "unverified": unverified,
            "files": files,
            "status": status.name(),
            "wall_s": self.clock.elapsed().as_secs_f64(),
            "steps": self.steps,
            "results_written": self.writes,
            "memory": {"budget": budget, "peak": peak, "process_peak": process_peak, "spilled_bytes": spilled, "spills": spills},
            "linalg": linalg,
            "stages": self.node_report(),
            "module_calls": self.module_calls(),
            "leases": self.leases(),
            "nondeterministic": self.nondeterministic(),
            "changed_modules": self.changed,
            "reloaded": self.host.reloaded().iter()
                .map(|(slot, now)| json!({"slot": slot, "now": now})).collect::<Vec<_>>(),
            "service_cache": self.cached.iter().map(|(k, c)| {
                (k.clone(), json!({"hits": c.hits.load(Ordering::Relaxed), "misses": c.misses.load(Ordering::Relaxed)}))
            }).collect::<serde_json::Map<_, _>>(),
            "stats": self.stats,
            "modules": modules,
            "warnings": warns,
            "errors": errs,
        });
        if !dry {
            let e = self.folder.write("report.json", text(&report).as_bytes());
            failed = failed.or(e.err());
        }
        // Nothing else says it then: the record is what is missing.
        if let Some(e) = failed {
            if status == Status::Ok {
                status = Status::KernelFailed;
            }
            let known = |x: &ErrorObject| x.code == e.code && x.hint == e.hint && e.hint.is_some();
            if !self.errors.iter().any(known) {
                self.errors.push(e);
            }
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
            unverified,
            outputs,
            steps: self.steps,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bug_of_the_kernel_leaves_a_record() {
        let dir = tempfile::tempdir().unwrap();
        let hash = fem_ids::Hash256([0; 32]);
        let folder = RunFolder::create(dir.path(), Some("a"), &hash).unwrap();
        let opts = PlanOptions::new("beam.toml");
        fem_runtime::quiet_panics();
        let r: Result<(), _> = caught(Some(&folder), &opts, || panic!("no such cell"));
        let _ = std::panic::take_hook();
        let out = r.unwrap_err();
        assert_eq!(out.status.exit_code(), 2);
        let m = &out.errors[0].message;
        assert!(
            m.starts_with(
                "this is a bug in fem, not in your file: no such cell (crates/fem-exec/src/exec.rs:"
            ),
            "{m}"
        );
        let hint = out.errors[0].hint.as_deref().unwrap_or_default();
        assert!(
            hint.contains("/issues") && hint.contains("log.jsonl"),
            "{hint}"
        );
        let rec = std::fs::read(folder.path("run.json")).unwrap();
        let rec: fem_schema::generated::run::RunRecord = serde_json::from_slice(&rec).unwrap();
        assert_eq!(rec.exit_code, Some(2));
    }

    fn load(problem: &str, config: &str, mem: Option<u64>) -> Settings {
        let dir = tempfile::tempdir().unwrap();
        let (p, c) = (dir.path().join("p.toml"), dir.path().join("config.toml"));
        std::fs::write(
            &p,
            format!("schema = \"fem.problem/1.0\"\n[geometry]\n{problem}"),
        )
        .unwrap();
        std::fs::write(&c, config).unwrap();
        let mut o = PlanOptions::new(&p);
        o.config = Some(c);
        o.mem = mem;
        match fem_plan::load::load(&o) {
            Ok(p) => p.settings,
            Err(d) => panic!("{}", d.render()),
        }
    }

    #[test]
    fn settings_reach_the_runtime_and_the_allocator() {
        let s = load(
            "[runtime]\nthreads = 3\nio_threads = 1\naffinity = \"0-2\"\nmodule_reserve = 1\ndeterministic = true\ndeterministic_chunk = 7\n[memory]\nbudget = \"1 GiB\"\nhuge_pages = \"transparent\"\nhuge_pages_min = \"2 MiB\"\n",
            "[runtime]\naffinity = \"compact\"\n",
            Some(64 << 20),
        );
        let rt = Runtime::new(runtime_config(&s).unwrap()).unwrap();
        assert_eq!(rt.config().affinity, Affinity::Compact);
        assert_eq!(rt.config().module_reserve, 1);
        assert_eq!(rt.config().determinism, Determinism::Full { chunk: 7 });
        assert_eq!(rt.budget_cores(), 2);
        let dir = tempfile::tempdir().unwrap();
        let sc = store_config(&s, dir.path().join("spill"), dir.path().join("cache"));
        let store = Store::new(sc).unwrap();
        assert_eq!(store.budget().limit(), 64 << 20);
        // The engine, the host and the store share this allocator.
        let eng = Engine::new(rt, store, 2);
        assert_eq!(eng.alloc.huge_pages(), (HugePages::Transparent, 2 << 20));
        // Every one with its source (D-104).
        let source = |key: &str| {
            let x = s.list.iter().find(|x| x.key == key);
            x.map(|x| x.source.name())
        };
        assert_eq!(source("runtime.affinity"), Some("config"));
        assert_eq!(source("runtime.module_reserve"), Some("problem"));
        assert_eq!(source("runtime.deterministic_chunk"), Some("problem"));
        assert_eq!(source("memory.budget"), Some("flag"));
        assert_eq!(source("memory.huge_pages"), Some("problem"));
        assert_eq!(source("memory.huge_pages_min"), Some("problem"));
    }
}
