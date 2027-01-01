//! The kernel state shared by the scheduler and the core.* services: the
//! runtime, the store, the discretized system, the linalg slots and the
//! handles modules hold (`h:<n>`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use fem_host::{CallSpec, Host, InstanceId, ServiceCtx};
use fem_ids::{Hash256, HistoryId, IdGen, ObjectId, TaskId, codes};
use fem_plan::load::Validate;
use fem_plan::resolve::NewtonSettings;
use fem_pxf::PxfObject;
use fem_runtime::{Runtime, TaskCtx, TaskMode, TaskSpec};
use fem_schema::ErrorObject;
use fem_shm::Allocator;
use fem_store::{Owner, Store};
use fem_units::Unit;
use serde_json::{Map, Value, json};

use crate::step::StepEquation;
use crate::system::{At, System};

/// Between the name of a history and that of one vector of its entries.
const PART: &str = "\u{1f}values.";
/// After the name of a history: the steps and times of its entries.
const STAMPS: &str = "\u{1f}stamps";
/// In place of the module: the kernel's histories for time operators.
const PAST: &str = "\u{1f}past";
/// How often a step of Newton's method may be halved (`line_search`).
const HALVINGS: u32 = 10;
/// A residual this much larger than the smallest one so far has diverged.
const DIVERGED: f64 = 1e10;

/// Result alias.
pub type Res<T> = Result<T, ErrorObject>;

/// A store error as an error object.
pub fn store_err(e: fem_store::StoreError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

/// One linalg slot (D-103, D-118).
#[derive(Debug)]
pub struct LinalgSlot {
    /// `use` of the slot.
    pub module_ref: String,
    /// Its params (sent with configure).
    pub params: Map<String, Value>,
    /// Modules to try, in order, when the one in use fails (`fallback`).
    pub fallback: Vec<String>,
    /// The started instance.
    pub instance: Option<InstanceId>,
    /// Content hash of the matrix last set up, and how often the module had
    /// been loaded again by then.
    pub setup: Option<(Hash256, usize)>,
    /// Setups done (reuse shows in the report).
    pub setups: u64,
    /// Solves done.
    pub solves: u64,
    /// Iterations of all solves together, as the module reports them.
    pub iterations: u64,
    /// Solves by method, as the module names it.
    pub methods: BTreeMap<String, u64>,
    /// Solves for which the module gave up its first choice of a method.
    pub fell_back: u64,
    /// Solves with a symmetric matrix that is not positive definite.
    pub indefinite: u64,
}

/// What a `h:<n>` names.
#[derive(Clone, Debug)]
pub enum Handle {
    /// A history series.
    History(HistoryId),
    /// The kernel's own history of a field, for time operators: to read
    /// (D-139).
    Past(HistoryId),
    /// A factorization: slot and matrix hash.
    Factor(String, Arc<PxfObject>),
}

/// `[time]` as the services need it.
#[derive(Clone, Debug)]
pub struct Clock {
    /// Its start, the only time of a problem without steps.
    pub start: f64,
    /// Its end.
    pub end: f64,
    /// False for a problem that is solved once.
    pub runs: bool,
    /// The module that replaces the solve, and so writes its own outputs.
    pub solver: Option<fem_ids::ModuleId>,
}

/// Kernel state shared by the scheduler and the services.
pub struct Engine {
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// Allocator for kernel objects shared with modules (counts into the
    /// store's budget).
    pub alloc: Arc<Allocator>,
    /// The store.
    pub store: Arc<Mutex<Store>>,
    /// Auxiliary solver inputs of the system, by port (D-025).
    aux: Mutex<BTreeMap<String, Option<Arc<PxfObject>>>>,
    /// The system, once meshed.
    pub sys: RwLock<Option<Arc<System>>>,
    /// Linalg slots by name.
    pub linalg: Mutex<BTreeMap<String, LinalgSlot>>,
    /// Handles by number.
    pub handles: Mutex<BTreeMap<u64, Handle>>,
    next_handle: Mutex<u64>,
    /// Open histories by module and name, so that a module finds its own
    /// again after `--resume` (D-102).
    histories: Mutex<BTreeMap<String, HistoryId>>,
    tasks: IdGen<TaskId>,
    /// Cores granted to the node that is running (D-091).
    grant: AtomicUsize,
    /// The time of the run.
    pub clock: std::sync::OnceLock<Clock>,
    /// `[nonlinear]` (D-128).
    pub nonlinear: std::sync::OnceLock<NewtonSettings>,
    /// Time unit of the run (vectors of rates).
    pub time_unit: Unit,
    /// States a module emitted (`core.output.emit`), with their times;
    /// the scheduler writes them after the call.
    pub emitted: Mutex<Vec<(f64, Vec<f64>)>>,
    /// What is checked of the results (D-137).
    pub validate: Validate,
    /// Objects of the graph that a process reads (D-055).
    pub shared: std::sync::OnceLock<std::collections::BTreeSet<String>>,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("grant", &self.grant)
            .finish()
    }
}

/// The largest sum of a row's sizes: rounding in `A x` goes with it.
fn widest(a: &fem_assembly::CsrMatrix) -> f64 {
    let rows = a.pattern.indptr.windows(2);
    let row = |w: &[i64]| a.data[w[0] as usize..w[1] as usize].iter();
    rows.map(|w| row(w).map(|v| v.abs()).sum())
        .fold(0.0, f64::max)
}

impl Engine {
    /// A new engine.
    pub fn new(rt: Arc<Runtime>, store: Store, grant: usize) -> Engine {
        let alloc = store.allocator().clone();
        Engine {
            rt,
            alloc,
            store: Arc::new(Mutex::new(store)),
            sys: RwLock::new(None),
            aux: Mutex::new(BTreeMap::new()),
            linalg: Mutex::new(BTreeMap::new()),
            handles: Mutex::new(BTreeMap::new()),
            next_handle: Mutex::new(1),
            histories: Mutex::new(BTreeMap::new()),
            tasks: IdGen::new(),
            grant: AtomicUsize::new(grant.max(1)),
            clock: std::sync::OnceLock::new(),
            nonlinear: std::sync::OnceLock::new(),
            time_unit: Unit::ONE,
            emitted: Mutex::new(Vec::new()),
            validate: Validate::Basic,
            shared: std::sync::OnceLock::new(),
        }
    }

    /// The allocator for an object of the graph, by who reads it.
    pub fn alloc_of(&self, object: &str) -> fem_shm::Allocator {
        let shared = self.shared.get().is_some_and(|s| s.contains(object));
        self.alloc.placed(shared)
    }

    /// When Newton stops.
    pub fn newton_settings(&self) -> NewtonSettings {
        self.nonlinear.get().copied().unwrap_or_default()
    }

    /// The system; `plan.problem` before meshing.
    pub fn system(&self) -> Res<Arc<System>> {
        self.sys
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| {
                ErrorObject::new(
                    codes::PLAN_PROBLEM,
                    "the system is not built yet (services run after the mesh stage)",
                )
            })
    }

    /// Locks the store.
    pub fn store(&self) -> std::sync::MutexGuard<'_, Store> {
        self.store.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Sets the cores of the kernel tasks from here on.
    pub fn set_grant(&self, cores: usize) {
        self.grant.store(cores.max(1), Ordering::Relaxed);
    }

    /// Runs `f` as one kernel task with the cores of the running node
    /// (D-052) and waits for it. Called from the scheduler thread only
    /// (services run on it too, D-053), while no node is on the pool.
    pub fn par<R, F>(&self, name: &'static str, f: F) -> Res<R>
    where
        F: FnOnce(&TaskCtx) -> Res<R> + Send + 'static,
        R: Send + 'static,
    {
        let spec = TaskSpec {
            id: self.tasks.next(),
            name,
            mode: TaskMode::Parallel {
                max_cores: self.grant.load(Ordering::Relaxed),
            },
        };
        crate::sched::task_result(self.rt.submit(spec, move |ctx| Ok(f(ctx))).wait())
    }

    /// A new `h:<n>`.
    pub fn handle(&self, h: Handle) -> String {
        let mut n = self.next_handle.lock().unwrap_or_else(|e| e.into_inner());
        let id = *n;
        *n += 1;
        self.handles
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, h);
        format!("h:{id}")
    }

    /// What `h:<n>` names.
    pub fn get_handle(&self, v: &Value) -> Res<Handle> {
        let s = v.as_str().unwrap_or_default();
        s.strip_prefix("h:")
            .and_then(|n| n.parse::<u64>().ok())
            .and_then(|n| {
                self.handles
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&n)
                    .cloned()
            })
            .ok_or_else(|| {
                ErrorObject::new(
                    codes::BATCH_BAD_REF,
                    format!("{v} is not a handle of this run"),
                )
            })
    }

    /// Writes `v` over the values a state slot holds.
    pub fn write_slot(seg: &fem_shm::Segment, v: &[f64]) -> Res<()> {
        let busy = || ErrorObject::new(codes::SHM_BUSY, "a state vector is in use");
        let shm = |e: fem_shm::ShmError| ErrorObject::new(e.code(), e.to_string());
        let mut g = seg.try_write().ok_or_else(busy)?;
        g.as_mut_slice::<f64>().map_err(shm)?.copy_from_slice(v);
        Ok(())
    }

    /// The values a state slot holds.
    pub fn read_slot(seg: &fem_shm::Segment) -> Res<Vec<f64>> {
        let busy = || ErrorObject::new(codes::SHM_BUSY, "a state vector is in use");
        let shm = |e: fem_shm::ShmError| ErrorObject::new(e.code(), e.to_string());
        let g = seg.try_read().ok_or_else(busy)?;
        Ok(g.as_slice::<f64>().map_err(shm)?.to_vec())
    }

    /// A Vector object over shared memory.
    pub fn vector(&self, v: &[f64], unit: Unit) -> Res<Arc<PxfObject>> {
        fem_assembly::vector_to_pxf(&self.alloc, v, unit, json!({}))
            .map(Arc::new)
            .map_err(|e| ErrorObject::new(e.code(), e.to_string()))
    }

    /// Takes an object into the store, making room first (spill, D-079).
    pub fn keep(&self, obj: Arc<PxfObject>, owner: Owner) -> Res<ObjectId> {
        let bytes = obj.nbytes() as u64;
        let copy = PxfObject::assemble(obj.header().clone(), obj.arrays().clone())
            .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        drop(obj);
        self.with_store_ctx("store.put", move |st, ctx| {
            st.make_room(ctx, bytes).map_err(store_err)?;
            let id = st.put(copy, owner).map_err(store_err)?;
            // Whoever keeps it works with it now.
            let now = st.tick();
            st.hint_next_use(id, Some(now));
            Ok(id)
        })
    }

    /// Runs `f` with the store and a task context (store calls that may
    /// spill or reload take a context).
    pub fn with_store_ctx<R, F>(&self, name: &'static str, f: F) -> Res<R>
    where
        F: FnOnce(&mut Store, &TaskCtx) -> Res<R> + Send + 'static,
        R: Send + 'static,
    {
        let m = self.store.clone();
        self.par(name, move |ctx| {
            let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
            f(&mut g, ctx)
        })
    }

    // ------------------------------------------------------------ linalg

    /// The module that solves for `slot` now, started when it is not yet.
    pub(crate) fn slot_instance(&self, host: &Host, slot: &str) -> Res<InstanceId> {
        let mut g = self.linalg.lock().unwrap_or_else(|e| e.into_inner());
        let s = g.get_mut(slot).ok_or_else(|| {
            ErrorObject::new(
                codes::PLAN_MODULE_MISSING,
                format!("no [linalg.{slot}] slot in the problem"),
            )
        })?;
        if let Some(i) = s.instance {
            return Ok(i);
        }
        let i = host.start(
            &s.module_ref,
            &format!("linalg.{slot}"),
            Value::Object(s.params.clone()),
        )?;
        s.instance = Some(i);
        Ok(i)
    }

    fn call(
        &self,
        host: &Host,
        cx: Option<&ServiceCtx<'_>>,
        id: InstanceId,
        spec: CallSpec,
    ) -> Res<fem_host::CallOutput> {
        match cx {
            Some(cx) => host.call_nested(cx, id, spec),
            None => host.call(id, spec),
        }
    }

    /// The next module of `slot`'s `fallback` takes over after `why`; the
    /// error itself when there is none left.
    fn fall_back(&self, host: &Host, slot: &str, why: ErrorObject) -> Res<()> {
        let mut g = self.linalg.lock().unwrap_or_else(|e| e.into_inner());
        let Some(s) = g.get_mut(slot).filter(|s| !s.fallback.is_empty()) else {
            return Err(why);
        };
        let next = s.fallback.remove(0);
        let m = format!(
            "linalg.{slot}: {} failed; going on with its fallback {next}",
            s.module_ref
        );
        host.warn(ErrorObject::new(fem_ids::warnings::LINALG_FALLBACK, m).with_cause(why));
        // It may not know every param of the first.
        if let Ok(r) = host.registry().resolve(&next) {
            s.params = known_params(r, &s.params);
        }
        s.module_ref = next;
        s.instance = None;
        s.setup = None;
        Ok(())
    }

    /// Sets up `a` in `slot` unless it is the matrix set up last
    /// (`reuses_setup`, D-103).
    pub fn linalg_setup(
        &self,
        host: &Host,
        cx: Option<&ServiceCtx<'_>>,
        slot: &str,
        a: &Arc<PxfObject>,
    ) -> Res<InstanceId> {
        loop {
            match self.setup_once(host, cx, slot, a) {
                Err(e) => self.fall_back(host, slot, e)?,
                ok => return ok,
            }
        }
    }

    /// The auxiliary inputs the module declares (`aux_ports`, D-025), for a
    /// matrix over all dofs of the system. Any other matrix comes alone.
    fn aux_inputs(
        &self,
        host: &Host,
        id: InstanceId,
        a: &PxfObject,
    ) -> Res<Vec<(String, Arc<PxfObject>)>> {
        let want = host.capability_list(id, "aux_ports");
        if want.is_empty() {
            return Ok(vec![]);
        }
        let Ok(sys) = self.system() else {
            return Ok(vec![]);
        };
        if a.meta()["shape"][0].as_u64() != Some(sys.n() as u64) {
            return Ok(vec![]);
        }
        let mut g = self.aux.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for port in want {
            let made = match g.get(&port) {
                Some(o) => o.clone(),
                None => {
                    let o = crate::aux_inputs::build(&sys, &self.alloc, &port)?;
                    g.insert(port.clone(), o.clone());
                    o
                }
            };
            out.extend(made.map(|o| (port, o)));
        }
        Ok(out)
    }

    /// A new system: its auxiliary inputs are made when asked for.
    pub(crate) fn forget_aux(&self) {
        self.aux.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    fn setup_once(
        &self,
        host: &Host,
        cx: Option<&ServiceCtx<'_>>,
        slot: &str,
        a: &Arc<PxfObject>,
    ) -> Res<InstanceId> {
        let id = self.slot_instance(host, slot)?;
        let h = (a.content_hash(), host.refresh(id)?);
        let same = self
            .linalg
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(slot)
            .is_some_and(|s| s.setup == Some(h));
        // Without this capability a setup serves one solve.
        let inst = host.instance(id);
        let reuses = inst
            .as_ref()
            .and_then(|i| i.capability("reuses_setup").cloned());
        if !same || reuses != Some(json!(true)) {
            if let Some(i) = &inst {
                takes_matrix(i, slot, a)?;
            }
            let mut spec = staged(CallSpec::run("setup").input("matrix", a.clone()));
            for (port, o) in self.aux_inputs(host, id, a)? {
                spec = spec.input(&port, o);
            }
            self.call(host, cx, id, spec)?;
            let mut g = self.linalg.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(s) = g.get_mut(slot) {
                s.setup = Some(h);
                s.setups += 1;
            }
        }
        Ok(id)
    }

    /// Solves `a x = b` with `slot`; returns x and the report header.
    pub fn linalg_solve(
        &self,
        host: &Host,
        cx: Option<&ServiceCtx<'_>>,
        slot: &str,
        a: &Arc<PxfObject>,
        b: Arc<PxfObject>,
        x0: Option<Arc<PxfObject>>,
    ) -> Res<(Arc<PxfObject>, Value)> {
        loop {
            match self.solve_once(host, cx, slot, a, b.clone(), x0.clone()) {
                Err(e) => self.fall_back(host, slot, e)?,
                ok => return ok,
            }
        }
    }

    fn solve_once(
        &self,
        host: &Host,
        cx: Option<&ServiceCtx<'_>>,
        slot: &str,
        a: &Arc<PxfObject>,
        b: Arc<PxfObject>,
        x0: Option<Arc<PxfObject>>,
    ) -> Res<(Arc<PxfObject>, Value)> {
        let id = self.linalg_setup(host, cx, slot, a)?;
        let mut spec = staged(CallSpec::run("solve").input("rhs", b.clone()));
        if let Some(x) = x0 {
            spec = spec.input("x0", x);
        }
        let out = self.call(host, cx, id, spec)?;
        let x = out.output("solution").cloned().ok_or_else(|| {
            ErrorObject::new(
                codes::HOST_PORT_TYPE,
                format!("linalg.{slot}: solve returned no solution"),
            )
        })?;
        let report = out
            .output("report")
            .map(|r| r.meta().clone())
            .unwrap_or(Value::Null);
        self.check_definite(host, slot, &report);
        if report.get("converged") == Some(&Value::Bool(false)) {
            return Err(self.not_converged(slot, out.output("report"), report));
        }
        self.check_solution(slot, a, &b, &x)?;
        let mut g = self.linalg.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = g.get_mut(slot) {
            s.solves += 1;
            s.iterations += report["iterations"].as_u64().unwrap_or(0);
            if let Some(m) = report["method"].as_str() {
                *s.methods.entry(m.to_string()).or_default() += 1;
            }
            s.fell_back += u64::from(report["fell_back"] == true);
        }
        Ok((x, report))
    }

    /// The error of an iterative solver that gave up, in plain words.
    fn not_converged(&self, slot: &str, o: Option<&Arc<PxfObject>>, report: Value) -> ErrorObject {
        // "GMRES(30), Jacobi": the settings are in the details.
        let method = report["method"].as_str().unwrap_or("the solver");
        let method = method.split(['(', ',']).next().unwrap_or(method).trim();
        let mut m = match report["iterations"].as_u64() {
            Some(n) => format!(
                "linalg.{slot}: {method} stopped after {n} iteration{}",
                if n == 1 { "" } else { "s" }
            ),
            None => format!("linalg.{slot}: {method} did not converge"),
        };
        let history = o.and_then(|o| o.array("residual_history").ok()?.to_vec::<f64>().ok());
        if let Some(r) = history.and_then(|h| h.last().copied()) {
            m += &format!(" with a relative residual of {r:.1e}");
        }
        let g = self.linalg.lock().unwrap_or_else(|e| e.into_inner());
        let direct = |s: &LinalgSlot| s.module_ref.starts_with("fem.ref.direct");
        let hint = match g.get(slot).is_some_and(direct) {
            true => "check the signs of the coefficients",
            false => "check the signs of the coefficients, or try fem.ref.direct",
        };
        ErrorObject::new(codes::LINALG_NOT_CONVERGED, m)
            .with_stage("solve")
            .with_hint(hint)
            .with_detail("report", report)
    }

    /// Warns once in a run that a symmetric matrix is not positive definite,
    /// and counts how often, for report.json.
    fn check_definite(&self, host: &Host, slot: &str, report: &Value) {
        let mut g = self.linalg.lock().unwrap_or_else(|e| e.into_inner());
        let Some(s) = g.get_mut(slot) else {
            return;
        };
        // The matrix of several fields, such as velocity and pressure, may be
        // indefinite by its nature: that the solver tried a method for others
        // first is then its own affair, unless the user asked for the method.
        let mixed = || {
            let sys = self.sys.read().unwrap_or_else(|e| e.into_inner());
            sys.as_ref().is_some_and(|s| s.fields.len() > 1)
        };
        let method = s.params.get("method").and_then(Value::as_str);
        let asked = matches!(method, Some("cholesky" | "cg"));
        if report["not_positive_definite"] == true && (asked || !mixed()) {
            s.indefinite += 1;
            // Once for a run: report.json counts the others.
            if s.indefinite == 1 {
                let by = report["method"].as_str().unwrap_or("another method");
                let e = format!(
                    "linalg.{slot}: the matrix is not positive definite: check the signs of the material values, or the solid may have buckled; {by} takes the place of the method for such matrices"
                );
                host.warn(ErrorObject::new(
                    fem_ids::warnings::LINALG_NOT_POSITIVE_DEFINITE,
                    e,
                ));
            }
        }
    }

    /// The solution is finite and, with `--validate strict`, solves the
    /// system.
    fn check_solution(&self, slot: &str, a: &PxfObject, b: &PxfObject, x: &PxfObject) -> Res<()> {
        if self.validate == Validate::Off {
            return Ok(());
        }
        let bad = |e: fem_assembly::AssemblyError| ErrorObject::new(e.code(), e.to_string());
        let x = fem_assembly::vector_from_pxf(x).map_err(bad)?;
        if let Some(k) = x.iter().position(|v| !v.is_finite()) {
            // As the SDKs hand an output out.
            if x.iter().all(|v| v.is_nan()) {
                let m = format!("linalg.{slot} gave NaN for every unknown");
                let e = ErrorObject::new(codes::LINALG_SINGULAR, m).with_stage("solve");
                return Err(e.with_hint("the matrix has no usable inverse, or the module never filled its output `solution`"));
            }
            let m = format!(
                "linalg.{slot} gave {} for unknown {k}; the matrix has no usable inverse",
                x[k]
            );
            return Err(ErrorObject::new(codes::LINALG_SINGULAR, m).with_stage("solve"));
        }
        if self.validate < Validate::Strict {
            return Ok(());
        }
        let (a, b) = (
            fem_assembly::CsrMatrix::from_pxf(a).map_err(bad)?,
            fem_assembly::vector_from_pxf(b).map_err(bad)?,
        );
        let ax = a.matvec(&x);
        let size = |v: &mut dyn Iterator<Item = f64>| v.map(|x| x * x).sum::<f64>().sqrt();
        let off = size(&mut ax.iter().zip(&b).map(|(p, q)| p - q));
        // Rounding in A x, which is all that a stiff system leaves.
        let round = 1e-12 * widest(&a) * size(&mut x.iter().copied());
        let norm = size(&mut b.iter().copied());
        let limit = self.residual_limit(slot);
        if off <= limit * norm + round {
            return Ok(());
        }
        let residual = off / norm.max(f64::MIN_POSITIVE);
        let m = format!(
            "the solution of linalg.{slot} leaves a residual of {residual:.1e} of the right-hand side; at most {limit:.1e} is allowed (--validate strict)"
        );
        Err(ErrorObject::new(codes::LINALG_RESIDUAL, m)
            .with_stage("solve")
            .with_detail("residual", residual)
            .with_detail("limit", limit))
    }

    /// Eigenpairs of `a x = lambda b x` from `slot` (D-118): the
    /// `EigenResult` and the report header.
    pub fn linalg_eigen(
        &self,
        host: &Host,
        cx: Option<&ServiceCtx<'_>>,
        slot: &str,
        a: Arc<PxfObject>,
        b: Option<Arc<PxfObject>>,
        params: &Map<String, Value>,
    ) -> Res<(Arc<PxfObject>, Value)> {
        loop {
            match self.eigen_once(host, cx, slot, a.clone(), b.clone(), params) {
                Err(e) => self.fall_back(host, slot, e)?,
                ok => return ok,
            }
        }
    }

    fn eigen_once(
        &self,
        host: &Host,
        cx: Option<&ServiceCtx<'_>>,
        slot: &str,
        a: Arc<PxfObject>,
        b: Option<Arc<PxfObject>>,
        params: &Map<String, Value>,
    ) -> Res<(Arc<PxfObject>, Value)> {
        let id = self.slot_instance(host, slot)?;
        if let Some(i) = host.instance(id) {
            takes_matrix(&i, slot, &a)?;
        }
        let mut spec = staged(CallSpec::run("eigen").input("a", a.clone()));
        if let Some(b) = &b {
            spec = spec.input("b", b.clone());
        }
        for k in ["nev", "which", "target"] {
            if let Some(v) = params.get(k).filter(|v| !v.is_null()) {
                spec = spec.param(k, v.clone());
            }
        }
        let out = self.call(host, cx, id, spec)?;
        let r = out.output("result").cloned().ok_or_else(|| {
            ErrorObject::new(
                codes::HOST_PORT_TYPE,
                format!("linalg.{slot}: eigen returned no result"),
            )
        })?;
        let report = out.output("report").map(|r| r.meta().clone());
        let report = report.unwrap_or(Value::Null);
        let done = r.meta()["converged"].as_u64();
        let asked = params.get("nev").and_then(Value::as_u64);
        let fewer = matches!((done, asked), (Some(d), Some(n)) if d < n);
        if fewer || report.get("converged") == Some(&Value::Bool(false)) {
            let of = match (done, asked) {
                (Some(d), Some(n)) => format!("{d} of {n} modes converged"),
                _ => format!("the modes did not converge: {report}"),
            };
            let mut e = ErrorObject::new(
                codes::LINALG_EIGEN_NOT_CONVERGED,
                format!("linalg.{slot}: {of}"),
            );
            if let (Some(d), Some(n)) = (done, asked) {
                e = e.with_detail("converged", d).with_detail("nev", n);
            }
            return Err(e.with_stage("solve"));
        }
        self.check_modes(slot, &a, b.as_deref(), &r)?;
        Ok((r, report))
    }

    /// Eigenvalues and vectors are finite and, with `--validate strict`,
    /// solve `K x = lambda M x`.
    fn check_modes(
        &self,
        slot: &str,
        a: &PxfObject,
        b: Option<&PxfObject>,
        r: &PxfObject,
    ) -> Res<()> {
        if self.validate == Validate::Off {
            return Ok(());
        }
        let bad = |e: fem_assembly::AssemblyError| ErrorObject::new(e.code(), e.to_string());
        let pxf = |e: fem_pxf::PxfError| ErrorObject::new(e.code(), e.to_string());
        let read = |name: &str| -> Res<Vec<[f64; 2]>> {
            match r.get(name) {
                Some(a) => a.to_vec().map_err(pxf),
                None => Ok(vec![]),
            }
        };
        let (values, vectors) = (read("values")?, read("vectors")?);
        let nev = values.len();
        let odd = |z: &[f64; 2]| !(z[0].is_finite() && z[1].is_finite());
        let at = values.iter().position(odd).map(|k| (k, "eigenvalue"));
        let at = at.or_else(|| Some((vectors.iter().position(odd)? % nev.max(1), "eigenvector")));
        if let Some((k, what)) = at {
            let m = format!(
                "linalg.{slot} gave an {what} of mode {} that is not a finite number",
                k + 1
            );
            return Err(ErrorObject::new(codes::LINALG_EIGEN_NOT_CONVERGED, m).with_stage("solve"));
        }
        if self.validate < Validate::Strict || nev == 0 || vectors.is_empty() {
            return Ok(());
        }
        let a = fem_assembly::CsrMatrix::from_pxf(a).map_err(bad)?;
        let b = b.map(fem_assembly::CsrMatrix::from_pxf);
        let b = b.transpose().map_err(bad)?;
        let limit = self.residual_limit(slot);
        let round = 1e-12 * widest(&a);
        for (k, l) in values.iter().enumerate() {
            let part = |c: usize| -> Vec<f64> {
                let of = vectors.iter().skip(k).step_by(nev);
                of.map(|z| z[c]).collect()
            };
            let x = [part(0), part(1)];
            let ax = [a.matvec(&x[0]), a.matvec(&x[1])];
            let bx = match &b {
                Some(b) => [b.matvec(&x[0]), b.matvec(&x[1])],
                None => x.clone(),
            };
            let size = |v: &[Vec<f64>; 2]| v.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
            let (re, im) = (l[0], l[1]);
            let each = 0..ax[0].len();
            let off: f64 = each
                .map(|i| {
                    let p = ax[0][i] - re * bx[0][i] + im * bx[1][i];
                    let q = ax[1][i] - re * bx[1][i] - im * bx[0][i];
                    p * p + q * q
                })
                .sum::<f64>()
                .sqrt();
            let norm = size(&ax) + re.hypot(im) * size(&bx);
            if size(&x) > 0.0 && off <= limit * norm + round * size(&x) {
                continue;
            }
            let residual = off / norm.max(f64::MIN_POSITIVE);
            let m = format!(
                "mode {} of linalg.{slot}, with the eigenvalue {re:e}, does not solve K x = lambda M x: it leaves a residual of {residual:.1e}; at most {limit:.1e} is allowed (--validate strict)",
                k + 1
            );
            return Err(ErrorObject::new(codes::LINALG_RESIDUAL, m)
                .with_stage("solve")
                .with_detail("residual", residual)
                .with_detail("limit", limit));
        }
        Ok(())
    }

    /// The residual that `--validate strict` allows a solver: what it was
    /// asked for, with some room.
    fn residual_limit(&self, slot: &str) -> f64 {
        let g = self.linalg.lock().unwrap_or_else(|e| e.into_inner());
        let asked = g
            .get(slot)
            .and_then(|s| s.params.get("rtol"))
            .and_then(Value::as_f64);
        (10.0 * asked.unwrap_or(0.0)).clamp(1e-7, 1e-6)
    }

    // ------------------------------------------------------------ history

    /// The history a module knows by `name`, if it is open.
    pub fn named_history(&self, module: &str, name: &str) -> Option<HistoryId> {
        let g = self.histories.lock().unwrap_or_else(|e| e.into_inner());
        g.get(&format!("{module}/{name}")).copied()
    }

    /// Records the history a module opened as `name`.
    pub fn name_history(&self, module: &str, name: &str, id: HistoryId) {
        let mut g = self.histories.lock().unwrap_or_else(|e| e.into_inner());
        g.insert(format!("{module}/{name}"), id);
    }

    /// Forgets a history that was closed.
    pub fn forget_history(&self, id: HistoryId) {
        let mut g = self.histories.lock().unwrap_or_else(|e| e.into_inner());
        g.retain(|_, h| *h != id);
    }

    /// Named vectors of the entries of a history (`core.history.append` with
    /// `values`), each a history of its own in the store. The first may be
    /// `id` itself. Empty for a history of single vectors.
    pub fn history_parts(&self, id: HistoryId) -> Vec<(String, HistoryId)> {
        self.parts(id, PART)
    }

    /// The history that keeps step and time of every entry of `id`.
    pub fn history_stamps(&self, id: HistoryId) -> Option<HistoryId> {
        self.parts(id, STAMPS).first().map(|p| p.1)
    }

    fn parts(&self, id: HistoryId, mark: &str) -> Vec<(String, HistoryId)> {
        let g = self.histories.lock().unwrap_or_else(|e| e.into_inner());
        let main = |k: &str| !k.contains(PART) && !k.contains(STAMPS);
        let Some((name, _)) = g.iter().find(|(k, h)| **h == id && main(k)) else {
            return vec![];
        };
        let prefix = format!("{name}{mark}");
        g.iter()
            .filter_map(|(k, h)| Some((k.strip_prefix(&prefix)?.to_string(), *h)))
            .collect()
    }

    /// Everything the store keeps for the entries of `id`.
    pub fn history_group(&self, id: HistoryId) -> Vec<HistoryId> {
        let mut all: Vec<HistoryId> = self.history_parts(id).into_iter().map(|p| p.1).collect();
        if all.is_empty() {
            all.push(id);
        }
        all.extend(self.history_stamps(id));
        all
    }

    /// Records a named vector of `id`, or its stamps when `name` is `None`.
    pub fn add_history_part(&self, id: HistoryId, name: Option<&str>, part: HistoryId) {
        let mut g = self.histories.lock().unwrap_or_else(|e| e.into_inner());
        let main = |k: &str| !k.contains(PART) && !k.contains(STAMPS);
        let found = g.iter().find(|(k, h)| **h == id && main(k));
        if let Some(key) = found.map(|(k, _)| k.clone()) {
            let key = match name {
                Some(n) => format!("{key}{PART}{n}"),
                None => format!("{key}{STAMPS}"),
            };
            g.insert(key, part);
        }
    }

    /// Asks the time operators of the equations for their values at `t`
    /// (D-139). Every assembly at `t` until the next accepted step uses
    /// them. Not to be called from a task.
    pub fn time_operators(&self, host: &Host, sys: &System, t: f64) -> Res<()> {
        let all = &sys.forms.time_operators;
        if all.is_empty() || sys.time_values(t).is_some() {
            return Ok(());
        }
        let mut out = BTreeMap::new();
        for o in all {
            let u = &o.used;
            let none = || {
                let m = format!("{}: there is no history of {}", u.op, u.field);
                ErrorObject::new(codes::STORE_HISTORY_UNKNOWN, m)
            };
            let h = self.named_history(PAST, &u.field).ok_or_else(none)?;
            let n = sys.field(&u.field).ok_or_else(none)?.space.num_dofs();
            let h = self.past_handle(h);
            let v = fem_host::plugs::time_value(host, &u.op, t, &h, n, &o.args)?;
            out.insert(u.weight.clone(), vec![v.weight]);
            out.insert(u.memory.clone(), v.memory.unwrap_or_else(|| vec![0.0; n]));
        }
        sys.set_time_values(t, Arc::new(out));
        Ok(())
    }

    /// The handle time operators read `h` with.
    fn past_handle(&self, h: HistoryId) -> String {
        let known = {
            let all = self.handles.lock().unwrap_or_else(|e| e.into_inner());
            let mut all = all.iter();
            all.find(|(_, x)| matches!(x, Handle::Past(id) if *id == h))
                .map(|(n, _)| *n)
        };
        match known {
            Some(n) => format!("h:{n}"),
            // Takes the lock again.
            None => self.handle(Handle::Past(h)),
        }
    }

    /// Adds an accepted state to the histories that time operators read.
    pub fn remember(&self, sys: &System, u: &[f64], t: f64, step: u64) -> Res<()> {
        let mut done: Vec<&str> = Vec::new();
        for o in &sys.forms.time_operators {
            let name = o.used.field.as_str();
            let Some(f) = sys.field(name).filter(|_| !done.contains(&name)) else {
                continue;
            };
            done.push(name);
            let own = u[f.range()].to_vec();
            let h = match self.named_history(PAST, name) {
                Some(h) => h,
                None => {
                    let h = self.open_past(own.len(), f.def.unit)?;
                    self.name_history(PAST, name, h);
                    let stamps = self.open_past(2, Unit::ONE)?;
                    self.add_history_part(h, None, stamps);
                    h
                }
            };
            let stamps = self.history_stamps(h);
            self.with_store_ctx("history.append", move |st, ctx| {
                st.history_append(ctx, h, &own).map_err(store_err)?;
                match stamps {
                    Some(s) => st
                        .history_append(ctx, s, &[step as f64, t])
                        .map_err(store_err),
                    None => Ok(()),
                }
            })?;
        }
        sys.forget_time_values();
        Ok(())
    }

    fn open_past(&self, len: usize, unit: Unit) -> Res<HistoryId> {
        let meta = fem_pxf::ArrayMeta {
            dtype: fem_pxf::DType::F64,
            shape: [len].into_iter().collect(),
            unit: Some(unit),
        };
        let owner = Owner::Kernel("operators");
        self.store()
            .history_open(meta, None, owner)
            .map_err(store_err)
    }

    /// Closes every history (between the levels of a study).
    pub fn close_histories(&self) {
        let mut st = self.store();
        for id in st.history_ids() {
            let _ = st.history_close(id);
        }
        let mut g = self.histories.lock().unwrap_or_else(|e| e.into_inner());
        g.clear();
    }

    /// Names and ids of the histories, for a checkpoint.
    pub fn history_names(&self) -> Value {
        let g = self.histories.lock().unwrap_or_else(|e| e.into_inner());
        g.iter().map(|(k, h)| (k.clone(), json!(h.0))).collect()
    }

    /// The names a checkpoint recorded.
    pub fn set_history_names(&self, v: &Value) {
        let mut g = self.histories.lock().unwrap_or_else(|e| e.into_inner());
        for (k, id) in v.as_object().into_iter().flatten() {
            if let Some(id) = id.as_u64() {
                g.insert(k.clone(), HistoryId(id as _));
            }
        }
    }

    /// The states a module emitted since the last call.
    pub fn take_emitted(&self) -> Vec<(f64, Vec<f64>)> {
        std::mem::take(&mut *self.emitted.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// The kernel's Newton loop, for `core.nonlinear.solve`. In stationary
    /// runs the scheduler repeats the same steps as nodes. `step`: the
    /// equation to solve in place of the stationary one.
    pub fn newton(
        &self,
        host: &Host,
        cx: Option<&ServiceCtx<'_>>,
        slot: &str,
        u0: &[f64],
        t: f64,
        step: Option<StepEquation>,
        limits: NewtonSettings,
    ) -> Res<(Newton, bool)> {
        let sys = self.system()?;
        self.time_operators(host, &sys, t)?;
        let mut n = Newton::new(sys, u0, t, limits)?;
        n.step = step.map(Arc::new);
        let linear = n.sys.forms.linear;
        loop {
            let r = self.par("residual", n.residual())?;
            if linear {
                // One solve is all it takes (D-152).
                n.take(r);
                let a = self.par("jacobian", n.jacobian(&self.alloc))?;
                n.set_jacobian(a);
                n.update(self, host, cx, slot)?;
                return Ok((n, true));
            }
            match n.check(r)? {
                NewtonStep::Converged => {
                    n.round_off().into_iter().for_each(|w| host.warn(w));
                    return Ok((n, true));
                }
                NewtonStep::GivesUp => return Ok((n, false)),
                NewtonStep::GoesOn => {}
            }
            if n.wants_jacobian() {
                let a = self.par("jacobian", n.jacobian(&self.alloc))?;
                n.set_jacobian(a);
            }
            n.update(self, host, cx, slot)?;
        }
    }
}

/// What a residual means.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NewtonStep {
    /// Small enough.
    Converged,
    /// Another iteration.
    GoesOn,
    /// Too many iterations.
    GivesUp,
}

/// Newton on the stationary residual, or on the equation of an implicit
/// step (D-101): `J(u) du = -R(u)`,
/// `u += du`. With `line_search` the step is halved until the residual gets
/// smaller; with `jacobian_every = k` the Jacobian, and so its setup in the
/// solver, serves `k` steps.
pub struct Newton {
    sys: Arc<System>,
    step: Option<Arc<StepEquation>>,
    /// The iterate.
    pub u: Arc<Vec<f64>>,
    t: f64,
    limits: NewtonSettings,
    free: Arc<Vec<bool>>,
    r: Vec<f64>,
    /// The iterate before the last step, and that step.
    last: Option<Arc<(Vec<f64>, Vec<f64>)>>,
    jac: Option<Arc<PxfObject>>,
    /// The residual norm of every iterate.
    pub norms: Vec<f64>,
    /// The residual norm that `rtol` counts from when it is larger than
    /// the first one: a start that is nearly right cannot get much better.
    /// The load on the held dofs, or the first residual of an earlier load
    /// step or of the usual start.
    pub from: f64,
    /// The norm of the known part of a time step, whose round-off is in
    /// every residual.
    known: f64,
    /// Steps halved by the line search, all together.
    pub halvings: u32,
    /// It stopped where round-off is all that is left of the residual.
    at_floor: bool,
    /// Updates done.
    updates: u32,
}

/// Newton is at the round-off floor (D-152) when the residual is this small
/// against the first one, ...
const FLOOR: f64 = 1e-6;
/// ... and did not get half as large in this many iterations.
const FLOOR_ITERATIONS: usize = 3;

/// What is left of numbers that cancel, against their size.
const ROUND_OFF: f64 = 1e-14;

/// Whether the residual norms have come down to round-off.
fn at_floor(norms: &[f64], first: f64) -> bool {
    let k = norms.len();
    if k <= FLOOR_ITERATIONS {
        return false;
    }
    let (now, before) = (norms[k - 1], norms[k - 1 - FLOOR_ITERATIONS]);
    now <= FLOOR * first && now > 0.5 * before
}

impl std::fmt::Debug for Newton {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Newton")
            .field("t", &self.t)
            .field("limits", &self.limits)
            .field("norms", &self.norms)
            .finish()
    }
}

/// The residual at an iterate.
#[derive(Debug)]
pub struct Residual {
    /// The iterate, when the line search moved it.
    u: Option<Vec<f64>>,
    r: Vec<f64>,
    /// Its norm over the free dofs.
    pub norm: f64,
    halvings: u32,
    /// Of the first iterate: the norm of what the held dofs carry, which is
    /// the load on the body, ...
    load: f64,
    /// ... and of the known part of a time step.
    known: f64,
}

fn norm(r: &[f64], free: &[bool]) -> f64 {
    let own = r.iter().zip(free).filter(|(_, f)| **f);
    own.map(|(v, _)| v * v).sum::<f64>().sqrt()
}

impl Newton {
    /// Starts from `u0` with the constraint values at `t`.
    pub fn new(sys: Arc<System>, u0: &[f64], t: f64, limits: NewtonSettings) -> Res<Newton> {
        let u = sys.apply_constraints(u0, t, 0, false)?;
        let mut free = vec![true; sys.n()];
        for d in sys.constrained()? {
            free[d as usize] = false;
        }
        Ok(Newton {
            sys,
            step: None,
            u: Arc::new(u),
            t,
            limits,
            free: Arc::new(free),
            r: vec![],
            last: None,
            jac: None,
            norms: vec![],
            from: 0.0,
            known: 0.0,
            halvings: 0,
            at_floor: false,
            updates: 0,
        })
    }

    /// Updates done.
    pub fn iterations(&self) -> u32 {
        self.updates
    }

    /// The largest of the residual norms that count as the first.
    pub fn first(&self) -> f64 {
        let first = self.norms.first().copied().unwrap_or(0.0);
        first.max(self.from)
    }

    /// The residual norm that is small enough.
    fn enough(&self) -> f64 {
        let asked = self.limits.atol + self.limits.rtol * self.first();
        asked.max(ROUND_OFF * self.known)
    }

    /// The residual at the iterate, as a task.
    pub fn residual(&self) -> impl FnOnce(&TaskCtx) -> Res<Residual> + Send + 'static {
        let (s, u, t) = (self.sys.clone(), self.u.clone(), self.t);
        let (free, step) = (self.free.clone(), self.step.clone());
        let search = match self.limits.line_search {
            true => self.last.clone().zip(self.norms.last().copied()),
            false => None,
        };
        let (enough, later) = (self.enough(), !self.norms.is_empty());
        let known = match (&self.step, later) {
            (Some(e), false) => norm(&e.b, &free),
            _ => 0.0,
        };
        move |ctx| {
            let held: Vec<bool> = free.iter().map(|f| !f).collect();
            let load = std::cell::Cell::new(0.0);
            let at = |u: &[f64]| -> Res<(Vec<f64>, f64)> {
                let r = match &step {
                    Some(e) => e.residual(&s, ctx, t, u),
                    None => s
                        .raw_vector(ctx, &s.residual, At::state(t, u))
                        .and_then(|raw| Ok((s.folded(&raw, t)?, raw))),
                };
                match r {
                    Ok((r, raw)) => {
                        let n = norm(&r, &free);
                        if !later {
                            load.set(norm(&raw, &held));
                        }
                        Ok((r, n))
                    }
                    // A step too far, not a problem without a residual.
                    Err(e) if later && e.code.as_str() == codes::ASSEMBLY_NONFINITE.as_str() => {
                        Ok((vec![], f64::INFINITY))
                    }
                    Err(e) => Err(e),
                }
            };
            let (r, n) = at(&u)?;
            let mut best = Residual {
                u: None,
                r,
                norm: n,
                halvings: 0,
                load: load.get(),
                known,
            };
            let Some((last, before)) = search else {
                return Ok(best);
            };
            let (from, step) = &*last;
            // Smaller by a little, for the length of the step (Armijo).
            let good = |n: f64, w: f64| n <= enough || n <= (1.0 - 1e-4 * w) * before;
            let mut w = 1.0;
            for k in 1..=HALVINGS {
                if good(best.norm, w) {
                    break;
                }
                w *= 0.5;
                let x: Vec<f64> = from.iter().zip(step).map(|(x, d)| x + w * d).collect();
                let x = s.apply_constraints(&x, t, 0, false)?;
                let (r, norm) = at(&x)?;
                if norm < best.norm {
                    best = Residual {
                        u: Some(x),
                        r,
                        norm,
                        halvings: k,
                        ..best
                    };
                }
            }
            Ok(best)
        }
    }

    /// Takes a residual, for the next [`Newton::update`].
    pub fn take(&mut self, r: Residual) {
        if let Some(u) = r.u {
            self.u = Arc::new(u);
        }
        self.halvings += r.halvings;
        if self.norms.is_empty() && r.load.is_finite() {
            self.from = self.from.max(r.load);
            self.known = r.known;
        }
        self.r = r.r;
        self.norms.push(r.norm);
    }

    /// Takes a residual and says what it means. `nonlinear.diverged` when it
    /// is not finite, or much larger than it was.
    pub fn check(&mut self, r: Residual) -> Res<NewtonStep> {
        let n = r.norm;
        let least = self.norms.iter().copied().fold(f64::INFINITY, f64::min);
        self.take(r);
        let (k, max) = (self.iterations(), self.limits.max_iterations);
        if !n.is_finite() || (n > DIVERGED * least && n > self.limits.atol && least > 0.0) {
            return Err(ErrorObject::new(
                codes::NONLINEAR_DIVERGED,
                format!(
                    "Newton diverged in iteration {k} at t = {}: the residual went from {least:.1e} to {n:.1e} ({})",
                    self.t,
                    history(&self.norms)
                ),
            )
            .with_detail("residuals", json!(self.norms))
            .with_stage("solve")
            .with_hint("set [nonlinear] line_search = true, start closer with [initial], or raise the load in steps with [time] end and dt0; in a problem with time steps take a smaller dt0"));
        }
        Ok(if n <= self.enough() || (k > 0 && n == 0.0) {
            NewtonStep::Converged
        } else if at_floor(&self.norms, self.first()) {
            self.at_floor = true;
            NewtonStep::Converged
        } else if k >= max {
            NewtonStep::GivesUp
        } else {
            NewtonStep::GoesOn
        })
    }

    /// The warning when it converged at the round-off floor, not at the
    /// tolerance that was asked for.
    pub fn round_off(&self) -> Option<ErrorObject> {
        let last = self.norms.last().filter(|_| self.at_floor)?;
        let m = format!(
            "Newton stopped at t = {} with the residual {last:.1e}, where round-off keeps it; {:.1e} was asked for ([nonlinear] rtol = {:e})",
            self.t,
            self.enough(),
            self.limits.rtol
        );
        let rel = last / self.first();
        let w = ErrorObject::new(fem_ids::warnings::NONLINEAR_ROUND_OFF, m);
        Some(
            w.with_stage("solve")
                .with_detail("residuals", json!(self.norms))
                .with_hint(format!("the solution is as exact as the linear solver makes it; [nonlinear] rtol = {:.0e} asks for no more than that", 10.0 * rel)),
        )
    }

    /// Whether the next step needs a new Jacobian (`jacobian_every`).
    pub fn wants_jacobian(&self) -> bool {
        self.jac.is_none() || self.iterations() % self.limits.jacobian_every.max(1) == 0
    }

    /// The Jacobian at the iterate, as a task.
    pub fn jacobian(
        &self,
        alloc: &Arc<Allocator>,
    ) -> impl FnOnce(&TaskCtx) -> Res<Arc<PxfObject>> + Send + 'static {
        let (s, u, t) = (self.sys.clone(), self.u.clone(), self.t);
        let (alloc, step) = (alloc.clone(), self.step.clone());
        move |ctx| {
            let j = match &step {
                Some(e) => e.jacobian(&s, ctx, t, &u)?,
                None => s.matrix(ctx, &[(1.0, &s.jacobian)], At::state(t, &u))?,
            };
            j.to_pxf(&alloc, s.forms.unit())
                .map(Arc::new)
                .map_err(|e| ErrorObject::new(e.code(), e.to_string()))
        }
    }

    /// Takes the Jacobian for the steps from here on.
    pub fn set_jacobian(&mut self, a: Arc<PxfObject>) {
        self.jac = Some(a);
    }

    /// Solves with the Jacobian and moves the iterate.
    pub fn update(
        &mut self,
        eng: &Engine,
        host: &Host,
        cx: Option<&ServiceCtx<'_>>,
        slot: &str,
    ) -> Res<()> {
        let none = || ErrorObject::new(codes::PLAN_PROBLEM, "no Jacobian to solve with");
        // Kept only as long as it is needed: it is large.
        let a = self.jac.take().ok_or_else(none)?;
        let neg: Vec<f64> = self.r.iter().map(|v| -v).collect();
        let b = eng.vector(&neg, self.sys.forms.unit())?;
        let (du, _) = eng.linalg_solve(host, cx, slot, &a, b, None)?;
        if self.limits.jacobian_every > 1 {
            self.jac = Some(a);
        }
        let du = fem_assembly::vector_from_pxf(&du)
            .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        if du.len() != self.u.len() {
            let (got, want) = (du.len(), self.u.len());
            return Err(ErrorObject::new(
                codes::HOST_PORT_TYPE,
                format!("linalg.{slot} returned {got} values for {want} dofs"),
            ));
        }
        let u: Vec<f64> = self.u.iter().zip(&du).map(|(x, d)| x + d).collect();
        let new = self.sys.apply_constraints(&u, self.t, 0, false)?;
        self.updates += 1;
        let old = std::mem::replace(&mut self.u, Arc::new(new));
        if self.limits.line_search {
            self.last = Some(Arc::new((Arc::unwrap_or_clone(old), du)));
        }
        Ok(())
    }
}

/// The residuals of all iterations, short.
pub(crate) fn history(norms: &[f64]) -> String {
    let all: Vec<String> = norms.iter().map(|n| format!("{n:.1e}")).collect();
    match all.len() {
        0..=12 => all.join(", "),
        n => format!("{}, ..., {}", all[..3].join(", "), all[n - 8..].join(", ")),
    }
}

impl Newton {
    /// The error when the iterations are used up: what the residuals did,
    /// and what helps then.
    pub fn gave_up(&self, t: f64) -> ErrorObject {
        let (n, k) = (&self.norms, self.iterations());
        let last = n.last().copied().unwrap_or(0.0);
        // The mean factor per iteration at the end.
        let back = n.len().saturating_sub(1).min(4);
        let before = n[n.len() - 1 - back];
        let factor = (last / before).powf(1.0 / back.max(1) as f64);
        let (what, hint) = if factor > 1.05 {
            (
                "grow".to_string(),
                "it diverges: set [nonlinear] line_search = true, start closer with [initial], or raise the load in steps with [time] end and dt0",
            )
        } else if factor > 0.9 {
            (
                format!("stay near {last:.1e}"),
                "it stagnates: when that is small enough, loosen [nonlinear] rtol or atol; when not, set its line_search = true, and check a derivative that a module gives by hand",
            )
        } else {
            (
                format!("still shrink, {factor:.2} times per iteration"),
                "it is on its way: raise [nonlinear] max_iterations, or start closer with [initial] or load steps",
            )
        };
        ErrorObject::new(
            codes::NONLINEAR_NOT_CONVERGED,
            format!(
                "Newton did not converge in {k} iteration(s) at t = {t}: the residuals {what} ({}); {:.1e} is enough",
                history(n),
                self.enough()
            ),
        )
        .with_stage("solve")
        .with_detail("residuals", json!(n))
        .with_hint(hint)
    }
}

/// Puts the next module of `u`'s `fallback` in the slot, after `why` ended
/// `old`; gives `why` back when there is none left.
pub(crate) fn next_module(
    host: &Host,
    u: &mut fem_plan::resolve::SlotUse,
    old: &str,
    why: ErrorObject,
) -> Res<()> {
    if u.fallback.is_empty() {
        return Err(why);
    }
    let next = u.fallback.remove(0);
    let rec = host.registry().resolve(&next)?;
    host.warn(
        ErrorObject::new(
            fem_ids::warnings::HOST_FALLBACK,
            format!(
                "{}: {old} failed; going on with its fallback {}",
                u.slot,
                rec.label()
            ),
        )
        .with_module(u.record.id.as_str())
        .with_stage(u.stage)
        .with_cause(why),
    );
    u.params = known_params(rec, &u.params);
    u.record = Arc::new(rec.clone());
    u.module_ref = next;
    Ok(())
}

/// The params in `given` that a module's `[parameters]` know: a fallback
/// gets those of the module it stands in for.
pub(crate) fn known_params(
    rec: &fem_host::ModuleRecord,
    given: &Map<String, Value>,
) -> Map<String, Value> {
    let Some(known) = rec.manifest.parameters.get("properties") else {
        return given.clone();
    };
    let kept = given.iter().filter(|(k, _)| known.get(k).is_some());
    kept.map(|(k, v)| (k.clone(), v.clone())).collect()
}

/// Checks a matrix against `matrix_kinds` of the solver that is about to
/// get it. The plan did so for the matrices it could judge.
fn takes_matrix(i: &fem_host::Instance, slot: &str, a: &PxfObject) -> Res<()> {
    let kinds = i.capability("matrix_kinds").and_then(Value::as_array);
    let kinds: Vec<&str> = kinds
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    if kinds.is_empty() || kinds.contains(&"general") {
        return Ok(());
    }
    let err = |e: fem_assembly::AssemblyError| ErrorObject::new(e.code(), e.to_string());
    let m = fem_assembly::CsrMatrix::from_pxf(a).map_err(err)?;
    let what = if !m.is_symmetric_to(1e-10) {
        "is not symmetric"
    } else if !kinds.contains(&"symmetric") && !m.diagonal().iter().all(|d| *d > 0.0) {
        "is not positive definite (its diagonal has an entry that is not positive)"
    } else {
        return Ok(());
    };
    Err(ErrorObject::new(
        codes::PLAN_PORT_MISMATCH,
        format!(
            "{} in linalg.{slot} solves with {} matrices only (capability matrix_kinds), and this matrix {what}",
            i.record.label(),
            kinds.join(" and ")
        ),
    )
    .with_module(i.record.id.as_str())
    .with_stage("solve")
    .with_hint("use a solver for general matrices, such as fem.ref.direct"))
}

fn staged(mut s: CallSpec) -> CallSpec {
    s.stage = Some(fem_ids::StageId::new("solve"));
    s
}
