//! The kernel state shared by the scheduler and the core.* services: the
//! runtime, the store, the discretized system, the linalg slots and the
//! handles modules hold (`h:<n>`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use fem_host::{CallSpec, Host, InstanceId, ServiceCtx};
use fem_ids::{Hash256, HistoryId, IdGen, ObjectId, TaskId, codes};
use fem_plan::resolve::NewtonSettings;
use fem_pxf::PxfObject;
use fem_runtime::{Runtime, TaskCtx, TaskMode, TaskSpec};
use fem_schema::ErrorObject;
use fem_shm::Allocator;
use fem_store::{Owner, Store};
use fem_units::Unit;
use serde_json::{Map, Value, json};

use crate::system::{At, System};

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
    /// Content hash of the matrix last set up.
    pub setup: Option<Hash256>,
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
}

/// What a `h:<n>` names.
#[derive(Clone, Debug)]
pub enum Handle {
    /// A history series.
    History(HistoryId),
    /// A factorization: slot and matrix hash.
    Factor(String, Arc<PxfObject>),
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
    /// `[nonlinear]` (D-128).
    pub nonlinear: std::sync::OnceLock<NewtonSettings>,
    /// Time unit of the run (vectors of rates).
    pub time_unit: Unit,
    /// States a module emitted (`core.output.emit`), with their times;
    /// the scheduler writes them after the call.
    pub emitted: Mutex<Vec<(f64, Vec<f64>)>>,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("grant", &self.grant)
            .finish()
    }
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
            nonlinear: std::sync::OnceLock::new(),
            time_unit: Unit::ONE,
            emitted: Mutex::new(Vec::new()),
        }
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
        host.warn(ErrorObject::new(
            fem_ids::warnings::LINALG_FALLBACK,
            format!(
                "linalg.{slot}: {} failed ({}: {}); going on with its fallback {next}",
                s.module_ref,
                why.code.as_str(),
                why.message
            ),
        ));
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
        let h = a.content_hash();
        let same = self
            .linalg
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(slot)
            .is_some_and(|s| s.setup == Some(h));
        if !same {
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
        let mut spec = staged(CallSpec::run("solve").input("rhs", b));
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
        if report.get("converged") == Some(&Value::Bool(false)) {
            return Err(ErrorObject::new(
                codes::LINALG_NOT_CONVERGED,
                format!("linalg.{slot} did not converge: {report}"),
            )
            .with_stage("solve"));
        }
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
        let id = self.slot_instance(host, slot)?;
        let mut spec = staged(CallSpec::run("eigen").input("a", a));
        if let Some(b) = b {
            spec = spec.input("b", b);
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
        Ok((r, report.unwrap_or(Value::Null)))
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
    /// runs the scheduler repeats the same steps as nodes.
    pub fn newton(
        &self,
        host: &Host,
        cx: Option<&ServiceCtx<'_>>,
        slot: &str,
        u0: &[f64],
        t: f64,
        limits: NewtonSettings,
    ) -> Res<(Newton, bool)> {
        let mut n = Newton::new(self.system()?, u0, t, limits)?;
        loop {
            let r = self.par("residual", n.residual())?;
            match n.check(r) {
                NewtonStep::Converged => return Ok((n, true)),
                NewtonStep::GivesUp => return Ok((n, false)),
                NewtonStep::GoesOn => {}
            }
            let a = self.par("jacobian", n.jacobian(&self.alloc))?;
            n.update(self, host, cx, slot, a)?;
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

/// Newton on the stationary residual (D-101): `J(u) du = -R(u)`,
/// `u += du`.
pub struct Newton {
    sys: Arc<System>,
    /// The iterate.
    pub u: Arc<Vec<f64>>,
    t: f64,
    limits: NewtonSettings,
    free: Vec<bool>,
    r: Vec<f64>,
    /// The residual norm of every iterate.
    pub norms: Vec<f64>,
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
            u: Arc::new(u),
            t,
            limits,
            free,
            r: vec![],
            norms: vec![],
        })
    }

    /// Updates done.
    pub fn iterations(&self) -> u32 {
        self.norms.len().saturating_sub(1) as u32
    }

    /// The residual at the iterate, as a task.
    pub fn residual(&self) -> impl FnOnce(&TaskCtx) -> Res<Vec<f64>> + Send + 'static {
        let (s, u, t) = (self.sys.clone(), self.u.clone(), self.t);
        move |ctx| s.vector(ctx, &s.residual, At::state(t, &u))
    }

    /// Takes a residual and says what it means.
    pub fn check(&mut self, r: Vec<f64>) -> NewtonStep {
        let own = r.iter().zip(&self.free).filter(|(_, f)| **f);
        let n = own.map(|(v, _)| v * v).sum::<f64>().sqrt();
        self.r = r;
        self.norms.push(n);
        let (k, l) = (self.iterations(), self.limits);
        if n <= l.atol + l.rtol * self.norms[0] || (k > 0 && n == 0.0) {
            NewtonStep::Converged
        } else if k >= l.max_iterations {
            NewtonStep::GivesUp
        } else {
            NewtonStep::GoesOn
        }
    }

    /// The Jacobian at the iterate, as a task.
    pub fn jacobian(
        &self,
        alloc: &Arc<Allocator>,
    ) -> impl FnOnce(&TaskCtx) -> Res<Arc<PxfObject>> + Send + 'static {
        let (s, u, t) = (self.sys.clone(), self.u.clone(), self.t);
        let alloc = alloc.clone();
        move |ctx| {
            let j = s.matrix(ctx, &[(1.0, &s.jacobian)], At::state(t, &u))?;
            j.to_pxf(&alloc, s.forms.unit())
                .map(Arc::new)
                .map_err(|e| ErrorObject::new(e.code(), e.to_string()))
        }
    }

    /// Solves with the Jacobian `a` and moves the iterate.
    pub fn update(
        &mut self,
        eng: &Engine,
        host: &Host,
        cx: Option<&ServiceCtx<'_>>,
        slot: &str,
        a: Arc<PxfObject>,
    ) -> Res<()> {
        let neg: Vec<f64> = self.r.iter().map(|v| -v).collect();
        let b = eng.vector(&neg, self.sys.forms.unit())?;
        let (du, _) = eng.linalg_solve(host, cx, slot, &a, b, None)?;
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
        self.u = Arc::new(self.sys.apply_constraints(&u, self.t, 0, false)?);
        Ok(())
    }
}

fn staged(mut s: CallSpec) -> CallSpec {
    s.stage = Some(fem_ids::StageId::new("solve"));
    s
}
