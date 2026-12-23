//! The kernel state shared by the scheduler and the core.* services: the
//! runtime, the store, the discretized system, the linalg slots and the
//! handles modules hold (`h:<n>`).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, RwLock};

use fem_host::{CallSpec, Host, InstanceId, ServiceCtx};
use fem_ids::{Hash256, HistoryId, IdGen, ObjectId, TaskId, codes};
use fem_pxf::PxfObject;
use fem_runtime::{Runtime, TaskCtx, TaskError, TaskMode, TaskSpec};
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
    /// Cores granted to one kernel task (D-052).
    pub grant: usize,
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
        let alloc = Arc::new(Allocator::new(fem_store::StoreHook::new(
            store.budget().clone(),
        )));
        Engine {
            rt,
            alloc,
            store: Arc::new(Mutex::new(store)),
            sys: RwLock::new(None),
            linalg: Mutex::new(BTreeMap::new()),
            handles: Mutex::new(BTreeMap::new()),
            next_handle: Mutex::new(1),
            histories: Mutex::new(BTreeMap::new()),
            tasks: IdGen::new(),
            grant: grant.max(1),
            time_unit: Unit::ONE,
            emitted: Mutex::new(Vec::new()),
        }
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

    /// Runs `f` as one kernel task with the plan's core grant (D-052) and
    /// waits for it. Called from the scheduler thread only (services run
    /// on it too, D-053), so at most one kernel task is in flight.
    pub fn par<R, F>(&self, name: &'static str, f: F) -> Res<R>
    where
        F: FnOnce(&TaskCtx) -> Res<R> + Send + 'static,
        R: Send + 'static,
    {
        let spec = TaskSpec {
            id: self.tasks.next(),
            name,
            mode: TaskMode::Parallel {
                max_cores: self.grant,
            },
        };
        match self.rt.submit(spec, move |ctx| Ok(f(ctx))).wait() {
            Ok(r) => r,
            Err(TaskError::Failed { code, message }) => Err(ErrorObject::new(code, message)),
            Err(e) => Err(ErrorObject::new(e.code(), e.to_string())),
        }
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
            st.put(copy, owner).map_err(store_err)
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

    fn slot_instance(&self, host: &Host, slot: &str) -> Res<InstanceId> {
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
            let spec = staged(CallSpec::run("setup").input("matrix", a.clone()));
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

    /// The kernel's Newton loop on the stationary residual (D-101):
    /// `J(u) du = -R(u)`, `u += du`, until `|R| <= atol + rtol |R_0|`.
    #[allow(clippy::too_many_arguments)]
    pub fn newton(
        &self,
        host: &Host,
        cx: Option<&ServiceCtx<'_>>,
        slot: &str,
        u0: Vec<f64>,
        t: f64,
        atol: f64,
        rtol: f64,
        max_iters: u32,
    ) -> Res<(Vec<f64>, u32, Vec<f64>, bool)> {
        let sys = self.system()?;
        let mut u = sys.apply_constraints(&u0, t, 0, false)?;
        let mut hist = Vec::new();
        let unit = sys.forms.unit();
        let free: Vec<bool> = {
            let mut f = vec![true; sys.n()];
            for d in sys.constrained() {
                f[d as usize] = false;
            }
            f
        };
        let norm = |r: &[f64]| -> f64 {
            r.iter()
                .zip(&free)
                .filter(|(_, f)| **f)
                .map(|(v, _)| v * v)
                .sum::<f64>()
                .sqrt()
        };
        let mut r0 = None;
        for k in 0..=max_iters {
            let s = sys.clone();
            let uu = u.clone();
            let r = self.par("residual", move |ctx| {
                s.vector(ctx, &s.residual, At::state(t, &uu))
            })?;
            let n = norm(&r);
            hist.push(n);
            let r0v = *r0.get_or_insert(n);
            if n <= atol + rtol * r0v || (k > 0 && n == 0.0) {
                return Ok((u, k, hist, true));
            }
            if k == max_iters {
                break;
            }
            let s = sys.clone();
            let uu = u.clone();
            let j = self.par("jacobian", move |ctx| {
                s.matrix(ctx, &[(1.0, &s.jacobian)], At::state(t, &uu))
            })?;
            let a = Arc::new(
                j.to_pxf(&self.alloc, unit, false)
                    .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?,
            );
            let neg: Vec<f64> = r.iter().map(|v| -v).collect();
            let b = self.vector(&neg, unit)?;
            let (du, _) = self.linalg_solve(host, cx, slot, &a, b, None)?;
            let du = fem_assembly::vector_from_pxf(&du)
                .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
            if du.len() != u.len() {
                return Err(ErrorObject::new(
                    codes::HOST_PORT_TYPE,
                    format!(
                        "linalg.{slot} returned {} values for {} dofs",
                        du.len(),
                        u.len()
                    ),
                ));
            }
            for (x, d) in u.iter_mut().zip(&du) {
                *x += d;
            }
            u = sys.apply_constraints(&u, t, 0, false)?;
        }
        Ok((u, max_iters, hist, false))
    }
}

fn staged(mut s: CallSpec) -> CallSpec {
    s.stage = Some(fem_ids::StageId::new("solve"));
    s
}
