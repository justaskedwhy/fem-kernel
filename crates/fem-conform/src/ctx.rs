//! What a test works with: the module, its cases, a kernel around it and
//! the recorder of its calls.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU8;
use std::sync::{Arc, Mutex, MutexGuard};

use fem_assembly::CsrMatrix;
use fem_exec::engine::Engine;
use fem_exec::{Outcome, PlanOptions, Prepared, Session, Status};
use fem_host::{
    CallOutput, CallSpec, Called, GivenModule, Host, HostConfig, InstanceId, ModuleRecord,
    Observer, Registry,
};
use fem_ids::{ErrorCode, Hash256, codes, warnings};
use fem_mesh::{Mesh, RefCellRegistry};
use fem_pxf::{PxfBuilder, PxfObject};
use fem_runtime::{Runtime, RuntimeConfig, TaskCtx};
use fem_schema::ErrorObject;
use fem_schema::generated::iface::Operation;
use fem_shm::{Allocator, NoopHook};
use fem_store::{Store, StoreConfig};
use serde_json::{Map, Value, json};
use toml::Table;

use crate::native;

/// Why a test did not pass.
#[derive(Debug)]
pub enum Stop {
    /// The module failed it.
    Fail(Box<ErrorObject>),
    /// It does not apply to this module.
    Skip(String),
}

impl From<ErrorObject> for Stop {
    fn from(e: ErrorObject) -> Stop {
        Stop::Fail(Box::new(e))
    }
}

/// The result of a test or of a part of one.
pub type R<T = ()> = Result<T, Stop>;

/// A failure with `code`.
pub fn fail<T>(code: ErrorCode, msg: impl Into<String>) -> R<T> {
    Err(ErrorObject::new(code, msg).into())
}

/// The module breaks its interface or its manifest.
pub fn contract<T>(msg: impl Into<String>) -> R<T> {
    fail(codes::CONFORMANCE_CONTRACT, msg)
}

/// The test does not apply.
pub fn skip<T>(why: impl Into<String>) -> R<T> {
    Err(Stop::Skip(why.into()))
}

/// Fails with `conformance.contract` unless `ok`.
pub fn ensure(ok: bool, msg: impl FnOnce() -> String) -> R {
    if ok { Ok(()) } else { contract(msg()) }
}

/// Fails with `conformance.accuracy` when `error` is over `tol` (or is not
/// a number).
pub fn within(error: f64, tol: f64, what: impl FnOnce() -> String) -> R {
    if error <= tol {
        return Ok(());
    }
    let e = ErrorObject::new(
        codes::CONFORMANCE_ACCURACY,
        format!("{}: off by {error:.3e}, allowed {tol:.1e}", what()),
    );
    Err(e
        .with_detail("error", json!(error))
        .with_detail("allowed", tol)
        .into())
}

/// Errors of the kernel's crates as an [`ErrorObject`].
macro_rules! errors {
    ($($t:ty),*) => {$(
        impl From<$t> for Stop {
            fn from(e: $t) -> Stop {
                ErrorObject::new(e.code(), e.to_string()).into()
            }
        }
    )*};
}
errors!(
    fem_pxf::PxfError,
    fem_mesh::MeshError,
    fem_space::SpaceError,
    fem_assembly::AssemblyError,
    fem_form::FormError
);

/// The error at the bottom of a chain: what the module itself said.
pub fn innermost(e: &ErrorObject) -> &ErrorObject {
    e.cause.as_deref().map_or(e, innermost)
}

/// Settings to test the module with (`[[conformance.cases]]`).
#[derive(Clone, Debug)]
pub struct Case {
    /// Params of its slot.
    pub params: Map<String, Value>,
    /// A problem of its own.
    pub problem: Option<PathBuf>,
    /// A form of the pack in its place.
    pub form: Option<String>,
    /// The exact measure of its domain.
    pub measure: Option<f64>,
    /// Convergence order of a time integrator.
    pub order: Option<f64>,
    /// Whether a time integrator is A-stable.
    pub a_stable: bool,
    /// New values of qp_state fields, as expressions.
    pub qp_state: BTreeMap<String, String>,
    /// The time step that a formulation is called with.
    pub dt: f64,
    /// Its name in the weak form and in `qp_state`.
    pub dt_name: Option<String>,
}

/// The time step of a case that names none.
const CASE_DT: f64 = 0.1;

impl Default for Case {
    fn default() -> Case {
        Case {
            params: Map::new(),
            problem: None,
            form: None,
            measure: None,
            order: None,
            a_stable: false,
            qp_state: BTreeMap::new(),
            dt: CASE_DT,
            dt_name: None,
        }
    }
}

/// One recorded call to the module, with its own copies of the objects.
#[derive(Clone, Debug)]
pub struct Record {
    /// `run`, `initialize`, ...
    pub method: String,
    /// Operation of a `run` call.
    pub operation: Option<String>,
    /// Params without the ports.
    pub params: Map<String, Value>,
    /// Inputs.
    pub inputs: Vec<(String, Arc<PxfObject>)>,
    /// Ports asked for.
    pub ports: Vec<(String, String)>,
    /// What came back.
    pub outcome: Result<Reply, ErrorObject>,
    /// Services it asked for without declaring them.
    pub undeclared: Vec<String>,
    /// How long it took.
    pub seconds: f64,
}

/// What a recorded call gave back.
#[derive(Clone, Debug)]
pub struct Reply {
    /// The JSON result.
    pub result: Value,
    /// The outputs.
    pub outputs: Vec<(String, Arc<PxfObject>)>,
}

impl Record {
    /// The call again.
    pub fn spec(&self) -> CallSpec {
        CallSpec {
            method: self.method.clone(),
            operation: self.operation.clone(),
            params: self.params.clone(),
            inputs: self.inputs.clone(),
            outputs: self.ports.clone(),
            ..CallSpec::default()
        }
    }

    /// `generate`, or the method when it is not `run`.
    pub fn name(&self) -> &str {
        self.operation.as_deref().unwrap_or(&self.method)
    }

    /// An output.
    pub fn output(&self, port: &str) -> Option<&Arc<PxfObject>> {
        let r = self.outcome.as_ref().ok()?;
        r.outputs.iter().find(|(p, _)| p == port).map(|(_, o)| o)
    }

    /// The outputs of the port `port` or of the list `port[]`.
    pub fn outputs<'a>(&'a self, port: &'a str) -> impl Iterator<Item = &'a Arc<PxfObject>> {
        let all = self.outcome.as_ref().ok().into_iter();
        let all = all.flat_map(|r| &r.outputs);
        all.filter(move |(p, _)| p.split('[').next() == Some(port))
            .map(|(_, o)| o)
    }

    /// An input.
    pub fn input(&self, port: &str) -> Option<&Arc<PxfObject>> {
        self.inputs.iter().find(|(p, _)| p == port).map(|(_, o)| o)
    }
}

/// Calls kept per test, and the most bytes their objects may take.
const KEPT_CALLS: usize = 4000;
const KEPT_BYTES: usize = 512 << 20;

#[derive(Default)]
struct Recorder {
    calls: Vec<Record>,
    bytes: usize,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A copy in memory of its own.
fn copy(alloc: &Allocator, o: &PxfObject) -> fem_pxf::Result<PxfObject> {
    let h = o.header();
    let mut b = PxfBuilder::new(alloc, &h.schema, h.meta.clone());
    let mut slots = Vec::new();
    for (path, a) in o.arrays() {
        slots.push(b.array(path.as_str(), a.dtype(), a.shape(), a.unit())?);
    }
    for (slot, a) in slots.into_iter().zip(o.arrays().values()) {
        b.fill_bytes(slot, a.read()?.bytes())?;
    }
    b.finish()
}

fn copies(alloc: &Allocator, v: &[(String, Arc<PxfObject>)]) -> Vec<(String, Arc<PxfObject>)> {
    v.iter()
        .filter_map(|(p, o)| Some((p.clone(), Arc::new(copy(alloc, o).ok()?))))
        .collect()
}

fn observer(rec: Arc<Mutex<Recorder>>, alloc: Arc<Allocator>, module: ModuleRecord) -> Observer {
    Observer(Arc::new(move |c: &Called<'_>| {
        if c.instance.record.id != module.id {
            return;
        }
        let mut g = lock(&rec);
        if g.calls.len() >= KEPT_CALLS || g.bytes >= KEPT_BYTES {
            return;
        }
        let inputs = copies(&alloc, &c.spec.inputs);
        let outcome = match c.outcome {
            Ok(o) => Ok(Reply {
                result: o.result.clone(),
                outputs: copies(&alloc, &o.outputs),
            }),
            Err(e) => Err(e.clone()),
        };
        let size =
            |v: &[(String, Arc<PxfObject>)]| v.iter().map(|(_, o)| o.nbytes()).sum::<usize>();
        g.bytes += size(&inputs) + outcome.as_ref().map_or(0, |o| size(&o.outputs));
        g.calls.push(Record {
            method: c.spec.method.clone(),
            operation: c.spec.operation.clone(),
            params: c.spec.params.clone(),
            inputs,
            ports: c.spec.outputs.clone(),
            outcome,
            undeclared: c.undeclared.to_vec(),
            seconds: c.seconds,
        });
    }))
}

/// The module started by a kernel of its own, for calls without a problem.
pub struct Rig {
    /// The kernel's host.
    pub host: Arc<Host>,
    /// Its engine, without a system.
    pub engine: Arc<Engine>,
    /// The module.
    pub id: InstanceId,
    /// What stops with it, when the kernel is that of a problem.
    pub prepared: Option<Box<Prepared>>,
}

impl std::fmt::Debug for Rig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Rig({:?})", self.id)
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.host.shutdown_all();
    }
}

impl Rig {
    /// Calls the module. The outputs of the interface are asked for unless
    /// `spec` names some.
    pub fn call(&self, mut spec: CallSpec) -> Result<CallOutput, ErrorObject> {
        if let (true, Some(op)) = (spec.outputs.is_empty(), spec.operation.as_deref()) {
            let ty = self.host.instance(self.id).map(|i| i.record.module_type());
            spec.outputs = output_ports(ty.as_deref().unwrap_or_default(), op);
        }
        self.host.call(self.id, spec)
    }

    /// Runs `f` with the kernel's cores.
    pub fn par<T: Send + 'static>(
        &self,
        f: impl FnOnce(&TaskCtx) -> Result<T, ErrorObject> + Send + 'static,
    ) -> R<T> {
        Ok(self.engine.par("conform", f)?)
    }

    /// Memory for objects.
    pub fn alloc(&self) -> &Arc<Allocator> {
        self.host.allocator()
    }

    /// One output of a call that must have it.
    pub fn output(&self, spec: CallSpec, port: &str) -> R<Arc<PxfObject>> {
        let op = spec.operation.clone().unwrap_or_default();
        match self.call(spec)?.output(port) {
            Some(o) => Ok(o.clone()),
            None => fail(codes::HOST_PORT_TYPE, format!("{op} returned no {port}")),
        }
    }
}

/// An operation of a module type, or a hook.
pub fn operation(ty: &str, op: &str) -> Option<Operation> {
    let of_type = fem_schema::iface::descriptor(ty);
    let of_type = of_type.and_then(|i| fem_schema::iface::operation(i, op));
    if of_type.is_some() {
        return of_type.cloned();
    }
    let h = fem_schema::hook::descriptor(op)?;
    let v = json!({
        "name": op, "required": true, "params": h.params,
        "inputs": h.inputs, "outputs": h.outputs,
    });
    serde_json::from_value(v).ok()
}

/// The PXF output ports an operation declares.
fn output_ports(ty: &str, op: &str) -> Vec<(String, String)> {
    let Some(o) = operation(ty, op) else {
        return vec![];
    };
    let ports = o.outputs.iter().flat_map(|p| p.iter());
    ports
        .map(|(k, v)| (k.clone(), v.to_string()))
        .filter(|(_, v)| {
            let t = fem_schema::iface::PortType::parse(v);
            let mut names = t.alternatives.iter();
            names.any(|(n, _)| fem_pxf::spec_for(&format!("{n}/1.0")).is_some())
        })
        .collect()
}

/// What one run of the module's usual calls left behind.
#[derive(Debug)]
pub struct Sample {
    /// The calls, `initialize` and `configure` included.
    pub calls: Vec<Record>,
    /// Warnings of the kernels it ran in.
    pub warnings: Vec<ErrorObject>,
}

/// What a test gets.
pub struct Ctx {
    /// The module.
    pub module: ModuleRecord,
    /// Its cases; at least one.
    pub cases: Vec<Case>,
    /// Memory outside every kernel.
    pub alloc: Arc<Allocator>,
    /// Measurements of a perf test.
    pub metrics: BTreeMap<String, f64>,
    /// Warnings of the running test.
    pub warnings: Vec<String>,
    /// The tolerance the manifest loosened: default and used.
    pub loosened: Option<(f64, f64)>,
    pub(crate) test: String,
    pub(crate) sampler: fn(&mut Ctx) -> R,
    rt: Arc<Runtime>,
    tmp: tempfile::TempDir,
    folders: usize,
    recorder: Arc<Mutex<Recorder>>,
    kernel_warnings: Vec<ErrorObject>,
    sample: Option<Arc<Sample>>,
}

impl std::fmt::Debug for Ctx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Ctx({}, {})", self.module.id, self.test)
    }
}

impl Ctx {
    /// A context for `module`, whose usual calls are made by `sampler`.
    pub fn new(module: ModuleRecord, sampler: fn(&mut Ctx) -> R) -> Result<Ctx, ErrorObject> {
        let given = module.manifest.conformance.as_ref();
        let cases = given.iter().flat_map(|c| &c.cases).map(|c| Case {
            params: c.params.clone(),
            problem: c.problem.as_ref().map(|p| module.root.join(p)),
            form: c.form.map(|f| f.to_string()),
            measure: c.measure,
            order: c.order,
            a_stable: c.a_stable.unwrap_or(false),
            qp_state: c.qp_state.clone().into_iter().collect(),
            dt: c.dt.unwrap_or(CASE_DT),
            dt_name: c.dt_name.as_ref().map(|n| n.to_string()),
        });
        let mut cases: Vec<Case> = cases.collect();
        if cases.is_empty() {
            cases.push(Case::default());
        }
        let rt = Runtime::new(RuntimeConfig::with_cores(2));
        let io = |e: std::io::Error| {
            ErrorObject::new(codes::PXF_IO, format!("no folder for the test runs: {e}"))
        };
        Ok(Ctx {
            module,
            cases,
            alloc: Arc::new(Allocator::new(Arc::new(NoopHook))),
            metrics: BTreeMap::new(),
            warnings: vec![],
            loosened: None,
            test: String::new(),
            sampler,
            rt: rt.map_err(|e| ErrorObject::new(e.code(), e.to_string()))?,
            tmp: tempfile::tempdir().map_err(io)?,
            folders: 0,
            recorder: Arc::default(),
            kernel_warnings: vec![],
            sample: None,
        })
    }

    /// How a problem file names the module: `id@=version`.
    pub fn reference(&self) -> String {
        format!("{}@={}", self.module.id, self.module.version)
    }

    /// Starts test `id`.
    pub(crate) fn begin(&mut self, id: &str) {
        self.test = id.into();
        self.metrics.clear();
        self.warnings.clear();
        self.loosened = None;
        self.kernel_warnings.clear();
        *lock(&self.recorder) = Recorder::default();
    }

    /// The tolerance of the running test: `default`, or what the manifest
    /// says, at most `cap`. Every test has its own cap: beyond it, a pass
    /// would no longer say what the test is about (D-116, D-169).
    pub fn tol(&mut self, default: f64, cap: f64) -> f64 {
        let c = self.module.manifest.conformance.as_ref();
        let Some(&asked) = c.and_then(|c| c.tolerances.get(&self.test)) else {
            return default;
        };
        let used = asked.min(cap);
        if used < asked {
            let w = format!(
                "the tolerance {asked:e} is over {cap:e}, the most that this test allows; {used:e} used"
            );
            self.warnings.push(w);
        }
        if used > default {
            self.loosened = Some((default, used));
        }
        used
    }

    /// A capability with the default of the interface.
    pub fn capability(&self, key: &str) -> Value {
        if let Some(v) = self.module.capability(key) {
            return v.clone();
        }
        let iface = fem_schema::iface::descriptor(&self.module.module_type());
        let c = iface.and_then(|i| i.capabilities.get(key));
        c.and_then(|c| serde_json::to_value(c).ok())
            .map_or(Value::Null, |c| c["default"].clone())
    }

    /// Whether a capability is `true`.
    pub fn can(&self, key: &str) -> bool {
        self.capability(key) == Value::Bool(true)
    }

    /// A capability that is a list of names.
    pub fn list(&self, key: &str) -> Vec<String> {
        let v = self.capability(key);
        let v = v.as_array().into_iter().flatten();
        v.filter_map(Value::as_str).map(str::to_string).collect()
    }

    /// Whether the list `key` has `name`.
    pub fn has(&self, key: &str, name: &str) -> bool {
        self.list(key).iter().any(|x| x == name)
    }

    /// A new empty folder that lives as long as the context.
    pub fn folder(&mut self) -> R<PathBuf> {
        self.folders += 1;
        let d = self.tmp.path().join(self.folders.to_string());
        match std::fs::create_dir_all(&d) {
            Ok(()) => Ok(d),
            Err(e) => fail(codes::PXF_IO, format!("{}: {e}", d.display())),
        }
    }

    fn given(&self) -> Vec<GivenModule> {
        let mut v = native::modules(&self.alloc);
        v.push(GivenModule {
            record: self.module.clone(),
            open: None,
        });
        v
    }

    fn observer(&self) -> Observer {
        observer(
            self.recorder.clone(),
            self.alloc.clone(),
            self.module.clone(),
        )
    }

    /// The module started with the params of a case.
    pub fn rig(&mut self, params: &Map<String, Value>) -> R<Rig> {
        self.rig_with(params, |_| {})
    }

    /// The same with other settings of the host.
    pub fn rig_with(
        &mut self,
        params: &Map<String, Value>,
        tweak: impl FnOnce(&mut HostConfig),
    ) -> R<Rig> {
        let dir = self.folder()?;
        let store = StoreConfig::new(dir.join("spill"), dir.join("cache"));
        let store = Store::new(store).map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        let engine = Arc::new(Engine::new(self.rt.clone(), store, 2));
        let mut hc = HostConfig::new(&dir);
        hc.dev = true;
        hc.threads = 2;
        hc.given = self.given();
        hc.observer = Some(self.observer());
        tweak(&mut hc);
        let reg = Registry::from_records(Vec::new());
        let host = Host::new(hc, reg, self.rt.clone(), engine.alloc.clone());
        let host = Arc::new(host);
        fem_exec::services::register(&host, &engine)?;
        let name = self.module.module_type();
        let started = host.start(&self.reference(), &name, Value::Object(params.clone()));
        match started {
            Ok(id) => Ok(Rig {
                host,
                engine,
                id,
                prepared: None,
            }),
            Err(e) => {
                host.shutdown_all();
                Err(e.into())
            }
        }
    }

    /// Keeps the warnings of a rig that is done.
    pub fn done(&mut self, rig: Rig) {
        self.kernel_warnings.extend(rig.host.warnings());
    }

    fn session(&mut self, problem: &Table) -> R<Session> {
        let dir = self.folder()?;
        self.session_in(&dir, problem, 2)
    }

    fn session_in(&self, dir: &Path, problem: &Table, threads: usize) -> R<Session> {
        let file = dir.join("problem.toml");
        let text = toml::to_string(problem).map_err(|e| {
            ErrorObject::new(codes::SCHEMA_SYNTAX, format!("the test problem: {e}"))
        })?;
        if let Err(e) = std::fs::write(&file, text) {
            return fail(codes::PXF_IO, format!("{}: {e}", file.display()));
        }
        let mut o = PlanOptions::new(&file);
        o.threads = Some(threads);
        o.dev = true;
        // A problem of the module's own may use the reference modules.
        o.isolated = !self.cases.iter().any(|c| c.problem.is_some());
        o.given = self.given();
        o.observer = Some(self.observer());
        Session::open(o).map_err(|o| of_outcome(&o))
    }

    /// Runs a problem to its end. An `[expect]` that does not hold is not an
    /// error here.
    pub fn run(&mut self, problem: &Table) -> R<Outcome> {
        let o = self.session(problem)?.run();
        self.kernel_warnings.extend(o.warnings.clone());
        match o.status {
            Status::Ok | Status::ExpectFailed => Ok(o),
            _ => Err(of_outcome(&o)),
        }
    }

    /// Runs a problem and gives the value of `quantity`, such as
    /// `error.l2`.
    pub fn measure(&mut self, problem: &Table, quantity: &str) -> R<f64> {
        let mut p = problem.clone();
        crate::problems::ask(&mut p, quantity);
        let o = self.run(&p)?;
        match o.expect.iter().find(|e| e.name == quantity) {
            Some(e) => Ok(e.value),
            None => fail(codes::EXPECT_FAILED, format!("{quantity} was not measured")),
        }
    }

    /// Everything of a problem before its solve.
    pub fn prepare(&mut self, problem: &Table) -> R<Prepared> {
        let r = self.session(problem)?.prepare();
        r.map_err(|o| of_outcome(&o))
    }

    /// The problem of a case, its paths independent of the folder.
    pub fn problem(&self, case: &Case) -> R<Table> {
        if let Some(f) = case.form.as_deref().and_then(fem_fixtures::form) {
            return Ok(crate::problems::form(f, "tri", 4, 1));
        }
        let Some(file) = &case.problem else {
            return skip("the case has no problem");
        };
        let bad =
            |e: String| ErrorObject::new(codes::SCHEMA_SYNTAX, format!("{}: {e}", file.display()));
        let text = std::fs::read_to_string(file).map_err(|e| bad(e.to_string()))?;
        let mut p: Table = text
            .parse()
            .map_err(|e: toml::de::Error| bad(e.to_string()))?;
        let dir = std::path::absolute(file).unwrap_or_else(|_| file.clone());
        let dir = dir.parent().unwrap_or(Path::new(".")).to_path_buf();
        let absolute = |list: Option<&mut toml::Value>| {
            let all = list
                .and_then(toml::Value::as_array_mut)
                .into_iter()
                .flatten();
            for f in all {
                if let Some(s) = f.as_str() {
                    *f = dir.join(s).display().to_string().into();
                }
            }
        };
        absolute(p.get_mut("include"));
        absolute(p.get_mut("geometry").and_then(|g| g.get_mut("files")));
        if let Some(name) = &case.dt_name {
            let units = p.get("units").cloned();
            let units = units.map(|u| u.try_into::<fem_schema::generated::problem::Units>());
            let units = units.transpose().map_err(|e| bad(e.to_string()))?;
            let units = fem_plan::units::UnitCtx::new(units.as_ref());
            let unit = units.map_or("1".into(), |u| u.time_unit().to_string());
            let mut step = Table::new();
            step.insert("value".into(), case.dt.into());
            step.insert("units".into(), unit.into());
            let all = crate::problems::at(&mut p, &["coefficients"]);
            if all.insert(name.clone(), step.into()).is_some() {
                return contract(format!(
                    "dt_name = {name:?}: the problem of the case has a coefficient of that name"
                ));
            }
        }
        Ok(p)
    }

    /// A problem up to its solve, as a [`Rig`] around its engine.
    pub fn prepared(&mut self, problem: &Table) -> R<Rig> {
        self.prepared_with(problem, 2)
    }

    /// The same with a number of threads.
    pub fn prepared_with(&mut self, problem: &Table, threads: usize) -> R<Rig> {
        let dir = self.folder()?;
        self.prepared_in(&dir, problem, threads)
    }

    /// The same problem one run after the other in one folder, so that the
    /// second finds the cache of the first.
    pub fn prepared_twice(&mut self, problem: &Table) -> R<[Rig; 2]> {
        let dir = self.folder()?;
        let first = self.prepared_in(&dir, problem, 2)?;
        Ok([first, self.prepared_in(&dir, problem, 2)?])
    }

    /// The engine of a problem that the module has no part in.
    pub fn reference_rig(&mut self, problem: &Table) -> R<Rig> {
        let p = self.prepare(problem)?;
        Ok(Rig {
            host: p.host.clone(),
            engine: p.engine.clone(),
            id: InstanceId(0),
            prepared: Some(Box::new(p)),
        })
    }

    fn prepared_in(&self, dir: &Path, problem: &Table, threads: usize) -> R<Rig> {
        let p = self.session_in(dir, problem, threads)?.prepare();
        let p = p.map_err(|o| of_outcome(&o))?;
        let own = p.host.instances();
        let own = own.iter().find(|i| i.record.id == self.module.id);
        let Some(id) = own.map(|i| i.id) else {
            return contract("the test problem did not start the module");
        };
        Ok(Rig {
            host: p.host.clone(),
            engine: p.engine.clone(),
            id,
            prepared: Some(Box::new(p)),
        })
    }

    /// The calls to the module so far in this test.
    pub fn calls(&self) -> Vec<Record> {
        lock(&self.recorder).calls.clone()
    }

    /// The usual calls of the module, made once per process.
    pub fn sample(&mut self) -> R<Arc<Sample>> {
        if let Some(s) = &self.sample {
            return Ok(s.clone());
        }
        let s = Arc::new(self.sample_again()?);
        self.sample = Some(s.clone());
        Ok(s)
    }

    /// The usual calls made anew.
    pub fn sample_again(&mut self) -> R<Sample> {
        let (seen, warned) = (lock(&self.recorder).calls.len(), self.kernel_warnings.len());
        (self.sampler)(self)?;
        let calls = lock(&self.recorder).calls[seen..].to_vec();
        if !calls.iter().any(|c| c.method == "run") {
            return contract("the test problems never called the module");
        }
        Ok(Sample {
            calls,
            warnings: self.kernel_warnings[warned..].to_vec(),
        })
    }

    /// A flag that asks running calls to end.
    pub fn cancelled() -> Arc<AtomicU8> {
        Arc::new(AtomicU8::new(2))
    }

    /// Writes the recorded calls of the running test below `dir`.
    pub(crate) fn keep(&self, dir: &Path) -> std::io::Result<()> {
        let _ = std::fs::remove_dir_all(dir);
        for (i, c) in lock(&self.recorder).calls.iter().enumerate() {
            let d = dir.join(format!("{i:03}_{}", c.name()));
            std::fs::create_dir_all(&d)?;
            let (result, outputs) = match &c.outcome {
                Ok(r) => (r.result.clone(), r.outputs.as_slice()),
                Err(e) => (json!({"error": e}), [].as_slice()),
            };
            let call = json!({
                "method": c.method,
                "operation": c.operation,
                "params": c.params,
                "outputs": c.ports.iter().cloned().collect::<BTreeMap<_, _>>(),
                "result": result,
                "seconds": c.seconds,
            });
            std::fs::write(d.join("call.json"), format!("{call:#}\n"))?;
            for (sub, objects) in [("inputs", &c.inputs[..]), ("outputs", outputs)] {
                for (port, o) in objects {
                    std::fs::create_dir_all(d.join(sub))?;
                    let file = d
                        .join(sub)
                        .join(format!("{}.h5", port.replace(['[', ']'], "_")));
                    fem_pxf::hdf5::write(o, &file, &Default::default())
                        .map_err(|e| std::io::Error::other(e.to_string()))?;
                }
            }
        }
        Ok(())
    }
}

/// The error that ended a run.
fn of_outcome(o: &Outcome) -> Stop {
    let e = o.errors.first().cloned().unwrap_or_else(|| {
        let text = o.render();
        let first = o
            .diags
            .list
            .0
            .iter()
            .find(|d| d.severity == fem_schema::Severity::Error);
        let code = first.map_or(codes::PLAN_PROBLEM, |d| d.code);
        ErrorObject::new(code, format!("the test problem was refused:\n{text}"))
    });
    e.into()
}

/// The matrix of a dense one.
pub fn csr(a: &[Vec<f64>]) -> CsrMatrix {
    let (mut indptr, mut indices, mut data) = (vec![0i64], vec![], vec![]);
    for row in a {
        for (j, &v) in row.iter().enumerate().filter(|(_, v)| **v != 0.0) {
            indices.push(j as i32);
            data.push(v);
        }
        indptr.push(indices.len() as i64);
    }
    let pattern = fem_assembly::Pattern {
        rows: a.len(),
        cols: a.first().map_or(0, Vec::len),
        indptr,
        indices,
        key: Hash256([0; 32]),
    };
    CsrMatrix {
        pattern: Arc::new(pattern),
        data,
    }
}

/// A mesh object as the kernel sees it.
pub fn kernel_mesh(o: &PxfObject) -> R<Arc<Mesh>> {
    let o = PxfObject::assemble(o.header().clone(), o.arrays().clone())?;
    Ok(Arc::new(Mesh::from_pxf(o, &RefCellRegistry::builtin())?))
}

/// Largest absolute value.
pub fn largest(v: &[f64]) -> f64 {
    v.iter().fold(
        0.0,
        |m, x| if x.is_nan() { f64::NAN } else { m.max(x.abs()) },
    )
}

/// Largest difference of two lists relative to the largest entry of `b`.
pub fn difference(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    largest(&d) / largest(b).max(f64::MIN_POSITIVE)
}

/// Whether `w` is the lease warning (D-107).
pub fn is_leak(w: &ErrorObject) -> bool {
    w.code.as_str() == warnings::HOST_LEASE_LEAK.0
}
