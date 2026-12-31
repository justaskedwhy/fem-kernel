//! The host: module instances, the call sequence and the broker for a
//! module's requests (LLD 11, "One module call, step by step").

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

use fem_ids::{CallId, LeaseId, ModuleId, StageId, codes, warnings};
use fem_pxf::PxfObject;
use fem_runtime::Runtime;
use fem_schema::ErrorObject;
use fem_shm::{Allocator, Backing, LeaseArbiter, LeaseMode, Segment, SegmentSpec};
use fem_units::UnitTable;
use serde_json::{Map, Value, json};

use crate::abi::T2Handle;
use crate::activity::Activity;
use crate::arbiter::ModuleArbiter;
use crate::batch::{BatchExecutor, DEFAULT_MAX_ENTRIES};
use crate::calls::{CallBook, CallLog, ModuleTotal};
use crate::dev::{Stamp, Trace};
use crate::handle::{CallbackReply, Callbacks, ModuleHandle, Request, T0Handle, T1Handle, Tier};
use crate::known::KnownModules;
use crate::record::{Answers, Asked, Kept, Recorder};
use crate::registry::{
    GivenModule, LockState, ModuleRecord, ModulesLock, Origin, Registry, UpdatePolicy, check_lock,
};
use crate::services::{
    ALWAYS_ALLOWED, ObjTable, ServiceCtx, ServiceProvider, ServiceSet, ServiceTable, requires_of,
};

/// The `kernel_api` this kernel speaks.
pub const KERNEL_API: &str = "1.0";

/// Default nesting limit (D-098).
pub const DEFAULT_MAX_DEPTH: u32 = 8;

/// A service's reply and the objects it names, by `obj:<n>` id.
pub type ServiceAnswer = (Value, Vec<(String, Arc<PxfObject>)>);

/// One running module instance.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstanceId(pub u32);

/// What to do on a unit mismatch at a port (D-015 `units_check`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UnitsCheck {
    /// `host.port_units` error.
    Error,
    /// Warning only.
    Warn,
    /// No check.
    Off,
}

/// Settings of a host.
#[derive(Clone, Debug)]
pub struct HostConfig {
    /// The run folder; module call folders go under `<run_dir>/modules`.
    pub run_dir: PathBuf,
    /// Dev mode (D-023): unpinned or non-conformant modules run with a
    /// warning.
    pub dev: bool,
    /// The lock to admit modules against; `None` admits only built-ins
    /// (and anything in dev mode).
    pub lock: Option<ModulesLock>,
    /// What may run on this computer (D-169): the lock comes with the
    /// project, this list does not. The user's own at first.
    pub known: KnownModules,
    /// `[modules] update`.
    pub update: UpdatePolicy,
    /// Nesting limit (D-098).
    pub max_depth: u32,
    /// `[runtime] batch_max_entries` (D-100).
    pub batch_max_entries: usize,
    /// `$/cancel` grace (D-098); per module `[capabilities] cancel_grace_s`.
    pub cancel_grace: Duration,
    /// The user's Ctrl-C, as in fem-exec's options: from 2 on, running calls
    /// are stopped. T1 gets `$/cancel` and is killed after `cancel_grace`, T0
    /// is killed at once, T2 sees `is_cancelled`.
    pub cancel: Option<Arc<AtomicU8>>,
    /// Shutdown grace; per module `[capabilities] shutdown_grace_s`.
    pub shutdown_grace: Duration,
    /// Re-hash shared inputs that are not OS-sealed after every call
    /// (D-065). On by default; on Linux memfd seals make it a no-op.
    pub hash_check: bool,
    /// Hash what a module returned and compare at its next call: a process
    /// keeps write access to memory it made, and no seal takes that away.
    /// Set by --dev and --validate strict.
    pub hash_outputs: bool,
    /// D-015.
    pub units_check: UnitsCheck,
    /// The aliases messages about units use (D-067).
    pub units: fem_units::UnitTable,
    /// The unit of the times in calls. A module gets it as `time_unit`.
    pub time_unit: String,
    /// Threads offered to each module in `initialize`.
    pub threads: u32,
    /// Modules that are code of the calling program; their records are in
    /// the registry.
    pub given: Vec<GivenModule>,
    /// Sees every call to a module when it is over.
    pub observer: Option<Observer>,
    /// Codes of warnings that only the log gets (`[diagnostics] allow`).
    pub allow: Vec<String>,
    /// Keep every call in `objects/` of the run folder.
    pub keep: bool,
    /// How many calls the log keeps, the first and the last ones; `None` for
    /// all of them.
    pub calls_kept: Option<usize>,
    /// Answers for services instead of the kernel's own (`fem replay`).
    pub replay: Option<Arc<Answers>>,
}

/// One finished call, as an [`Observer`] sees it.
#[derive(Debug)]
pub struct Called<'a> {
    /// The call.
    pub call: CallId,
    /// The instance.
    pub instance: &'a Instance,
    /// What was asked.
    pub spec: &'a CallSpec,
    /// What came back.
    pub outcome: &'a Result<CallOutput, ErrorObject>,
    /// Seconds it took.
    pub seconds: f64,
    /// Services the module asked for without declaring them (D-029).
    pub undeclared: &'a [String],
}

/// Sees every call to a module: `fem conform` records them.
#[derive(Clone)]
pub struct Observer(pub Arc<dyn Fn(&Called<'_>) + Send + Sync>);

impl std::fmt::Debug for Observer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Observer")
    }
}

impl HostConfig {
    /// Defaults with the given run folder.
    pub fn new(run_dir: impl Into<PathBuf>) -> HostConfig {
        HostConfig {
            run_dir: run_dir.into(),
            dev: false,
            lock: None,
            known: KnownModules::user(),
            update: UpdatePolicy::Locked,
            max_depth: DEFAULT_MAX_DEPTH,
            batch_max_entries: DEFAULT_MAX_ENTRIES,
            cancel_grace: Duration::from_secs(2),
            cancel: None,
            shutdown_grace: Duration::from_secs(5),
            hash_check: true,
            hash_outputs: false,
            units_check: UnitsCheck::Error,
            units: fem_units::UnitTable::default(),
            time_unit: "1".into(),
            threads: 1,
            given: Vec::new(),
            observer: None,
            allow: Vec::new(),
            keep: false,
            calls_kept: None,
            replay: None,
        }
    }
}

/// One instance.
#[derive(Debug)]
pub struct Instance {
    /// Its id.
    pub id: InstanceId,
    /// The module.
    pub record: Arc<ModuleRecord>,
    /// The name it has in the problem (`[mesh]`, `[linalg.default]`, ...).
    pub name: String,
    handle: Box<dyn ModuleHandle>,
    busy: AtomicBool,
    /// Held by [`Host::call_in_turn`].
    turn: Mutex<()>,
    requires: ServiceSet,
    /// Longest time a call may take: of its slot, else of its manifest.
    timeout: Option<Duration>,
    /// The params of its slot.
    config: Map<String, Value>,
    /// The seeds among them.
    seeds: Map<String, Value>,
    /// The capabilities it took back in the handshake.
    narrowed: OnceLock<Map<String, Value>>,
    /// What it said it has functions for.
    operations: OnceLock<BTreeSet<String>>,
    /// Dev mode: every message, and what its files looked like.
    dev: Option<(Option<Trace>, Stamp)>,
    /// Dev mode: its last `init` call, for the process that takes over.
    begun: Mutex<Option<CallSpec>>,
    /// Being started in the place of another one.
    settling: AtomicBool,
    /// What its last calls returned ([`HostConfig::hash_outputs`]).
    returned: Mutex<VecDeque<Vec<Returned>>>,
}

/// An output as it was when the module handed it over.
#[derive(Debug)]
struct Returned {
    operation: String,
    port: String,
    object: Weak<PxfObject>,
    hash: blake3::Hash,
}

/// The outputs of how many calls are compared: a module may use two or three
/// arrays in turn.
const CALLS_COMPARED: usize = 4;

/// What [`Host::save_state`] found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Saved {
    /// There is something in the folder.
    pub kept: bool,
    /// What the module keeps between calls and does not save, by name.
    pub unsaved: Vec<String>,
}

impl Instance {
    /// Adds a message to the protocol trace, if there is one.
    fn trace(&self, from: &str, call: CallId, body: impl FnOnce() -> Value) {
        if let Some((Some(t), _)) = &self.dev {
            t.write(from, call.0, body());
        }
    }

    /// A capability: what the module said when it started, else what its
    /// manifest says.
    pub fn capability(&self, key: &str) -> Option<&Value> {
        let own = self.narrowed.get().and_then(|c| c.get(key));
        own.or_else(|| self.record.capability(key))
    }

    /// Whether a list capability has `item`. A list that is not there or
    /// empty says nothing, so it has everything.
    pub fn takes(&self, key: &str, item: &str) -> bool {
        let l = self.capability(key).and_then(Value::as_array);
        l.is_none_or(|l| l.is_empty() || l.iter().any(|x| x == item))
    }

    /// Its tier.
    pub fn tier(&self) -> Tier {
        self.handle.tier()
    }

    /// Whether it may keep something between calls: what the manifest says,
    /// else its interface.
    pub fn stateful(&self) -> bool {
        let own = self.capability("stateful").and_then(Value::as_bool);
        own.unwrap_or_else(|| {
            let iface = fem_schema::iface::descriptor(&self.record.module_type());
            iface.and_then(|i| i.stateful).unwrap_or(false)
        })
    }

    /// The T2 library, for the compiled-kernel plug.
    pub fn t2(&self) -> Option<&T2Handle> {
        let h: &dyn std::any::Any = self.handle.as_any();
        h.downcast_ref::<T2Handle>()
    }
}

/// One call to a module.
#[derive(Debug, Default)]
pub struct CallSpec {
    /// `run` (default), or a lifecycle method.
    pub method: String,
    /// The operation of the module type (`solve`, `mesh`, ...), sent as
    /// `params.operation`.
    pub operation: Option<String>,
    /// Other params.
    pub params: Map<String, Value>,
    /// Input ports.
    pub inputs: Vec<(String, Arc<PxfObject>)>,
    /// Output ports and their types.
    pub outputs: Vec<(String, String)>,
    /// The stage, for diagnostics and the run record.
    pub stage: Option<StageId>,
    /// Optional deadline (D-081).
    pub deadline: Option<Duration>,
    /// Cores the plan granted; `None` = [`HostConfig::threads`].
    pub cores: Option<u32>,
}

impl CallSpec {
    /// A `run` call of `operation`.
    pub fn run(operation: &str) -> CallSpec {
        CallSpec {
            method: "run".into(),
            operation: Some(operation.into()),
            ..CallSpec::default()
        }
    }

    /// Adds an input.
    pub fn input(mut self, port: &str, obj: Arc<PxfObject>) -> CallSpec {
        self.inputs.push((port.into(), obj));
        self
    }

    /// Adds an output.
    pub fn output(mut self, port: &str, ty: &str) -> CallSpec {
        self.outputs.push((port.into(), ty.into()));
        self
    }

    /// The same call once more.
    fn again(&self) -> CallSpec {
        CallSpec {
            method: self.method.clone(),
            operation: self.operation.clone(),
            params: self.params.clone(),
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
            stage: self.stage.clone(),
            deadline: self.deadline,
            cores: self.cores,
        }
    }

    /// Adds a param.
    pub fn param(mut self, key: &str, v: Value) -> CallSpec {
        self.params.insert(key.into(), v);
        self
    }
}

/// What a call gave back.
#[derive(Debug)]
pub struct CallOutput {
    /// The call's id.
    pub call: CallId,
    /// The JSON result without `outputs`.
    pub result: Value,
    /// Output objects, checked against the ports and sealed.
    pub outputs: Vec<(String, Arc<PxfObject>)>,
}

impl CallOutput {
    /// One output by port.
    pub fn output(&self, port: &str) -> Option<&Arc<PxfObject>> {
        self.outputs.iter().find(|(p, _)| p == port).map(|(_, o)| o)
    }
}

/// The host (LLD 11).
pub struct Host {
    cfg: HostConfig,
    registry: Registry,
    rt: Arc<Runtime>,
    alloc: Arc<Allocator>,
    services: RwLock<ServiceTable>,
    /// Modules that provide services, by slot.
    providers: Mutex<BTreeMap<String, Arc<Later>>>,
    instances: RwLock<Vec<Arc<Instance>>>,
    arbiter: ModuleArbiter,
    batch: BatchExecutor,
    next_call: AtomicU64,
    log: Mutex<CallBook>,
    /// Bytes in the inputs and the outputs of all calls so far.
    moved: (AtomicU64, AtomicU64),
    warnings: Mutex<Vec<ErrorObject>>,
    unverified: Mutex<BTreeSet<String>>,
    /// Modules started again in dev mode: slot and what runs now.
    reloaded: Mutex<Vec<(String, String)>>,
    /// Warnings of [`crate::usage`] that were given.
    said: Mutex<BTreeSet<String>>,
    /// Timeouts of the problem file, by slot.
    timeouts: Mutex<BTreeMap<String, Duration>>,
    /// Where all calls go, if they are kept.
    kept: Option<Recorder>,
    /// While a failed step is made again: the first thing that was not
    /// finite.
    watch: Mutex<Option<Option<String>>>,
    activity: Activity,
    /// The time step that is being computed.
    step: Mutex<Option<TimeStep>>,
}

/// The time step that is being computed, for formulation modules (D-157).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TimeStep {
    /// The time of the last accepted solution.
    pub t: f64,
    /// The size the integrator was given.
    pub dt: f64,
    /// Its number, from 0.
    pub step: u64,
}

impl TimeStep {
    /// The time since the last accepted solution: `dt` itself when `time` is
    /// that solution's own, or the end of the whole step but for round-off.
    pub fn since(&self, time: f64) -> f64 {
        let d = time - self.t;
        let round_off = 8.0 * f64::EPSILON * (time.abs() + self.t.abs());
        match d <= round_off || (d - self.dt).abs() <= round_off {
            true => self.dt,
            false => d,
        }
    }
}

impl std::fmt::Debug for Host {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Host")
            .field("run_dir", &self.cfg.run_dir)
            .field("dev", &self.cfg.dev)
            .field("instances", &self.read_instances().len())
            .finish()
    }
}

/// The answer of a T1 or T2 module to `checkpoint`.
const STATE_FILE: &str = "state.json";

/// What the old process of a module left for the new one.
enum LeftState {
    /// T0: a folder, if it keeps anything.
    Files(Option<PathBuf>),
    /// The params of `restore`; empty when it keeps nothing.
    Answer(Map<String, Value>),
}

/// The strings of a list.
fn texts(v: &Value) -> Vec<String> {
    let l = v.as_array().into_iter().flatten();
    l.filter_map(Value::as_str).map(str::to_string).collect()
}

/// The module has no function for what it was asked.
fn not_implemented(e: &ErrorObject) -> bool {
    let none = codes::MODULE_NOT_IMPLEMENTED.as_str();
    e.code.as_str() == none || e.cause.as_ref().is_some_and(|c| c.code.as_str() == none)
}

/// The params that the manifest of `rec` still knows, and what to call the
/// others.
fn known_params(rec: &ModuleRecord, config: &Map<String, Value>) -> (Value, Vec<String>) {
    let schema = &rec.manifest.parameters;
    let closed = schema.get("additionalProperties") == Some(&json!(false));
    let names = schema.get("properties");
    let known = |k: &String| !closed || names.is_some_and(|n| n.get(k).is_some());
    let mut keep = config.clone();
    keep.retain(|k, _| known(k));
    let gone = config.keys().filter(|k| !known(k));
    (
        Value::Object(keep),
        gone.map(|k| format!("the param {k}")).collect(),
    )
}

/// How to get a module admitted: `fem modules add` tests, pins and records
/// it in one step, wherever its folder is, while `fem conform <folder>` only
/// tests it.
fn admit_hint(rec: &ModuleRecord, when: &str) -> String {
    let dir = rec.root.display();
    format!("run `fem modules add {dir}`, which tests it and pins it in modules.lock{when}")
}

fn cap_secs(rec: &ModuleRecord, key: &str) -> Option<Duration> {
    rec.capability(key)
        .and_then(Value::as_f64)
        .filter(|s| *s >= 0.0)
        .map(Duration::from_secs_f64)
}

/// Params for the run record: a long value, such as a list of numbers, is its
/// hash and its size.
fn brief(params: &Map<String, Value>) -> Map<String, Value> {
    const LONG: usize = 1024;
    let one = |v: &Value| {
        let text = match v {
            Value::Array(_) | Value::Object(_) | Value::String(_) => v.to_string(),
            _ => return v.clone(),
        };
        match text.len() > LONG {
            true => {
                json!({"blake3": blake3::hash(text.as_bytes()).to_hex().as_str(), "bytes": text.len()})
            }
            false => v.clone(),
        }
    };
    params.iter().map(|(k, v)| (k.clone(), one(v))).collect()
}

/// The params that seed random numbers, by their names.
fn seeds(params: &Map<String, Value>) -> Map<String, Value> {
    let seed = |k: &str| k == "seed" || k.ends_with("_seed");
    let all = params.iter().filter(|(k, _)| seed(k));
    all.map(|(k, v)| (k.clone(), v.clone())).collect()
}

/// A program that would not start: says which line of the manifest names it.
fn with_line(rec: &ModuleRecord, mut e: ErrorObject) -> ErrorObject {
    if e.code.as_str() != codes::TRANSPORT_SPAWN.as_str() || e.details.contains_key("manifest") {
        return e;
    }
    let path = rec.root.join(crate::registry::MANIFEST_FILE);
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let file = path.display().to_string();
    // The first command of its tier is the one that was tried.
    let started = |t: &fem_schema::generated::manifest::DriverTier| t.to_string() != "T2";
    let k = rec
        .drivers()
        .iter()
        .position(|d| started(&d.tier) && !d.command.is_empty());
    let at = k.and_then(|k| {
        fem_schema::diag::locate(&file, &text, &format!("entry.driver[{k}].command"), true)
    });
    let at = at.map_or(file.clone(), |s| format!("{file}:{}", s.line));
    e.message = format!("{} (command at {at})", e.message);
    if e.hint.is_none() {
        e.hint = Some("check that the program is installed and that the command in the manifest finds it; a path starts at the module's folder".into());
    }
    e.with_detail("manifest", at)
}

/// Adds what the module's manifest says about its own error code (D-107).
fn own_words(rec: &ModuleRecord, mut e: ErrorObject) -> ErrorObject {
    let mut inner = &e;
    let own = loop {
        let hit = rec
            .manifest
            .error
            .iter()
            .find(|x| x.code == inner.code.as_str());
        match (&hit, &inner.cause) {
            (None, Some(c)) => inner = c,
            _ => break hit,
        }
    };
    if let (Some(own), None) = (own, &e.hint) {
        let words = own.fix.clone().or_else(|| own.meaning.clone());
        e.hint = words.map(|w| format!("{w} ({})", own.code.as_str()));
    }
    e
}

/// The nested-call context passed down a call tree.
#[derive(Clone)]
struct Tree {
    depth: u32,
    chain: Vec<String>,
    parent: Option<CallId>,
    objects: Arc<Mutex<ObjTable>>,
}

impl Host {
    /// A host over a scanned registry.
    pub fn new(
        cfg: HostConfig,
        mut registry: Registry,
        rt: Arc<Runtime>,
        alloc: Arc<Allocator>,
    ) -> Host {
        for g in &cfg.given {
            registry.insert(g.record.clone());
        }
        let batch = BatchExecutor {
            max_entries: cfg.batch_max_entries,
        };
        let kept = cfg.keep.then(|| Recorder::new(cfg.run_dir.join("objects")));
        let log = Mutex::new(CallBook::new(cfg.calls_kept));
        Host {
            cfg,
            registry,
            rt,
            alloc,
            services: RwLock::new(ServiceTable::default()),
            providers: Mutex::default(),
            instances: RwLock::new(Vec::new()),
            arbiter: ModuleArbiter::default(),
            batch,
            next_call: AtomicU64::new(1),
            log,
            moved: Default::default(),
            warnings: Mutex::new(Vec::new()),
            unverified: Mutex::new(BTreeSet::new()),
            reloaded: Mutex::default(),
            said: Mutex::default(),
            timeouts: Mutex::default(),
            kept,
            watch: Mutex::default(),
            activity: Activity::default(),
            step: Mutex::new(None),
        }
    }

    /// The longest time a call of the module in `slot` may take, from the
    /// problem file (D-081). For instances started later.
    pub fn set_timeout(&self, slot: &str, t: Duration) {
        let mut all = self.timeouts.lock().unwrap_or_else(|e| e.into_inner());
        all.insert(slot.to_string(), t);
    }

    fn timeout_of(&self, rec: &ModuleRecord, slot: &str) -> Option<Duration> {
        let all = self.timeouts.lock().unwrap_or_else(|e| e.into_inner());
        let own = || {
            let t = rec.manifest.module.timeout.as_ref()?;
            crate::negotiate::seconds(t, UnitTable::builtin()).ok()
        };
        all.get(slot).copied().or_else(own)
    }

    /// Settings.
    pub fn config(&self) -> &HostConfig {
        &self.cfg
    }

    /// The registry.
    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    /// The allocator modules' segments come from.
    pub fn allocator(&self) -> &Arc<Allocator> {
        &self.alloc
    }

    /// The allocator for what the kernel makes to hand to this module: a
    /// process gets shared memory at once, so that nothing is copied for it.
    pub fn allocator_for(&self, id: InstanceId) -> Allocator {
        let tier = self.instance(id).map(|i| i.tier());
        self.alloc.placed(tier == Some(Tier::T1))
    }

    /// How a module will be called, before it is started.
    pub fn planned_tier(&self, rec: &ModuleRecord) -> Option<Tier> {
        use fem_schema::generated::manifest::DriverTier;
        rec.drivers().iter().find_map(|d| match d.tier {
            DriverTier::T2 => {
                let lib = rec.root.join(d.library.as_deref()?);
                lib.exists().then_some(Tier::T2)
            }
            DriverTier::T1 => (!d.command.is_empty()).then_some(Tier::T1),
            DriverTier::T0 => (!d.command.is_empty()).then_some(Tier::T0),
        })
    }

    /// The runtime.
    pub fn runtime(&self) -> &Arc<Runtime> {
        &self.rt
    }

    /// The lease arbiter.
    pub fn arbiter(&self) -> &ModuleArbiter {
        &self.arbiter
    }

    /// Modules admitted without a passing conformance record, which only dev
    /// mode does (D-023): what they made is unverified.
    pub fn unverified(&self) -> Vec<String> {
        let g = self.unverified.lock().unwrap_or_else(|e| e.into_inner());
        g.iter().cloned().collect()
    }

    /// Modules whose files changed during a run in dev mode and that were
    /// started again: the slot, and `id@version` with the new hash.
    pub fn reloaded(&self) -> Vec<(String, String)> {
        let g = self.reloaded.lock().unwrap_or_else(|e| e.into_inner());
        g.clone()
    }

    /// A list capability of a started module: the names in it.
    pub fn capability_list(&self, id: InstanceId, key: &str) -> Vec<String> {
        let inst = self.instance(id);
        let list = inst.as_ref().and_then(|i| i.record.capability(key));
        let names = list.and_then(Value::as_array).into_iter().flatten();
        names.filter_map(Value::as_str).map(String::from).collect()
    }

    fn read_instances(&self) -> std::sync::RwLockReadGuard<'_, Vec<Arc<Instance>>> {
        self.instances.read().unwrap_or_else(|e| e.into_inner())
    }

    /// Adds a service provider (core.* from fem-exec, ext.* from modules).
    pub fn register_service(&self, p: Arc<dyn ServiceProvider>) -> Result<(), ErrorObject> {
        self.services
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .register(p)
    }

    /// Puts another provider in the place of one, such as one that keeps
    /// the results (D-137).
    pub fn wrap_service(
        &self,
        name: &str,
        f: impl FnOnce(Arc<dyn ServiceProvider>) -> Arc<dyn ServiceProvider>,
    ) -> Result<(), ErrorObject> {
        let old = self.provider(name)?;
        let mut all = self.services.write().unwrap_or_else(|e| e.into_inner());
        all.replace(f(old));
        Ok(())
    }

    /// A copy of the service table.
    pub fn services(&self) -> ServiceTable {
        self.services
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Says which time step is being computed from now on.
    pub fn set_step(&self, step: Option<TimeStep>) {
        *self.step.lock().unwrap_or_else(|e| e.into_inner()) = step;
    }

    /// The time step that is being computed, if the problem has any.
    pub fn step(&self) -> Option<TimeStep> {
        *self.step.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The processes and libraries of the modules at work.
    pub fn activity(&self) -> &Activity {
        &self.activity
    }

    /// Records a warning (it also goes to the log).
    pub fn warn(&self, w: ErrorObject) {
        if self.cfg.allow.iter().any(|c| c == w.code.as_str()) {
            tracing::info!(target: "host", code = %w.code.as_str(), "allowed: {}", w.message);
            return;
        }
        tracing::warn!(target: "host", code = %w.code.as_str(), "{}", w.message);
        self.warnings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(w);
    }

    /// The same for things that would be said again at every call.
    fn warn_once(&self, w: ErrorObject) {
        let mut said = self.said.lock().unwrap_or_else(|e| e.into_inner());
        if said.insert(w.message.clone()) {
            drop(said);
            self.warn(w);
        }
    }

    /// What `units_check` makes of a wrong unit: nothing, a warning, or
    /// the error (D-015).
    pub fn unit_mismatch(&self, mut e: ErrorObject) -> Result<(), ErrorObject> {
        e.message = self.cfg.units.name_in(&e.message);
        match self.cfg.units_check {
            UnitsCheck::Off => {}
            UnitsCheck::Error => return Err(e),
            _ => self.warn(e),
        }
        Ok(())
    }

    /// Modules are being developed (`--dev`).
    pub fn dev(&self) -> bool {
        self.cfg.dev
    }

    /// Warnings so far.
    pub fn warnings(&self) -> Vec<ErrorObject> {
        self.warnings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// From here on every result of a module or a service is looked at.
    pub fn watch(&self) {
        *self.watch.lock().unwrap_or_else(|e| e.into_inner()) = Some(None);
    }

    /// Ends [`Host::watch`]: who first gave something that is not finite.
    pub fn watched(&self) -> Option<String> {
        let mut w = self.watch.lock().unwrap_or_else(|e| e.into_inner());
        w.take().flatten()
    }

    fn look_at(&self, who: &str, objects: &[(String, Arc<PxfObject>)]) {
        let mut w = self.watch.lock().unwrap_or_else(|e| e.into_inner());
        if !matches!(*w, Some(None)) {
            return;
        }
        for (port, o) in objects {
            if let Some((array, k, v)) = first_nonfinite(o) {
                *w = Some(Some(format!("{who} gave {v} in {port} ({array}[{k}])")));
                return;
            }
        }
    }

    /// The calls so far: all of them, or the first and the last ones
    /// ([`HostConfig::calls_kept`]).
    pub fn call_log(&self) -> Vec<CallLog> {
        self.call_book().list()
    }

    /// What each module cost so far, every call counted; and how many calls
    /// [`Host::call_log`] leaves out.
    pub fn call_totals(&self) -> (std::collections::BTreeMap<String, ModuleTotal>, u64) {
        let b = self.call_book();
        (b.totals.clone(), b.left_out)
    }

    fn call_book(&self) -> std::sync::MutexGuard<'_, CallBook> {
        self.log.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Bytes that went to modules and came back, all calls so far.
    pub fn bytes_moved(&self) -> (u64, u64) {
        let (a, b) = (&self.moved.0, &self.moved.1);
        (a.load(Ordering::Relaxed), b.load(Ordering::Relaxed))
    }

    /// The instance behind an id.
    pub fn instance(&self, id: InstanceId) -> Option<Arc<Instance>> {
        self.read_instances().get(id.0 as usize).cloned()
    }

    /// Every instance.
    pub fn instances(&self) -> Vec<Arc<Instance>> {
        self.read_instances().clone()
    }

    // ------------------------------------------------------ admission

    /// Admits a module: lock, hash and conformance (D-016, D-105, D-116).
    /// Built-in modules (`fem.*`) are part of the kernel and always admitted.
    pub fn admit(&self, rec: &ModuleRecord) -> Result<(), ErrorObject> {
        crate::negotiate::check_versions(rec)?;
        for w in crate::usage::manifest(rec) {
            self.warn_once(w);
        }
        if rec.origin == Origin::Builtin {
            return Ok(());
        }
        rec.check_build()?;
        let lock = self.cfg.lock.clone().unwrap_or_else(ModulesLock::empty);
        let state = check_lock(&lock, rec, self.cfg.update);
        let problem = match state {
            Ok(LockState::Ok) if !self.cfg.known.trusts(rec) => self.not_known(&lock),
            Ok(LockState::Ok) => {
                if let Some(old) = lock.outdated_suite(&rec.id) {
                    let m = format!(
                        "{} passed version {old} of the conformance suites; the current one is {}",
                        rec.label(),
                        crate::registry::CONFORMANCE_SUITE
                    );
                    let w = ErrorObject::new(warnings::REGISTRY_SUITE_OUTDATED, m);
                    self.warn(w.with_module(rec.id.as_str()));
                }
                return Ok(());
            }
            Ok(LockState::Unpinned) => ErrorObject::new(
                codes::HOST_NOT_CONFORMANT,
                format!("{} is not in modules.lock", rec.label()),
            )
            .with_hint(admit_hint(rec, ", or use --dev while developing it")),
            Ok(LockState::NotConformant) => ErrorObject::new(
                codes::HOST_NOT_CONFORMANT,
                format!(
                    "{} has no passing conformance record in modules.lock",
                    rec.label()
                ),
            )
            .with_hint(admit_hint(rec, ", or use --dev while developing it")),
            Err(e) => e,
        };
        let problem = problem.with_module(rec.id.as_str());
        if self.cfg.dev {
            let mut w = ErrorObject::new(
                warnings::REGISTRY_UNPINNED,
                format!(
                    "dev mode: running {} anyway; {}",
                    rec.label(),
                    problem.message
                ),
            )
            .with_module(rec.id.as_str())
            .with_hint(admit_hint(rec, ", before you rely on the results"));
            w.cause = Some(Box::new(problem));
            self.warn(w);
            let mut g = self.unverified.lock().unwrap_or_else(|e| e.into_inner());
            g.insert(rec.label());
            Ok(())
        } else {
            Err(problem)
        }
    }

    /// What the project brings along that this computer has not seen: all of
    /// it at once, since it is accepted at once.
    fn not_known(&self, lock: &ModulesLock) -> ErrorObject {
        let new = self.registry.modules().filter(|m| {
            m.origin != Origin::Builtin
                && !self.cfg.known.trusts(m)
                && check_lock(lock, m, self.cfg.update) == Ok(LockState::Ok)
        });
        let ids: Vec<String> = new.map(|m| m.id.to_string()).collect();
        let what = match ids.len() {
            1 => "1 module that has".to_string(),
            n => format!("{n} modules that have"),
        };
        let m = format!(
            "this project brings {what} not run here: {}",
            ids.join(", ")
        );
        ErrorObject::new(codes::HOST_NOT_TRUSTED, m).with_hint(format!(
            "a module is a program that runs with your rights; if you trust where it is from, accept with `fem modules trust {}`",
            ids.join(" ")
        ))
    }

    // ------------------------------------------------------ lifecycle

    /// Starts an instance of `module_ref` (`id` or `id@req`) under `name`,
    /// on the first driver of its manifest this machine can run, then
    /// sends `initialize` and `configure` with `config`.
    pub fn start(
        &self,
        module_ref: &str,
        name: &str,
        config: Value,
    ) -> Result<InstanceId, ErrorObject> {
        self.start_on(module_ref, name, config, None)
    }

    /// As [`Host::start`], forcing a tier (tests, `fem conform`).
    pub fn start_on(
        &self,
        module_ref: &str,
        name: &str,
        config: Value,
        tier: Option<Tier>,
    ) -> Result<InstanceId, ErrorObject> {
        let rec = Arc::new(self.registry.resolve(module_ref)?.clone());
        self.admit(&rec)?;
        self.open(rec, name, config, tier)
    }

    /// Another instance of the module of `id`, configured the same way, so
    /// that two threads can call it at once (D-087, D-111).
    pub fn copy_of(&self, id: InstanceId) -> Result<InstanceId, ErrorObject> {
        let of = self.known(id)?;
        let config = Value::Object(of.config.clone());
        self.open(of.record.clone(), &of.name, config, Some(of.tier()))
    }

    /// Calls of this module may run side by side, each on a copy of its
    /// own: it is a library, and it asks nothing of the kernel or other
    /// modules that would have to wait its turn.
    pub fn takes_copies(&self, id: InstanceId) -> bool {
        const FREE: [&str; 3] = ["core.memory.", "core.log.", "core.units."];
        let free = |s: &String| FREE.iter().any(|f| s.starts_with(f));
        self.instance(id)
            .is_some_and(|i| i.tier() == Tier::T2 && i.requires.iter().all(free))
    }

    fn open(
        &self,
        rec: Arc<ModuleRecord>,
        name: &str,
        config: Value,
        tier: Option<Tier>,
    ) -> Result<InstanceId, ErrorObject> {
        let handle = self
            .open_handle(&rec, name, tier)
            .map_err(|e| with_line(&rec, e))?;
        // Copies are opened by several threads: one number for each.
        let mut all = self.instances.write().unwrap_or_else(|e| e.into_inner());
        let id = InstanceId(all.len() as u32);
        let inst = Arc::new(self.instance_of(id, rec, name, config, handle));
        all.push(inst.clone());
        drop(all);
        self.greet(&inst)?;
        Ok(id)
    }

    fn instance_of(
        &self,
        id: InstanceId,
        rec: Arc<ModuleRecord>,
        name: &str,
        config: Value,
        handle: Box<dyn ModuleHandle>,
    ) -> Instance {
        let dir = self.cfg.run_dir.join("modules").join(sanitize(name));
        let dev = self.cfg.dev.then(|| {
            let trace = Trace::open(&dir).map_err(|e| {
                tracing::warn!(target: "host", "no protocol trace of {name}: {e}");
            });
            (trace.ok(), Stamp::of(&rec))
        });
        Instance {
            id,
            requires: requires_of(&rec),
            timeout: self.timeout_of(&rec, name),
            record: rec,
            name: name.to_string(),
            handle,
            busy: AtomicBool::new(false),
            turn: Mutex::default(),
            config: config.as_object().cloned().unwrap_or_default(),
            seeds: config.as_object().map(seeds).unwrap_or_default(),
            narrowed: OnceLock::new(),
            operations: OnceLock::new(),
            dev,
            begun: Mutex::default(),
            returned: Mutex::default(),
            settling: AtomicBool::new(false),
        }
    }

    /// The first two calls of an instance: `initialize` and `configure`.
    fn greet(&self, inst: &Instance) -> Result<(), ErrorObject> {
        let run = self.cfg.run_dir.file_name().unwrap_or_default();
        let run = run.to_string_lossy();
        let rec = &inst.record;
        let mut offer = crate::negotiate::offer(rec, &run, self.cfg.threads);
        offer["module"] = json!(rec.id.as_str());
        offer["instance"] = json!(inst.name);
        offer["threads"] = json!(self.cfg.threads);
        offer["dev"] = json!(self.cfg.dev);
        let init = CallSpec {
            method: "initialize".into(),
            params: offer.as_object().cloned().unwrap_or_default(),
            ..CallSpec::default()
        };
        let answer = self.call(inst.id, init)?;
        let _ = inst
            .narrowed
            .set(crate::negotiate::accept(rec, &answer.result)?);
        let ops = answer.result["operations"].as_array().into_iter().flatten();
        let ops = ops.filter_map(Value::as_str).map(str::to_string);
        let _ = inst.operations.set(ops.collect());
        let root = <fem_schema::Message as fem_schema::Schema>::schema_value();
        let part = (root, "InitializeResult");
        let what = "the answer to initialize";
        for w in crate::usage::message(rec, part, what, &answer.result) {
            self.warn_once(w);
        }
        let conf = CallSpec {
            method: "configure".into(),
            params: inst.config.clone(),
            ..CallSpec::default()
        };
        self.call(inst.id, conf).map(|_| ())
    }

    /// Dev mode: a module whose files changed is started again before its
    /// next call and gets back what it kept (D-023): the new process is
    /// configured, has `init` again if the old one had it, and then takes
    /// over the state. What could not be brought over is a warning. One
    /// that does not start leaves the old one at work, with a warning.
    fn reload(&self, inst: &Arc<Instance>) -> Result<(), ErrorObject> {
        let rec = &inst.record;
        let stamp = inst.dev.as_ref().map(|(_, s)| s);
        if rec.origin == Origin::Builtin || !stamp.is_some_and(|s| s.changed()) {
            return Ok(());
        }
        let put = |i: Arc<Instance>| {
            let mut all = self.instances.write().unwrap_or_else(|e| e.into_inner());
            all[inst.id.0 as usize] = i;
        };
        let renew = || -> Result<(Arc<Instance>, Vec<String>), ErrorObject> {
            let new = crate::registry::load_module(&rec.root, rec.origin)?;
            if new.id != rec.id {
                let m = format!("{} is now {}", rec.label(), new.label());
                return Err(ErrorObject::new(codes::HOST_MANIFEST, m));
            }
            let (config, mut lost) = known_params(&new, &inst.config);
            let handle = self.open_handle(&new, &inst.name, Some(inst.tier()))?;
            let new = self.instance_of(inst.id, Arc::new(new), &inst.name, config, handle);
            let new = Arc::new(new);
            new.settling.store(true, Ordering::Release);
            // Only once the new process is there: what the old one does with
            // the call does not matter if it goes on.
            let state = self.leave_state(inst)?;
            put(new.clone());
            self.greet(&new)?;
            let begun = inst.begun.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(init) = begun.as_ref() {
                self.call(new.id, init.again())?;
            }
            drop(begun);
            let keys = self.take_state(&new, state)?;
            lost.extend(keys.iter().map(|k| format!("ctx.state[\"{k}\"]")));
            let ops = |i: &Instance| i.operations.get().cloned().unwrap_or_default();
            let gone: Vec<_> = ops(inst).difference(&ops(&new)).cloned().collect();
            lost.extend(gone.iter().map(|o| format!("the operation {o}")));
            new.settling.store(false, Ordering::Release);
            Ok((new, lost))
        };
        match renew() {
            Ok((new, lost)) => {
                inst.handle.shutdown(self.shutdown_grace(rec));
                let now = format!("{} {}", new.record.label(), new.record.hash.to_hex());
                tracing::info!(target: "host", slot = %inst.name, "reloaded {now}");
                let mut all = self.reloaded.lock().unwrap_or_else(|e| e.into_inner());
                all.push((inst.name.clone(), now));
                drop(all);
                if !lost.is_empty() {
                    let m = format!(
                        "{}: {} was started again because its files changed, without {}",
                        inst.name,
                        rec.label(),
                        lost.join(", ")
                    );
                    let w = ErrorObject::new(warnings::HOST_RELOAD_LOST, m);
                    let w = w.with_module(rec.id.as_str()).with_detail("lost", lost);
                    self.warn(w.with_hint("the results may differ from here on: run it again"));
                }
            }
            Err(e) => {
                put(inst.clone());
                let m = format!(
                    "{}: its files changed, but it does not start: {}; the one that runs goes on",
                    inst.name, e.message
                );
                let w = ErrorObject::new(warnings::HOST_MODULE_WARNING, m);
                let w = w.with_module(rec.id.as_str());
                self.warn(w.with_hint("the next change of its files is tried again"));
            }
        }
        Ok(())
    }

    /// Asks a module for all it keeps, for the process that takes over.
    fn leave_state(&self, inst: &Instance) -> Result<LeftState, ErrorObject> {
        let dir = self.cfg.run_dir.join("modules").join(sanitize(&inst.name));
        let dir = std::path::absolute(dir.join("reload")).unwrap_or(dir);
        if inst.tier() == Tier::T0 {
            let kept = self.save_state(inst.id, &dir)?.kept;
            return Ok(LeftState::Files(kept.then_some(dir)));
        }
        let mut ask = CallSpec {
            method: "checkpoint".into(),
            ..CallSpec::default()
        };
        // A solver has its setup again after this, which makes the factors.
        if inst.record.module_type() != "linalg" {
            ask = ask.param("reload", json!(dir));
        }
        match self.call(inst.id, ask) {
            Ok(out) => {
                let mut state = out.result.as_object().cloned().unwrap_or_default();
                state.retain(|_, v| !v.is_null());
                if state.remove("state").is_some() {
                    state.insert("reload".into(), json!(dir));
                }
                Ok(LeftState::Answer(state))
            }
            Err(e) if not_implemented(&e) => Ok(LeftState::Answer(Map::new())),
            Err(e) => Err(e),
        }
    }

    /// Gives it to the new process; returns the names of what is lost.
    fn take_state(&self, new: &Instance, state: LeftState) -> Result<Vec<String>, ErrorObject> {
        let params = match state {
            LeftState::Files(None) => return Ok(Vec::new()),
            LeftState::Files(Some(dir)) => {
                return self.load_state(new.id, &dir).map(|()| Vec::new());
            }
            LeftState::Answer(p) if p.is_empty() => return Ok(Vec::new()),
            LeftState::Answer(p) => p,
        };
        let give = CallSpec {
            method: "restore".into(),
            params,
            ..CallSpec::default()
        };
        let out = self.call(new.id, give)?;
        Ok(texts(&out.result["lost"]))
    }

    fn open_handle(
        &self,
        rec: &ModuleRecord,
        name: &str,
        want: Option<Tier>,
    ) -> Result<Box<dyn ModuleHandle>, ErrorObject> {
        rec.check_build()?;
        let given = self.cfg.given.iter().find(|g| g.record.id == rec.id);
        if let Some(open) = given.and_then(|g| g.open.as_ref()) {
            return Ok(open());
        }
        let calls_dir = self.cfg.run_dir.join("modules").join(sanitize(name));
        // Absolute: a module process has another working folder.
        let root = std::path::absolute(&rec.root).unwrap_or_else(|_| rec.root.clone());
        let mut tried = Vec::new();
        for d in rec.drivers() {
            let tier = match d.tier {
                fem_schema::generated::manifest::DriverTier::T0 => Tier::T0,
                fem_schema::generated::manifest::DriverTier::T1 => Tier::T1,
                fem_schema::generated::manifest::DriverTier::T2 => Tier::T2,
            };
            if want.is_some_and(|w| w != tier) {
                continue;
            }
            tried.push(tier.as_str());
            match tier {
                Tier::T2 => {
                    let Some(lib) = d.library.as_deref() else {
                        continue;
                    };
                    let path = rec.root.join(lib);
                    if !path.exists() {
                        continue;
                    }
                    // A link may lead out of the folder too.
                    let real = |p: &Path| p.canonicalize().ok();
                    let inside = match (real(&path), real(&rec.root)) {
                        (Some(p), Some(r)) => p.starts_with(r),
                        _ => true,
                    };
                    if !inside && rec.origin != Origin::Builtin {
                        let m = format!(
                            "{}: {lib} is a link to a file outside of the module's folder; the hash in modules.lock does not cover it",
                            rec.label()
                        );
                        return Err(ErrorObject::new(codes::HOST_MANIFEST, m)
                            .with_module(rec.id.as_str())
                            .with_hint("copy the library into the folder"));
                    }
                    let sym = d.symbol.as_deref().unwrap_or("fem_module_open_v1");
                    let t2 = T2Handle::load(rec.id.clone(), &path, sym)?;
                    return Ok(Box::new(t2.with_cancel(self.cfg.cancel.clone())));
                }
                Tier::T1 | Tier::T0 => {
                    if d.command.is_empty() {
                        continue;
                    }
                    let command = resolve_command(&rec.root, &d.command);
                    let mut env = vec![("FEM_MODULE_ROOT".into(), root.display().to_string())];
                    env.extend(python_path(&rec.root, &d.command));
                    env.extend(python_cache());
                    if tier == Tier::T1 {
                        let grace =
                            cap_secs(rec, "cancel_grace_s").unwrap_or(self.cfg.cancel_grace);
                        let t1 = T1Handle::spawn(
                            self.rt.clone(),
                            rec.id.clone(),
                            command,
                            calls_dir,
                            self.cfg.threads,
                            env,
                            grace,
                        )?;
                        if let Some(pid) = t1.pid() {
                            self.activity.started(pid, rec.id.as_str());
                        }
                        return Ok(Box::new(t1.with_cancel(self.cfg.cancel.clone())));
                    }
                    let t0 = T0Handle::new(
                        self.rt.clone(),
                        rec.id.clone(),
                        command,
                        calls_dir,
                        env,
                        self.alloc.clone(),
                    );
                    return Ok(Box::new(t0.with_cancel(self.cfg.cancel.clone())));
                }
            }
        }
        Err(ErrorObject::new(
            codes::HOST_NO_TIER,
            format!(
                "{}: no driver this machine can run (tried {})",
                rec.label(),
                if tried.is_empty() {
                    "none".to_string()
                } else {
                    tried.join(", ")
                }
            ),
        )
        .with_module(rec.id.as_str()))
    }

    /// Registers the `[[provides.service]]` entries of an instance (D-029).
    /// Each request becomes a `run` call with `operation` = service name.
    pub fn register_module_services(&self, id: InstanceId) -> Result<Vec<String>, ErrorObject> {
        let inst = self.instance(id).expect("instance id from start");
        self.provide(&inst.record, &Provider::Running(id))
    }

    /// The same for a module of a slot, which starts when it is first
    /// asked for something.
    pub fn register_provider(
        &self,
        rec: &ModuleRecord,
        module_ref: &str,
        slot: &str,
        params: Value,
    ) -> Result<Vec<String>, ErrorObject> {
        let later = Arc::new(Later {
            module_ref: module_ref.into(),
            slot: slot.into(),
            params,
            started: Mutex::new(None),
        });
        let mut list = self.providers.lock().unwrap_or_else(|e| e.into_inner());
        list.insert(slot.into(), later.clone());
        drop(list);
        self.provide(rec, &Provider::Slot(later))
    }

    /// The running module of a slot given to
    /// [`register_provider`](Host::register_provider).
    pub fn providing(&self, slot: &str) -> Option<Result<InstanceId, ErrorObject>> {
        let list = self.providers.lock().unwrap_or_else(|e| e.into_inner());
        let p = list.get(slot).cloned();
        drop(list);
        p.map(|p| p.instance(self))
    }

    fn provide(&self, rec: &ModuleRecord, by: &Provider) -> Result<Vec<String>, ErrorObject> {
        let own = format!("ext.{}.", rec.id.as_str());
        let mut names = Vec::new();
        for s in rec.manifest.provides.iter().flat_map(|p| &p.service) {
            let name = s.name.to_string();
            if !name.starts_with(&own) {
                let m = format!(
                    "{} provides {name}; the names of its services start with {own}",
                    rec.label()
                );
                return Err(ErrorObject::new(codes::HOST_MANIFEST, m).with_module(rec.id.as_str()));
            }
            let outputs: BTreeMap<_, _> = s.outputs.clone().into_iter().collect();
            self.register_service(Arc::new(ModuleService {
                name: fem_ids::ServiceName::new(name.clone()),
                version: s.version.clone(),
                by: by.clone(),
                inputs: s.inputs.keys().cloned().collect(),
                outputs: outputs.into_iter().collect(),
                module: rec.label(),
            }))?;
            names.push(name);
        }
        Ok(names)
    }

    /// Puts what an instance keeps between calls into `dir` (D-035, D-102).
    pub fn save_state(&self, id: InstanceId, dir: &Path) -> Result<Saved, ErrorObject> {
        let io = |e: std::io::Error| {
            let m = format!("{}: {e}", dir.display());
            ErrorObject::new(codes::STORE_CHECKPOINT, m)
        };
        let all = |kept| Saved {
            kept,
            ..Saved::default()
        };
        let inst = self.known(id)?;
        if let Some(t0) = inst.handle.as_any().downcast_ref::<T0Handle>() {
            return t0.copy_state(dir, false).map(all).map_err(io);
        }
        let ask = CallSpec {
            method: "checkpoint".into(),
            ..CallSpec::default()
        };
        let mut state = match self.call(id, ask) {
            Ok(out) => out.result,
            Err(e) if not_implemented(&e) => return Ok(all(false)),
            Err(e) => return Err(e),
        };
        let mut unsaved = Vec::new();
        if let Some(l) = state.as_object_mut().and_then(|s| s.remove("unsaved")) {
            // A run that goes on has a solver set up again.
            if inst.record.module_type() != "linalg" {
                unsaved = texts(&l);
            }
        }
        let has = |k: &str| state.get(k).is_some_and(|v| !v.is_null());
        let kept = has("data") || has("base64");
        if kept {
            std::fs::create_dir_all(dir).map_err(io)?;
            std::fs::write(dir.join(STATE_FILE), state.to_string()).map_err(io)?;
        }
        Ok(Saved { kept, unsaved })
    }

    /// Gives an instance back what [`save_state`](Host::save_state) kept.
    pub fn load_state(&self, id: InstanceId, dir: &Path) -> Result<(), ErrorObject> {
        let bad = |e: &dyn std::fmt::Display| {
            let m = format!("{}: {e}", dir.display());
            ErrorObject::new(codes::STORE_CHECKPOINT, m)
        };
        let inst = self.known(id)?;
        if let Some(t0) = inst.handle.as_any().downcast_ref::<T0Handle>() {
            return t0.copy_state(dir, true).map(|_| ()).map_err(|e| bad(&e));
        }
        let text = std::fs::read_to_string(dir.join(STATE_FILE)).map_err(|e| bad(&e))?;
        let give = CallSpec {
            method: "restore".into(),
            params: serde_json::from_str(&text).map_err(|e| bad(&e))?,
            ..CallSpec::default()
        };
        self.call(id, give).map(|_| ())
    }

    /// Stops every instance (polite shutdown, then kill after the grace).
    pub fn shutdown_all(&self) {
        let all = self.instances();
        for inst in all.iter().rev() {
            if inst.tier() != Tier::T0 {
                let spec = CallSpec {
                    method: "shutdown".into(),
                    deadline: Some(self.shutdown_grace(&inst.record)),
                    ..CallSpec::default()
                };
                if inst.tier() == Tier::T2 {
                    let _ = self.call(inst.id, spec);
                }
            }
            inst.handle.shutdown(self.shutdown_grace(&inst.record));
        }
    }

    fn shutdown_grace(&self, rec: &ModuleRecord) -> Duration {
        cap_secs(rec, "shutdown_grace_s").unwrap_or(self.cfg.shutdown_grace)
    }

    // ------------------------------------------------------ calls

    /// One call from fem-exec (depth 0). Objects the module got from
    /// services during the call are forgotten when it ends.
    pub fn call(&self, id: InstanceId, spec: CallSpec) -> Result<CallOutput, ErrorObject> {
        let tree = Tree {
            depth: 0,
            chain: Vec::new(),
            parent: None,
            objects: Arc::new(Mutex::new(ObjTable::default())),
        };
        self.call_in(id, spec, &tree)
    }

    /// The same for a module that several threads need at once, such as an
    /// element while blocks are computed side by side: they wait for each
    /// other. Not from inside a call.
    pub fn call_in_turn(&self, id: InstanceId, spec: CallSpec) -> Result<CallOutput, ErrorObject> {
        let inst = self.known(id)?;
        let _turn = inst.turn.lock().unwrap_or_else(|e| e.into_inner());
        self.call(id, spec)
    }

    /// A call made while serving a request (an `ext.*` service backed by
    /// a module, an operator evaluation, ...).
    pub fn call_nested(
        &self,
        cx: &ServiceCtx<'_>,
        id: InstanceId,
        spec: CallSpec,
    ) -> Result<CallOutput, ErrorObject> {
        let tree = Tree {
            depth: cx.depth,
            chain: cx.chain.clone(),
            parent: Some(cx.call),
            objects: cx.objects.clone(),
        };
        self.call_in(id, spec, &tree)
    }

    /// A service request from kernel code (depth 0, no module): plugs
    /// that evaluate operators through `eval_service` use it.
    pub fn call_service(&self, name: &str, args: Value) -> Result<ServiceAnswer, ErrorObject> {
        self.call_service_with(name, args, vec![])
    }

    /// As [`Host::call_service`], with objects the args name as
    /// `obj:1`, `obj:2`, ... in order.
    pub fn call_service_with(
        &self,
        name: &str,
        args: Value,
        objects: Vec<Arc<PxfObject>>,
    ) -> Result<ServiceAnswer, ErrorObject> {
        let mut table = ObjTable::default();
        for o in objects {
            table.put(o);
        }
        let objects = Arc::new(Mutex::new(table));
        let cx = ServiceCtx {
            host: self,
            call: CallId(0),
            module: ModuleId::new("kernel"),
            instance: InstanceId(u32::MAX),
            stage: None,
            depth: 1,
            chain: vec![name.to_string()],
            objects: objects.clone(),
        };
        let p = self.provider(name)?;
        let v = p.call(&cx, args)?;
        let mut objs = Vec::new();
        collect_refs(&v, &mut |id| {
            if let Some(o) = objects.lock().unwrap_or_else(|e| e.into_inner()).get(id) {
                objs.push((id.to_string(), o));
            }
        });
        Ok((v, objs))
    }

    fn provider(&self, name: &str) -> Result<Arc<dyn ServiceProvider>, ErrorObject> {
        self.services
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .cloned()
            .ok_or_else(|| {
                ErrorObject::new(
                    codes::HOST_SERVICE_MISSING,
                    format!("no provider for {name}"),
                )
                .with_detail("service", name.to_string())
            })
    }

    fn known(&self, id: InstanceId) -> Result<Arc<Instance>, ErrorObject> {
        self.instance(id).ok_or_else(|| {
            ErrorObject::new(codes::HOST_SERVICE_MISSING, format!("no instance {}", id.0))
        })
    }

    /// In development mode loads the module again when its files changed
    /// (D-023). Returns how often that happened to its slot: what the module
    /// had before without saving it is gone each time.
    pub fn refresh(&self, id: InstanceId) -> Result<usize, ErrorObject> {
        if !self.cfg.dev {
            return Ok(0);
        }
        let inst = self.known(id)?;
        // Not while it waits for an answer.
        if !inst.busy.load(Ordering::Acquire) {
            self.reload(&inst)?;
        }
        let all = self.reloaded.lock().unwrap_or_else(|e| e.into_inner());
        Ok(all.iter().filter(|(slot, _)| *slot == inst.name).count())
    }

    fn call_in(
        &self,
        id: InstanceId,
        spec: CallSpec,
        tree: &Tree,
    ) -> Result<CallOutput, ErrorObject> {
        // A solve needs what the module kept of its setup: `refresh` comes
        // before that.
        let solves = spec.operation.as_deref() == Some("solve");
        let settling = self.known(id)?.settling.load(Ordering::Acquire);
        if spec.method == "run" && !solves && !settling {
            self.refresh(id)?;
        }
        let inst = self.known(id)?;
        let what = match &spec.operation {
            Some(op) => format!("{}.{op}", inst.name),
            None => format!("{}.{}", inst.name, spec.method),
        };
        if inst.busy.swap(true, Ordering::AcqRel) {
            let mut chain = tree.chain.clone();
            chain.push(what.clone());
            return Err(ErrorObject::new(
                codes::HOST_SERVICE_CYCLE,
                format!(
                    "{} is already in a call: the calls form a cycle ({})",
                    inst.name,
                    chain.join(" -> ")
                ),
            )
            .with_module(inst.record.id.as_str())
            .with_detail("chain", json!(chain)));
        }
        let _busy = BusyGuard(&inst.busy);
        let call = CallId(self.next_call.fetch_add(1, Ordering::Relaxed));
        let t0 = Instant::now();
        let span = tracing::info_span!(
            target: "host", "host.call", call = call.0, module = %inst.record.label(),
            slot = %inst.name, method = spec.operation.as_deref().unwrap_or(&spec.method),
        );
        let _span = span.enter();
        if let Some(w) = spec
            .operation
            .as_deref()
            .and_then(|op| crate::usage::operation(&inst.record, op))
        {
            self.warn_once(w);
        }
        if inst.dev.is_some() && spec.operation.as_deref() == Some("init") {
            let mut begun = inst.begun.lock().unwrap_or_else(|e| e.into_inner());
            *begun = Some(spec.again());
        }
        if spec.method == "run" {
            self.check_ports(&inst, &spec)?;
            self.check_cells(&inst, &spec)?;
        }
        let mut spec = spec;
        if ["t", "t0", "dt"]
            .iter()
            .any(|k| spec.params.contains_key(*k))
        {
            let unit = json!(self.cfg.time_unit);
            spec.params.entry("time_unit").or_insert(unit);
        }
        if inst.tier() == Tier::T0 && spec.method == "run" && spec.outputs.is_empty() {
            // A T0 module answers in files: the host reads back the output
            // ports its interface (or [[provides.service]]) declares.
            if let Some((_, outs)) = self.port_decl(&inst, &spec) {
                spec.outputs = outs.into_iter().collect();
            }
        }
        if inst.tier() == Tier::T1 {
            // A process can only map shared memory. fem-exec places T1
            // inputs there (D-055); anything else is copied once here.
            for (_, o) in spec.inputs.iter_mut() {
                if fem_pxf::shm::segments(o)
                    .iter()
                    .any(|s| s.share_fd().is_none())
                {
                    *o = Arc::new(to_shared(&self.alloc, o)?);
                }
            }
        }
        let leases = self.lease_inputs(call, &what, &spec.inputs)?;
        let hashes = self.hash_inputs(&spec.inputs);
        let mut params = spec.params.clone();
        if let Some(op) = &spec.operation {
            params.insert("operation".into(), json!(op));
            params.insert("call".into(), json!(call.0));
            // Not more than the module can use.
            let cores = spec.cores.unwrap_or(self.cfg.threads);
            let max = inst.capability("max_threads").and_then(Value::as_u64);
            let max = max.filter(|n| *n > 0).and_then(|n| u32::try_from(n).ok());
            params.insert("cores".into(), json!(max.map_or(cores, |m| m.min(cores))));
            if let Some(s) = &spec.stage {
                params.insert("stage".into(), json!(s.as_str()));
            }
        }
        let mut chain = tree.chain.clone();
        chain.push(what.clone());
        let mut cb = HostCallbacks {
            host: self,
            inst: inst.clone(),
            call,
            stage: spec.stage.clone(),
            tree: Tree {
                depth: tree.depth,
                chain,
                parent: tree.parent,
                objects: tree.objects.clone(),
            },
            inputs: spec
                .inputs
                .iter()
                .flat_map(|(_, o)| fem_pxf::shm::segments(o))
                .collect(),
            allocated: Vec::new(),
            undeclared: Vec::new(),
            asked: Vec::new(),
            served: false,
        };
        let req = Request {
            method: &spec.method,
            params,
            inputs: &spec.inputs,
            outputs: &spec.outputs,
            deadline: spec.deadline.or(inst.timeout),
        };
        inst.trace("kernel", call, || {
            let inputs = crate::dev::sketches(&spec.inputs);
            json!({"kind": "request", "method": req.method, "params": req.params, "inputs": inputs})
        });
        let asked_at = Instant::now();
        let library = inst.tier() == Tier::T2;
        if library {
            self.activity.enters(call, inst.record.id.as_str());
        }
        let r = inst.handle.request(req, &mut cb);
        if library {
            self.activity.leaves(call);
        }
        let away = asked_at.elapsed().as_secs_f64();
        inst.trace("module", call, || match &r {
            Ok(a) => json!({"kind": "response", "method": spec.method, "result": a.result}),
            Err(e) => json!({"kind": "response", "method": spec.method, "error": e}),
        });
        let undeclared = std::mem::take(&mut cb.undeclared);
        let (asked, served) = (std::mem::take(&mut cb.asked), cb.served);
        drop(cb);
        for l in leases {
            self.arbiter.release(call.0, l);
        }
        // Safety net (D-064, D-107): whatever route the call took.
        let left = self.arbiter.release_all(call.0);
        if left > 0 {
            self.warn(
                ErrorObject::new(
                    warnings::HOST_LEASE_LEAK,
                    format!("{} left {left} lease(s) open; the kernel ended them", what),
                )
                .with_module(inst.record.id.as_str())
                .with_detail("leases", left),
            );
        }
        let mut r = r.map(|resp| (resp.result, resp.outputs));
        if r.is_ok() {
            if let Err(e) = self.check_hashes(&inst, &spec.inputs, &hashes) {
                r = Err(e);
            } else if let Err(e) = self.compare_returned(&inst) {
                r = Err(e);
            }
        }
        let mut metrics = Map::new();
        let mut hashes_out = Vec::new();
        let out = r.and_then(|(mut result, mut outs)| {
            // An output may name a kernel object the module got from a
            // service during this call (`{"ref": "obj:<n>"}`), so a result
            // the kernel built (a solve, a batch) goes back without a copy.
            if let Some(Value::Object(o)) = result.get("outputs") {
                for (port, v) in o {
                    if v.get("header").is_some() {
                        continue;
                    }
                    if let Some(id) = v.get("ref").and_then(Value::as_str) {
                        let obj = cb_objects(&tree.objects, id).ok_or_else(|| {
                            ErrorObject::new(
                                codes::HOST_PORT_TYPE,
                                format!(
                                    "output {port} names {id}, which is not an object of this call"
                                ),
                            )
                            .with_detail("port", port.clone())
                        })?;
                        outs.push((
                            port.clone(),
                            PxfObject::assemble(obj.header().clone(), obj.arrays().clone())
                                .map_err(|e| {
                                    ErrorObject::new(codes::HOST_PORT_TYPE, e.to_string())
                                })?,
                        ));
                    }
                }
            }
            if let Value::Object(m) = &mut result {
                m.remove("outputs");
                if let Some(Value::Object(x)) = m.remove("metrics") {
                    metrics = x;
                }
                if let Some(Value::Array(l)) = m.remove("warnings") {
                    l.iter().for_each(|w| self.module_warning(&inst, w));
                }
            }
            // As they came: a module that goes on writing does it at once.
            if self.cfg.hash_outputs && inst.tier() != Tier::T0 {
                hashes_out = outs.iter().map(|(_, o)| hash_values(o)).collect();
            }
            let outputs = self.check_outputs(&inst, &spec, outs)?;
            Ok(CallOutput {
                call,
                result,
                outputs,
            })
        });
        if let Ok(o) = &out {
            let op = spec.operation.as_deref().unwrap_or(&spec.method);
            self.look_at(&format!("{op} of {}", inst.record.label()), &o.outputs);
            note_returned(&inst, op, &o.outputs, hashes_out);
        }
        let out = out.map_err(|e| {
            let e = if e.module.is_none() {
                e.with_module(inst.record.id.as_str())
            } else {
                e
            };
            let e = with_line(&inst.record, own_words(&inst.record, e));
            match &spec.stage {
                Some(s) if e.stage.is_none() => e.with_stage(s.as_str()),
                _ => e,
            }
        });
        let seconds = t0.elapsed().as_secs_f64();
        let out = self.keep(&inst, &spec, call, tree.parent, asked, served, out);
        let size = |l: &[(String, Arc<PxfObject>)]| l.iter().map(|(_, o)| o.nbytes() as u64).sum();
        let bytes_in: u64 = size(&spec.inputs);
        let bytes_out = out.as_ref().map_or(0, |o| size(&o.outputs));
        self.moved.0.fetch_add(bytes_in, Ordering::Relaxed);
        self.moved.1.fetch_add(bytes_out, Ordering::Relaxed);
        if let Some(o) = &self.cfg.observer {
            o.0(&Called {
                call,
                instance: &inst,
                spec: &spec,
                outcome: &out,
                seconds,
                undeclared: &undeclared,
            });
        }
        self.call_book().push(CallLog {
            call,
            module: inst.record.label(),
            method: match &spec.operation {
                Some(op) => format!("{}:{op}", spec.method),
                None => spec.method.clone(),
            },
            stage: spec.stage.as_ref().map(|s| s.as_str().to_string()),
            parent: tree.parent,
            inputs: spec
                .inputs
                .iter()
                .map(|(p, o)| (p.clone(), o.content_hash().to_hex()))
                .collect(),
            manifest: inst.record.manifest_hash.to_hex(),
            service: None,
            params: brief(&spec.params),
            seeds: inst
                .seeds
                .clone()
                .into_iter()
                .chain(seeds(&spec.params))
                .collect(),
            bytes: (bytes_in, bytes_out),
            peak_memory: inst.handle.peak_memory(),
            duration_s: seconds,
            around_s: (seconds - away).max(0.0),
            metrics,
            ok: out.is_ok(),
        });
        out
    }

    /// Writes the call down: always when all are kept, and in `bad/` when
    /// the module stopped in it, with how to make it again.
    #[allow(clippy::too_many_arguments)]
    fn keep(
        &self,
        inst: &Instance,
        spec: &CallSpec,
        call: CallId,
        parent: Option<CallId>,
        services: Vec<Asked>,
        served: bool,
        out: Result<CallOutput, ErrorObject>,
    ) -> Result<CallOutput, ErrorObject> {
        let gone = |e: &ErrorObject| {
            let c = e.code.as_str();
            [
                codes::TRANSPORT_CLOSED,
                codes::TRANSPORT_TIMEOUT,
                codes::TRANSPORT_T0_FAILED,
            ]
            .iter()
            .any(|k| k.as_str() == c)
        };
        let died = out.as_ref().is_err_and(gone) && self.cfg.replay.is_none();
        let bad;
        let to = match &self.kept {
            Some(r) => r,
            None if died => {
                bad = Recorder::new(self.cfg.run_dir.join("bad"));
                &bad
            }
            None => return out,
        };
        let done = || -> Result<(), ErrorObject> {
            let mut k = Kept {
                call: call.0,
                parent: parent.map(|p| p.0),
                instance: inst.id.0,
                module: inst.record.label(),
                slot: inst.name.clone(),
                stage: spec.stage.as_ref().map(|s| s.as_str().to_string()),
                method: spec.method.clone(),
                operation: spec.operation.clone(),
                params: spec.params.clone(),
                cores: spec.cores,
                inputs: to.ports(&spec.inputs)?,
                ports: spec.outputs.clone(),
                services,
                whole: self.kept.is_some() || !served,
                ..Kept::default()
            };
            if self.kept.is_none() {
                // How it was started, for the calls that came before.
                to.call(&Kept {
                    call: 0,
                    method: "configure".into(),
                    params: inst.config.clone(),
                    whole: true,
                    services: vec![],
                    inputs: vec![],
                    ports: vec![],
                    operation: None,
                    ..k.clone()
                })?;
            }
            match &out {
                Ok(o) => {
                    k.outputs = to.ports(&o.outputs)?;
                    k.result = o.result.clone();
                }
                Err(e) => k.error = Some(e.clone()),
            }
            to.call(&k)
        };
        if let Err(e) = done() {
            tracing::warn!(target: "host", "call {} is not kept: {}", call.0, e.message);
            return out;
        }
        if !died {
            return out;
        }
        let run = self.cfg.run_dir.display();
        out.map_err(|e| {
            let again = format!(
                "its inputs are in {}; make the call again with: fem replay {run} --call {}",
                to.dir().display(),
                call.0
            );
            let hint = match &e.hint {
                Some(h) => format!("{h}\n{again}"),
                None => again,
            };
            e.with_hint(hint)
                .with_detail("saved", to.dir().display().to_string())
        })
    }

    // ------------------------------------------------------ checks

    /// A warning a module returned: an object like an error, or a text.
    fn module_warning(&self, inst: &Instance, w: &Value) {
        let text = |k: &str| w.get(k).and_then(Value::as_str);
        let m = text("message").or(w.as_str()).map(str::to_string);
        let m = m.unwrap_or_else(|| w.to_string());
        let mut e = ErrorObject::new(warnings::HOST_MODULE_WARNING, format!("{}: {m}", inst.name))
            .with_module(inst.record.id.as_str());
        if let Some(c) = text("code") {
            e = e.with_detail("code", c.to_string());
        }
        if let Some(h) = text("hint") {
            e = e.with_hint(h);
        }
        self.warn(e);
    }

    /// The `max_cells` capability: a mesh is one block, which the kernel
    /// cannot divide for the module.
    fn check_cells(&self, inst: &Instance, spec: &CallSpec) -> Result<(), ErrorObject> {
        let max = inst.capability("max_cells").and_then(Value::as_u64);
        let Some(max) = max.filter(|n| *n > 0) else {
            return Ok(());
        };
        for (port, o) in &spec.inputs {
            if o.object_type().split('/').next() != Some("Mesh") {
                continue;
            }
            let n = crate::negotiate::cells(o);
            if n > max {
                return Err(ErrorObject::new(
                    codes::PLAN_PORT_MISMATCH,
                    format!(
                        "the {port} for {} has {n} cells; {} takes at most {max} (capability max_cells)",
                        inst.name,
                        inst.record.label()
                    ),
                )
                .with_module(inst.record.id.as_str())
                .with_detail("cells", n)
                .with_detail("max_cells", max));
            }
        }
        Ok(())
    }

    fn port_decl(
        &self,
        inst: &Instance,
        spec: &CallSpec,
    ) -> Option<(BTreeMap<String, String>, BTreeMap<String, String>)> {
        let op = spec.operation.as_deref()?;
        if op.starts_with("ext.") {
            let p = inst.record.manifest.provides.as_ref()?;
            let s = p.service.iter().find(|s| s.name.as_str() == op)?;
            return Some((
                s.inputs
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
                s.outputs
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            ));
        }
        if let Some(h) = fem_schema::hook::descriptor(op) {
            let conv = |p: &fem_schema::generated::hook::Ports| -> BTreeMap<String, String> {
                p.iter().map(|(k, v)| (k.clone(), v.to_string())).collect()
            };
            let inputs = h.inputs.as_ref().map(conv).unwrap_or_default();
            return Some((inputs, conv(&h.outputs)));
        }
        let iface = fem_schema::iface::descriptor(&inst.record.module_type())?;
        let o = fem_schema::iface::operation(iface, op)?;
        let conv = |p: &Option<fem_schema::generated::iface::Ports>| -> BTreeMap<String, String> {
            p.as_ref()
                .map(|p| p.iter().map(|(k, v)| (k.clone(), v.to_string())).collect())
                .unwrap_or_default()
        };
        Some((conv(&o.inputs), conv(&o.outputs)))
    }

    fn check_ports(&self, inst: &Instance, spec: &CallSpec) -> Result<(), ErrorObject> {
        let module = inst.record.id.as_str();
        if let Some((ins, _)) = self.port_decl(inst, spec) {
            for (port, obj) in &spec.inputs {
                // The second and later objects of a list port: state[1], ...
                let (base, item) = match port.split_once('[') {
                    Some((b, _)) => (b, true),
                    None => (port.as_str(), false),
                };
                let decl = ins.get(base).filter(|d| !item || d.contains("[]"));
                let Some(decl) = decl else {
                    return Err(ErrorObject::new(
                        codes::HOST_PORT_TYPE,
                        format!(
                            "{} has no input port {port} in {}",
                            inst.name,
                            spec.operation.as_deref().unwrap_or("run")
                        ),
                    )
                    .with_module(module)
                    .with_detail("port", port.clone()));
                };
                let pt = fem_schema::iface::PortType::parse(decl);
                let known = pt
                    .alternatives
                    .iter()
                    .any(|(n, _)| fem_pxf::spec_for(&format!("{n}/1.0")).is_some());
                if known && !pt.accepts(obj.object_type()) {
                    return Err(ErrorObject::new(
                        codes::HOST_PORT_TYPE,
                        format!(
                            "input {port} of {} wants {decl}, got {}",
                            inst.name,
                            obj.object_type()
                        ),
                    )
                    .with_module(module)
                    .with_detail("port", port.clone()));
                }
            }
            for (port, decl) in &ins {
                let pt = fem_schema::iface::PortType::parse(decl);
                // Ports of non-PXF types (Params, Array, ...) travel as params.
                let pxf = pt
                    .alternatives
                    .iter()
                    .any(|(n, _)| fem_pxf::spec_for(&format!("{n}/1.0")).is_some());
                if pxf
                    && !pt.optional
                    && !spec
                        .inputs
                        .iter()
                        .any(|(p, _)| p.split('[').next() == Some(port))
                    && !op_is_ext(spec)
                {
                    return Err(ErrorObject::new(
                        codes::HOST_PORT_TYPE,
                        format!("input {port} ({decl}) of {} is required", inst.name),
                    )
                    .with_module(module)
                    .with_detail("port", port.clone()));
                }
            }
        }
        for (port, obj) in &spec.inputs {
            self.check_port_units(inst, ("input", "wants", port), obj)?;
        }
        Ok(())
    }

    /// The units a manifest's `[ports]` declare for the arrays of a port
    /// (D-015), written with the manifest's own aliases if it likes. The
    /// registry has checked that they parse.
    fn check_port_units(
        &self,
        inst: &Instance,
        (side, says, port): (&str, &str, &str),
        obj: &PxfObject,
    ) -> Result<(), ErrorObject> {
        if self.cfg.units_check == UnitsCheck::Off {
            return Ok(());
        }
        let Some(ports) = inst.record.manifest.ports.as_ref() else {
            return Ok(());
        };
        let list = match side {
            "input" => &ports.inputs,
            _ => &ports.outputs,
        };
        let base = port.split('[').next().unwrap_or(port);
        let Some(p) = list.get(base).filter(|p| !p.units.is_empty()) else {
            return Ok(());
        };
        let table = crate::negotiate::unit_table(&inst.record.manifest)
            .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        for (path, want) in &p.units {
            let have = obj.get(path).and_then(|a| a.unit());
            let (Some(have), Ok(w)) = (have, table.parse(want)) else {
                continue;
            };
            let Some(hint) = fem_units::check(w, have).hint() else {
                continue;
            };
            let e = ErrorObject::new(
                codes::HOST_PORT_UNITS,
                format!(
                    "{side} {port}/{path} of {} {says} {want}, got {have}",
                    inst.name
                ),
            )
            .with_module(inst.record.id.as_str())
            .with_detail("port", port.to_string())
            .with_hint(hint);
            self.unit_mismatch(e)?;
        }
        Ok(())
    }

    fn check_outputs(
        &self,
        inst: &Instance,
        spec: &CallSpec,
        outs: Vec<(String, PxfObject)>,
    ) -> Result<Vec<(String, Arc<PxfObject>)>, ErrorObject> {
        let module = inst.record.id.as_str();
        let wrong = |port: &str, m: String| {
            ErrorObject::new(codes::HOST_PORT_TYPE, m)
                .with_module(module)
                .with_detail("port", port.to_string())
        };
        // What the caller asked for, then what the interface or the service
        // declares: the kernel must not have to look for a wrong object.
        let mut want = spec.outputs.clone();
        for (port, ty) in self.port_decl(inst, spec).into_iter().flat_map(|d| d.1) {
            if !want.iter().any(|w| w.0 == port) {
                let list = fem_schema::iface::PortType::parse(&ty).alternatives;
                let object = |t: &str| fem_pxf::spec_for(&format!("{t}/1.0")).is_some();
                // Only objects are sent as outputs; the rest is in the result.
                if list.iter().any(|(t, _)| object(t)) {
                    want.push((port, ty));
                }
            }
        }
        let base = |port: &str| port.split('[').next().unwrap_or(port).to_string();
        let mut v = Vec::with_capacity(outs.len());
        for (port, obj) in outs {
            let decl = want.iter().find(|(p, _)| *p == port).or_else(|| {
                let mut lists = want.iter().filter(|(_, ty)| ty.contains("[]"));
                lists.find(|(p, _)| *p == base(&port))
            });
            if let Some((_, ty)) = decl {
                let pt = fem_schema::iface::PortType::parse(ty);
                if !pt.accepts(obj.object_type()) {
                    let m = format!(
                        "output {port} of {} should be {ty}, the module wrote {}",
                        inst.name,
                        obj.object_type()
                    );
                    return Err(self.save_bad(&port, &obj, wrong(&port, m)));
                }
            }
            self.check_port_units(inst, ("output", "is declared in", &port), &obj)?;
            v.push((port, Arc::new(obj)));
        }
        for (port, ty) in &want {
            let pt = fem_schema::iface::PortType::parse(ty);
            let list = ty.contains("[]");
            if !pt.optional && !list && !v.iter().any(|(p, _)| p == port) {
                let m = format!("{} wrote no output {port} ({ty})", inst.name);
                return Err(wrong(port, m));
            }
        }
        Ok(v)
    }

    /// Keeps an object that broke a contract in `bad/` of the run folder and
    /// names the file in `e` (spec, category invalid_output).
    pub fn save_bad(&self, port: &str, obj: &PxfObject, e: ErrorObject) -> ErrorObject {
        let dir = self.cfg.run_dir.join("bad");
        let n = self.next_call.load(Ordering::Relaxed);
        let port: String = port
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let path = dir.join(format!("{n:06}_{port}.h5"));
        let saved = std::fs::create_dir_all(&dir)
            .map_err(|e| e.to_string())
            .and_then(|()| {
                let opts = fem_pxf::hdf5::H5Options::default();
                fem_pxf::hdf5::write(obj, &path, &opts).map_err(|e| e.to_string())
            });
        match saved {
            Ok(()) => e.with_detail("saved", path.display().to_string()),
            Err(why) => {
                tracing::warn!(target: "host", "{}: {why}", path.display());
                e
            }
        }
    }

    /// BLAKE3 of every input segment the OS does not protect (D-065).
    fn hash_inputs(
        &self,
        inputs: &[(String, Arc<PxfObject>)],
    ) -> Vec<(String, Segment, blake3::Hash)> {
        if !self.cfg.hash_check {
            return vec![];
        }
        let mut v: Vec<(String, Segment, blake3::Hash)> = Vec::new();
        for (port, o) in inputs {
            for s in fem_pxf::shm::segments(o) {
                if s.is_os_sealed() || v.iter().any(|(_, x, _)| x.id() == s.id()) {
                    continue;
                }
                if let Some(g) = s.try_read() {
                    let h = blake3::hash(g.bytes());
                    drop(g);
                    v.push((port.clone(), s, h));
                }
            }
        }
        v
    }

    /// Read leases on the inputs for as long as the call runs, taken in the
    /// order of the calls, which is that of the graph (D-064): nobody writes
    /// to them meanwhile.
    fn lease_inputs(
        &self,
        call: CallId,
        what: &str,
        inputs: &[(String, Arc<PxfObject>)],
    ) -> Result<Vec<LeaseId>, ErrorObject> {
        let mut seen = Vec::new();
        let mut leases = Vec::new();
        for (port, o) in inputs {
            for s in fem_pxf::shm::segments(o) {
                if seen.contains(&s.id()) {
                    continue;
                }
                seen.push(s.id());
                match self.arbiter.acquire(call.0, call.0, &s, LeaseMode::Read) {
                    Some(l) => leases.push(l),
                    None => {
                        self.arbiter.release_all(call.0);
                        let m = format!("input {port} of {what} is still being written");
                        return Err(ErrorObject::new(codes::SHM_BUSY, m));
                    }
                }
            }
        }
        Ok(leases)
    }

    /// The outputs of its last calls that are still in use have the values
    /// they had.
    fn compare_returned(&self, inst: &Instance) -> Result<(), ErrorObject> {
        let mut all = inst.returned.lock().unwrap_or_else(|e| e.into_inner());
        for r in all.iter().flatten() {
            let Some(now) = r.object.upgrade().and_then(|o| hash_values(&o)) else {
                continue;
            };
            if now != r.hash {
                let e = ErrorObject::new(
                    codes::HOST_OUTPUT_MODIFIED,
                    format!(
                        "{} changed the output {} of {} after it had returned it",
                        inst.name, r.port, r.operation
                    ),
                )
                .with_module(inst.record.id.as_str())
                .with_detail("port", r.port.clone())
                .with_detail("operation", r.operation.clone())
                .with_hint(
                    "give each output memory of its own, and copy what the module works on later",
                );
                all.clear();
                return Err(e);
            }
        }
        Ok(())
    }

    /// The comparison for every module, for the end of a run: a module may
    /// have no next call.
    pub fn compare_outputs(&self) -> Result<(), ErrorObject> {
        self.instances()
            .iter()
            .try_for_each(|i| self.compare_returned(i))
    }

    fn check_hashes(
        &self,
        inst: &Instance,
        inputs: &[(String, Arc<PxfObject>)],
        before: &[(String, Segment, blake3::Hash)],
    ) -> Result<(), ErrorObject> {
        let _ = inputs;
        for (port, s, h) in before {
            let now = s.try_read().map(|g| blake3::hash(g.bytes()));
            if now.as_ref() != Some(h) {
                return Err(ErrorObject::new(
                    codes::HOST_INPUT_MODIFIED,
                    format!(
                        "{} changed its input {port} during the call; inputs are read-only",
                        inst.name
                    ),
                )
                .with_module(inst.record.id.as_str())
                .with_detail("port", port.clone())
                .with_hint(
                    "copy the input into memory from core.memory.alloc before changing it",
                ));
            }
        }
        Ok(())
    }
}

/// Remembers what a call returned, for [`Host::compare_outputs`].
fn note_returned(
    inst: &Instance,
    op: &str,
    outputs: &[(String, Arc<PxfObject>)],
    hashes: Vec<Option<blake3::Hash>>,
) {
    let made = outputs.iter().zip(hashes).filter_map(|((port, o), hash)| {
        Some(Returned {
            operation: op.to_string(),
            port: port.clone(),
            object: Arc::downgrade(o),
            hash: hash?,
        })
    });
    let made: Vec<_> = made.collect();
    if made.is_empty() {
        return;
    }
    let mut all = inst.returned.lock().unwrap_or_else(|e| e.into_inner());
    all.push_front(made);
    all.truncate(CALLS_COMPARED);
}

/// Of the values of an object, or `None` while somebody writes them.
fn hash_values(o: &PxfObject) -> Option<blake3::Hash> {
    let mut h = blake3::Hasher::new();
    for a in o.arrays().values() {
        h.update(a.read().ok()?.bytes());
    }
    Some(h.finalize())
}

/// A copy of `obj` in one shared, sealed segment.
pub fn to_shared(alloc: &Allocator, obj: &PxfObject) -> Result<PxfObject, ErrorObject> {
    let pe = |e: fem_pxf::PxfError| ErrorObject::new(e.code(), e.to_string());
    let mut offs = Vec::new();
    let mut total = 0usize;
    for a in obj.arrays().values() {
        offs.push(total);
        total += a.meta().nbytes().div_ceil(64) * 64;
    }
    let seg = alloc
        .alloc(SegmentSpec {
            bytes: total.max(64),
            backing: Backing::Shared,
        })
        .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
    {
        let mut g = seg
            .try_write()
            .ok_or_else(|| ErrorObject::new(codes::RUNTIME_CANCELLED, "new segment busy"))?;
        let bytes = g.bytes_mut();
        for (a, o) in obj.arrays().values().zip(&offs) {
            let r = a.read().map_err(pe)?;
            bytes[*o..*o + r.bytes().len()].copy_from_slice(r.bytes());
        }
    }
    let mut arrays = BTreeMap::new();
    for ((p, a), o) in obj.arrays().iter().zip(&offs) {
        arrays.insert(
            p.clone(),
            fem_pxf::PxfArray::new(a.meta().clone(), seg.clone(), *o).map_err(pe)?,
        );
    }
    PxfObject::assemble(obj.header().clone(), arrays).map_err(pe)
}

fn op_is_ext(spec: &CallSpec) -> bool {
    spec.operation
        .as_deref()
        .is_some_and(|o| o.starts_with("ext."))
}

/// The first number of an object that is not finite, with its place.
fn first_nonfinite(o: &PxfObject) -> Option<(String, usize, f64)> {
    let floats = |a: &fem_pxf::PxfArray| a.to_vec::<f64>().ok();
    o.arrays().iter().find_map(|(name, a)| {
        let v = floats(a)?;
        let k = v.iter().position(|x| !x.is_finite())?;
        Some((name.to_string(), k, v[k]))
    })
}

struct BusyGuard<'a>(&'a AtomicBool);

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// A command's program, relative to the module folder when it names a
/// file there; `{root}` in any argument is the module folder.
fn resolve_command(root: &Path, cmd: &[String]) -> Vec<String> {
    let root = std::path::absolute(root).unwrap_or_else(|_| root.to_path_buf());
    let r = root.display().to_string();
    let mut v: Vec<String> = cmd.iter().map(|a| a.replace("{root}", &r)).collect();
    if let Some(p) = v.first_mut() {
        let cand = root.join(&*p);
        if !Path::new(p.as_str()).is_absolute() && cand.exists() {
            *p = cand.display().to_string();
        }
    }
    v
}

/// `python -m <package>` finds a package that lies in the module folder and is
/// not installed: Python looks in `PYTHONPATH`, and the process runs in the run
/// folder.
fn python_path(root: &Path, cmd: &[String]) -> Option<(String, String)> {
    let program = Path::new(cmd.first()?).file_name()?.to_str()?;
    if !program.starts_with("python") {
        return None;
    }
    let old = std::env::var_os("PYTHONPATH").unwrap_or_default();
    // Absolute: the process has another working folder than the kernel.
    let root = std::path::absolute(root).unwrap_or_else(|_| root.to_path_buf());
    let dirs = std::iter::once(root)
        .chain(std::env::split_paths(&old).filter(|p| !p.as_os_str().is_empty()));
    let joined = std::env::join_paths(dirs).ok()?;
    Some(("PYTHONPATH".into(), joined.into_string().ok()?))
}

/// Where Python keeps what it compiled. In the module's folder a changed
/// `__pycache__` would run in place of the source that the lock pins.
fn python_cache() -> Option<(String, String)> {
    let name = "PYTHONPYCACHEPREFIX";
    if std::env::var_os(name).is_some_and(|v| !v.is_empty()) {
        return None;
    }
    let dir = crate::registry::home_dir()?.join(".fem").join("pycache");
    Some((name.into(), dir.into_os_string().into_string().ok()?))
}

fn cb_objects(objects: &Arc<Mutex<ObjTable>>, id: &str) -> Option<Arc<PxfObject>> {
    objects.lock().unwrap_or_else(|e| e.into_inner()).get(id)
}

/// Calls `f` with every `"ref": "obj:<n>"` id in `v`.
fn collect_refs(v: &Value, f: &mut dyn FnMut(&str)) {
    match v {
        Value::Object(m) => {
            if let Some(Value::String(id)) = m.get("ref") {
                if id.starts_with("obj:") {
                    f(id);
                }
            }
            for x in m.values() {
                collect_refs(x, f);
            }
        }
        Value::Array(a) => {
            for x in a {
                collect_refs(x, f);
            }
        }
        _ => {}
    }
}

/// Calls `f` with every text in `v`.
fn any_text(v: &Value, f: &mut dyn FnMut(&str)) {
    match v {
        Value::String(s) => f(s),
        Value::Array(a) => a.iter().for_each(|x| any_text(x, f)),
        Value::Object(m) => m.values().for_each(|x| any_text(x, f)),
        _ => {}
    }
}

/// A request for the list of kept calls.
fn asked_of(
    to: &Recorder,
    service: &str,
    r: &Result<Value, ErrorObject>,
    got: &[(String, Arc<PxfObject>)],
) -> Asked {
    let mut a = Asked {
        service: service.into(),
        ..Asked::default()
    };
    match r {
        Ok(v) => a.result = v.clone(),
        Err(e) => a.error = Some(e.clone()),
    }
    match to.ports(got) {
        Ok(l) => a.objects = l.into_iter().collect(),
        Err(e) => tracing::warn!(target: "host", "{service}: {}", e.message),
    }
    a
}

// ---------------------------------------------------------- callbacks

/// Serves one call's requests.
struct HostCallbacks<'h> {
    host: &'h Host,
    inst: Arc<Instance>,
    call: CallId,
    stage: Option<StageId>,
    tree: Tree,
    inputs: Vec<Segment>,
    allocated: Vec<Segment>,
    undeclared: Vec<String>,
    /// Requests and their answers, if calls are kept.
    asked: Vec<Asked>,
    /// Whether there was a request at all.
    served: bool,
}

impl HostCallbacks<'_> {
    fn segment(&self, name: &str) -> Option<Segment> {
        let objs = self.tree.objects.lock().unwrap_or_else(|e| e.into_inner());
        self.inputs
            .iter()
            .chain(self.allocated.iter())
            .cloned()
            .chain(objs.objects().flat_map(|o| fem_pxf::shm::segments(o)))
            .find(|s| fem_pxf::shm::segment_name(s) == name)
    }

    fn resolver(&self) -> BTreeMap<String, Segment> {
        let objs = self.tree.objects.lock().unwrap_or_else(|e| e.into_inner());
        self.inputs
            .iter()
            .chain(self.allocated.iter())
            .cloned()
            .chain(objs.objects().flat_map(|o| fem_pxf::shm::segments(o)))
            .map(|s| (fem_pxf::shm::segment_name(&s), s))
            .collect()
    }

    /// Inline objects (`{"header": ...}`) become `obj:<n>`.
    fn intern(&self, v: &mut Value) -> Result<(), ErrorObject> {
        match v {
            Value::Object(m) if m.contains_key("header") => {
                let res = self.resolver();
                let obj = fem_pxf::shm::decode(&m["header"], &res)
                    .map_err(|e| ErrorObject::new(e.code(), format!("object in request: {e}")))?;
                let id = self
                    .tree
                    .objects
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .put(Arc::new(obj));
                *v = Value::String(id);
                Ok(())
            }
            Value::Object(m) => {
                for x in m.values_mut() {
                    self.intern(x)?;
                }
                Ok(())
            }
            Value::Array(a) => {
                for x in a {
                    self.intern(x)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// The objects that params or a result name.
    fn objects_in(&self, v: &Value) -> Vec<(String, Arc<PxfObject>)> {
        let table = self.tree.objects.lock().unwrap_or_else(|e| e.into_inner());
        let mut all: Vec<(String, Arc<PxfObject>)> = Vec::new();
        any_text(v, &mut |s| {
            if s.starts_with("obj:") && !all.iter().any(|(id, _)| id == s) {
                all.extend(table.get(s).map(|o| (s.to_string(), o)));
            }
        });
        all
    }

    /// Adds headers to every `{"ref": "obj:<n>"}` of a result and lists
    /// the segments the module must receive.
    fn expose(&self, v: &mut Value, share: &mut Vec<Segment>) {
        match v {
            Value::Object(m) => {
                let id = m.get("ref").and_then(Value::as_str).map(str::to_string);
                if let Some(id) = id {
                    let mut obj = self
                        .tree
                        .objects
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&id);
                    // A process can only map shared memory.
                    if let Some(o) = obj.as_ref().filter(|_| self.inst.tier() == Tier::T1) {
                        if fem_pxf::shm::segments(o)
                            .iter()
                            .any(|s| s.share_fd().is_none())
                        {
                            if let Ok(c) = to_shared(&self.host.alloc, o) {
                                let c = Arc::new(c);
                                self.tree
                                    .objects
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .replace(&id, c.clone());
                                obj = Some(c);
                            }
                        }
                    }
                    if let Some(o) = obj {
                        if let Ok(h) = fem_pxf::shm::encode_header(&o) {
                            m.insert("type".into(), json!(o.object_type()));
                            m.insert("header".into(), h);
                        }
                        for s in fem_pxf::shm::segments(&o) {
                            if !share.iter().any(|x| x.id() == s.id()) {
                                share.push(s);
                            }
                        }
                    }
                }
                for (k, x) in m.iter_mut() {
                    if k != "header" {
                        self.expose(x, share);
                    }
                }
            }
            Value::Array(a) => {
                for x in a {
                    self.expose(x, share);
                }
            }
            _ => {}
        }
    }

    fn serve(&mut self, method: &str, mut params: Value) -> Result<Value, ErrorObject> {
        let depth = self.tree.depth + 1;
        let max = self.host.cfg.max_depth;
        let mut chain = self.tree.chain.clone();
        chain.push(method.to_string());
        if depth > max {
            return Err(ErrorObject::new(
                codes::HOST_NESTING_DEPTH,
                format!(
                    "service calls nest deeper than {max}: {}",
                    chain.join(" -> ")
                ),
            )
            .with_detail("chain", json!(chain))
            .with_detail("limit", max)
            .with_hint("raise [runtime] max_service_depth, or flatten the calls"));
        }
        if self.tree.chain.iter().any(|c| c == method) {
            return Err(ErrorObject::new(
                codes::HOST_SERVICE_CYCLE,
                format!("service calls form a cycle: {}", chain.join(" -> ")),
            )
            .with_detail("chain", json!(chain)));
        }
        if depth * 4 == max * 3 {
            self.host.warn(
                ErrorObject::new(
                    warnings::HOST_NESTING_DEEP,
                    format!(
                        "service nesting reached {depth} of {max}; the calls are {}",
                        chain.join(" -> ")
                    ),
                )
                .with_detail("chain", json!(chain)),
            );
        }
        if !self.inst.requires.contains(method) && !ALWAYS_ALLOWED.contains(&method) {
            self.undeclared.push(method.to_string());
            return Err(ErrorObject::new(
                codes::HOST_SERVICE_MISSING,
                format!(
                    "{} asked for {method}, which is not in its [requires.services]",
                    self.inst.name
                ),
            )
            .with_module(self.inst.record.id.as_str())
            .with_detail("service", method.to_string()));
        }
        self.intern(&mut params)?;
        if method.starts_with("core.") && fem_schema::services::spec(method).is_some() {
            if let Err(errs) = fem_schema::services::check_params(method, &params) {
                let mut e = ErrorObject::new(
                    codes::TRANSPORT_BAD_MESSAGE,
                    format!("{method}: bad params: {}", errs.join("; ")),
                );
                e.category = fem_ids::Category::InvalidParams.into();
                return Err(e);
            }
            let root = fem_schema::services::schema();
            let def = root["x-services"][method]["params"].as_str();
            let def = def.unwrap_or_default().trim_start_matches("#/$defs/");
            let what = format!("a request for {method}");
            for w in crate::usage::message(&self.inst.record, (root, def), &what, &params) {
                self.host.warn_once(w);
            }
        }
        let _span = tracing::debug_span!(
            target: "host", "host.service", call = self.call.0, service = method
        )
        .entered();
        let p = match self.host.cfg.replay {
            Some(_) => Ok(None),
            None => self.host.provider(method).map(Some),
        };
        let by = match &p {
            Ok(Some(p)) => {
                let core = || fem_schema::services::spec(method).map(|s| s.version.as_str());
                let v = p.version().or_else(core).map(str::to_string);
                (v, p.provided_by())
            }
            _ => (None, None),
        };
        let cx = ServiceCtx {
            host: self.host,
            call: self.call,
            module: self.inst.record.id.clone(),
            instance: self.inst.id,
            stage: self.stage.clone(),
            depth,
            chain,
            objects: self.tree.objects.clone(),
        };
        let t0 = Instant::now();
        let asked = params.as_object().map(brief).unwrap_or_default();
        let sent = self.objects_in(&params);
        let r = match (p, &self.host.cfg.replay) {
            (_, Some(a)) => a.answer(method, self.call, &self.host.alloc, &self.tree.objects),
            (Ok(Some(p)), _) => p.call(&cx, params),
            (Ok(None), None) => unreachable!("a provider was looked up"),
            (Err(e), _) => Err(e),
        };
        self.served = true;
        let got = r.as_ref().map(|v| self.objects_in(v)).unwrap_or_default();
        self.host.look_at(method, &got);
        if let Some(to) = &self.host.kept {
            self.asked.push(asked_of(to, method, &r, &got));
        }
        let hashes = |l: &[(String, Arc<PxfObject>)]| -> Vec<(String, String)> {
            l.iter()
                .map(|(p, o)| (p.clone(), o.content_hash().to_hex()))
                .collect()
        };
        let size = |l: &[(String, Arc<PxfObject>)]| l.iter().map(|(_, o)| o.nbytes() as u64).sum();
        self.host.call_book().push(CallLog {
            call: self.call,
            module: self.inst.record.label(),
            method: method.to_string(),
            stage: self.stage.as_ref().map(|s| s.as_str().to_string()),
            parent: Some(self.call),
            // Hashes cost a pass over the data: only for a run that is
            // meant to be made again.
            inputs: match self.host.kept {
                Some(_) => hashes(&sent),
                None => vec![],
            },
            manifest: self.inst.record.manifest_hash.to_hex(),
            service: Some((by.0.unwrap_or_default(), by.1.unwrap_or("kernel".into()))),
            params: asked,
            seeds: Map::new(),
            bytes: (size(&sent), size(&got)),
            peak_memory: None,
            duration_s: t0.elapsed().as_secs_f64(),
            around_s: 0.0,
            metrics: Map::new(),
            ok: r.is_ok(),
        });
        r.map_err(|inner| {
            let c = inner.code.as_str();
            if c == codes::HOST_NESTING_DEPTH.0
                || c == codes::HOST_SERVICE_CYCLE.0
                || c == codes::HOST_SERVICE_MISSING.0
            {
                return inner;
            }
            let msg = format!("{method} failed: {}", inner.message);
            ErrorObject::new(codes::HOST_SERVICE_FAILED, msg)
                .with_detail("service", method.to_string())
                .with_cause(inner)
        })
    }

    fn alloc(&mut self, params: &Value) -> Result<(Value, Segment), ErrorObject> {
        let tag = params.get("tag").and_then(Value::as_str);
        let what = tag.map_or(String::new(), |t| format!(" for {t}"));
        let bad = |m: String| {
            let mut e = ErrorObject::new(codes::TRANSPORT_BAD_MESSAGE, m);
            e.category = fem_ids::Category::InvalidParams.into();
            e.with_detail("tag", tag.unwrap_or_default().to_string())
        };
        if let Err(errs) = fem_schema::services::check_params("core.memory.alloc", params) {
            return Err(bad(format!("core.memory.alloc: {}", errs.join("; "))));
        }
        let given = params.get("bytes").and_then(Value::as_u64).unwrap_or(0);
        // The size of the array the buffer is for, when the module says it.
        let shape = params.get("shape").and_then(Value::as_array);
        let dtype = params.get("dtype").and_then(Value::as_str);
        let size = |name: &str| {
            let d = fem_pxf::DType::ALL.into_iter().find(|d| d.name() == name);
            d.map_or(8, |d| d.size() as u64)
        };
        let need = shape.map(|s| {
            let one = size(dtype.unwrap_or("f64"));
            let mut n = s.iter().filter_map(Value::as_u64);
            n.try_fold(one, u64::checked_mul)
        });
        let bytes = match need {
            Some(None) => return Err(bad(format!("core.memory.alloc{what}: shape is too large"))),
            Some(Some(n)) if given > 0 && given < n => {
                return Err(bad(format!(
                    "core.memory.alloc{what}: {given} bytes are too few for shape {} of {}, which needs {n}",
                    params["shape"],
                    dtype.unwrap_or("f64")
                )));
            }
            Some(Some(n)) => given.max(n),
            None => given,
        };
        let seg = self
            .host
            .alloc
            .alloc(SegmentSpec {
                bytes: (bytes as usize).max(1),
                backing: Backing::Shared,
            })
            .map_err(|e| {
                let m = format!("core.memory.alloc{what}, {bytes} bytes: {e}");
                ErrorObject::new(e.code(), m)
            })?;
        tracing::debug!(
            target: "host", module = self.inst.record.id.as_str(), bytes,
            tag = tag.unwrap_or_default(), "memory for a module"
        );
        self.allocated.push(seg.clone());
        Ok((
            json!({"segment": fem_pxf::shm::segment_name(&seg), "offset": 0, "len": bytes}),
            seg,
        ))
    }

    fn lease(&mut self, method: &str, params: &Value) -> Result<Value, ErrorObject> {
        if method == "lease.release" {
            let id = params
                .get("lease")
                .and_then(Value::as_str)
                .and_then(|s| s.strip_prefix("l:"))
                .and_then(|n| n.parse().ok())
                .map(fem_ids::LeaseId);
            let ok = id.is_some_and(|l| self.host.arbiter.release(self.call.0, l));
            if !ok {
                return Err(ErrorObject::new(
                    codes::BATCH_BAD_REF,
                    format!(
                        "lease.release: {} is not held by this call",
                        params["lease"]
                    ),
                ));
            }
            return Ok(json!({}));
        }
        let name = params
            .get("segment")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let mode = match params.get("mode").and_then(Value::as_str) {
            Some("write") => LeaseMode::Write,
            _ => LeaseMode::Read,
        };
        let seg = self.segment(name).ok_or_else(|| {
            ErrorObject::new(
                codes::BATCH_BAD_REF,
                format!("lease.acquire: unknown segment {name}"),
            )
        })?;
        let lease = self
            .host
            .arbiter
            .acquire(self.call.0, self.call.0, &seg, mode)
            .ok_or_else(|| {
                ErrorObject::new(
                    codes::RUNTIME_CANCELLED,
                    format!("lease.acquire: {name} cannot be leased for {mode:?}"),
                )
            })?;
        Ok(json!({"lease": format!("l:{}", lease.0)}))
    }
}

impl Callbacks for HostCallbacks<'_> {
    fn request(&mut self, method: &str, params: Value, tier: Tier) -> CallbackReply {
        let _ = tier;
        let inst = self.inst.clone();
        inst.trace(
            "module",
            self.call,
            || json!({"kind": "request", "method": method, "params": params}),
        );
        let reply = self.answer(method, params);
        inst.trace("kernel", self.call, || match &reply.result {
            Ok(v) => json!({"kind": "response", "method": method, "result": v}),
            Err(e) => json!({"kind": "response", "method": method, "error": e}),
        });
        reply
    }

    fn notification(&mut self, method: &str, params: Value) {
        self.inst.trace(
            "module",
            self.call,
            || json!({"kind": "notification", "method": method, "params": params}),
        );
        self.said(method, params);
    }

    fn segments(&self) -> Vec<Segment> {
        self.allocated.clone()
    }
}

impl HostCallbacks<'_> {
    fn answer(&mut self, method: &str, params: Value) -> CallbackReply {
        match method {
            "lease.acquire" | "lease.release" => CallbackReply {
                result: self.lease(method, &params),
                share: vec![],
            },
            "core.memory.alloc" => match self.alloc(&params) {
                Ok((v, s)) => CallbackReply {
                    result: Ok(v),
                    share: vec![s],
                },
                Err(e) => CallbackReply {
                    result: Err(e),
                    share: vec![],
                },
            },
            "core.log.message" | "core.log.progress" => {
                self.said(method, params);
                CallbackReply {
                    result: Ok(json!({})),
                    share: vec![],
                }
            }
            "batch" => self.batch(params),
            _ => {
                let r = self.serve(method, params);
                let mut share = Vec::new();
                let result = r.map(|mut v| {
                    self.expose(&mut v, &mut share);
                    v
                });
                CallbackReply { result, share }
            }
        }
    }

    fn said(&mut self, method: &str, params: Value) {
        let msg = params
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let module = self.inst.record.id.as_str();
        match (method, params.get("level").and_then(Value::as_str)) {
            (_, Some("error")) => tracing::error!(target: "module", module, "{msg}"),
            (_, Some("warn")) => tracing::warn!(target: "module", module, "{msg}"),
            (_, Some("debug")) => tracing::debug!(target: "module", module, "{msg}"),
            (_, Some("trace")) => tracing::trace!(target: "module", module, "{msg}"),
            ("progress" | "core.log.progress", _) => {
                tracing::info!(target: "module", module, progress = %params, "progress")
            }
            _ => tracing::info!(target: "module", module, "{msg}"),
        }
    }

    fn batch(&mut self, params: Value) -> CallbackReply {
        let ex = self.host.batch;
        let entries = match ex
            .parse(&params)
            .and_then(|es| ex.check(&es, &self.inst.requires).map(|_| es))
        {
            Ok(es) => es,
            Err(mut e) => {
                e.category = fem_ids::Category::InvalidParams.into();
                return CallbackReply {
                    result: Err(e),
                    share: vec![],
                };
            }
        };
        // The batch is one nesting level (D-098): its entries are served
        // as if asked directly.
        let (results, drop) = ex.run(entries, &mut |e| self.serve(&e.method, e.params.clone()));
        {
            let mut objs = self.tree.objects.lock().unwrap_or_else(|e| e.into_inner());
            for id in &drop {
                objs.remove(id);
            }
        }
        let mut reply = BatchExecutor::reply(&results);
        let mut share = Vec::new();
        self.expose(&mut reply, &mut share);
        CallbackReply {
            result: Ok(reply),
            share,
        }
    }
}

// ---------------------------------------------------------- ext services

/// Who answers for a service.
#[derive(Clone)]
enum Provider {
    Running(InstanceId),
    Slot(Arc<Later>),
}

/// A module that starts when it is first needed.
struct Later {
    module_ref: String,
    slot: String,
    params: Value,
    started: Mutex<Option<InstanceId>>,
}

impl Later {
    fn instance(&self, host: &Host) -> Result<InstanceId, ErrorObject> {
        let mut started = self.started.lock().unwrap_or_else(|e| e.into_inner());
        let id = match *started {
            Some(id) => id,
            None => host.start(&self.module_ref, &self.slot, self.params.clone())?,
        };
        *started = Some(id);
        Ok(id)
    }
}

/// An `ext.*` service backed by a provider module's instance.
struct ModuleService {
    name: fem_ids::ServiceName,
    version: String,
    by: Provider,
    inputs: Vec<String>,
    outputs: Vec<(String, String)>,
    /// `id@version` of the module.
    module: String,
}

impl ServiceProvider for ModuleService {
    fn provided_by(&self) -> Option<String> {
        Some(self.module.clone())
    }

    fn name(&self) -> &fem_ids::ServiceName {
        &self.name
    }

    fn version(&self) -> Option<&str> {
        Some(&self.version)
    }

    fn call(&self, cx: &ServiceCtx<'_>, args: Value) -> Result<Value, ErrorObject> {
        let mut spec = CallSpec::run(self.name.as_str());
        if let Value::Object(m) = args {
            for (k, v) in m {
                if self.inputs.contains(&k) {
                    if let Some(id) = v.as_str().filter(|s| s.starts_with("obj:")) {
                        spec.inputs.push((k, cx.object(&json!(id))?));
                        continue;
                    }
                }
                spec.params.insert(k, v);
            }
        }
        spec.outputs = self
            .outputs
            .iter()
            .map(|(p, t)| (p.clone(), format!("{}?", t.trim_end_matches('?'))))
            .collect();
        spec.stage = cx.stage.clone();
        let id = match &self.by {
            Provider::Running(id) => *id,
            Provider::Slot(p) => p.instance(cx.host)?,
        };
        let out = cx.host.call_nested(cx, id, spec)?;
        let mut v = out.result;
        if !v.is_object() {
            v = json!({});
        }
        let n = out.outputs.len();
        for (port, obj) in out.outputs {
            let id = cx.put(obj);
            if n == 1 {
                v["ref"] = json!(id);
            }
            v[port.as_str()] = json!({ "ref": id });
        }
        Ok(v)
    }
}

/// Every segment name a module may refer to (for tests).
pub fn names(segs: &[Segment]) -> BTreeSet<String> {
    segs.iter().map(fem_pxf::shm::segment_name).collect()
}
