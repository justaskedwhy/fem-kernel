//! One way of calling a module, the same for every tier (LLD 11,
//! `ModuleHandle`): T0 files ([`T0Handle`]), T1 a process on a socket
//! ([`T1Handle`]) and T2 a library in the kernel process
//! ([`crate::abi::T2Handle`]).
//!
//! A handle turns a [`Request`] into the tier's own form (headers with
//! `shm://`, `file://` or `mem://` refs), sends it, serves the module's
//! callbacks through [`Callbacks`] while it runs, and turns the reply back
//! into PXF objects. It knows nothing about ports, leases or services:
//! that is [`crate::Host`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

use fem_ids::{ModuleId, codes};
use fem_pxf::PxfObject;
use fem_runtime::{IoHandle, Runtime};
use fem_schema::ErrorObject;
use fem_shm::{Allocator, Segment};
use fem_transport::{Handler, ModuleProcess, Reply, RpcError, SpawnSpec, T0Call, TransportError};
use serde_json::{Map, Value, json};

/// The three tiers (spec, driver tiers).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tier {
    /// Files in a call folder.
    T0,
    /// A process on a Unix socket with shared memory.
    T1,
    /// A library loaded into the kernel (C ABI).
    T2,
}

impl Tier {
    /// `"T0"`, `"T1"` or `"T2"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Tier::T0 => "T0",
            Tier::T1 => "T1",
            Tier::T2 => "T2",
        }
    }
}

/// One request to a module: a method (`run`, `initialize`, `configure`,
/// `shutdown`), its params without the ports, and the ports.
#[derive(Debug)]
pub struct Request<'a> {
    /// JSON-RPC method.
    pub method: &'a str,
    /// Params; for `run`, everything except `inputs` and `outputs`.
    pub params: Map<String, Value>,
    /// Input ports and their objects.
    pub inputs: &'a [(String, Arc<PxfObject>)],
    /// Output ports: name and PXF type.
    pub outputs: &'a [(String, String)],
    /// Optional deadline (D-081: none by default).
    pub deadline: Option<Duration>,
}

/// What came back.
#[derive(Debug, Default)]
pub struct Response {
    /// The JSON result (for `run`: outputs headers, metrics, warnings and
    /// operation results such as a step's status).
    pub result: Value,
    /// Output ports decoded into PXF objects.
    pub outputs: Vec<(String, PxfObject)>,
}

/// The answer to a callback, plus segments a T1 module must receive first.
#[derive(Debug)]
pub struct CallbackReply {
    /// Result or error.
    pub result: Result<Value, ErrorObject>,
    /// Segments the module needs to read the result.
    pub share: Vec<Segment>,
}

/// What the host does with a module's requests during a call. One value
/// per call; [`crate::Host`] implements it.
pub trait Callbacks: Send {
    /// A request from the module (`core.*`, `ext.*`, `batch`,
    /// `lease.acquire`, ...). `tier` says how to encode object headers in
    /// the result.
    fn request(&mut self, method: &str, params: Value, tier: Tier) -> CallbackReply;
    /// A notification (`log`, `progress`).
    fn notification(&mut self, method: &str, params: Value);
    /// Segments made during the call (`core.memory.alloc`), for decoding
    /// the outputs.
    fn segments(&self) -> Vec<Segment>;
}

/// No callbacks: every request is refused. For the handshake and shutdown.
#[derive(Debug, Default)]
pub struct NoCallbacks;

impl Callbacks for NoCallbacks {
    fn request(&mut self, method: &str, _params: Value, _tier: Tier) -> CallbackReply {
        CallbackReply {
            result: Err(ErrorObject::new(
                codes::HOST_SERVICE_MISSING,
                format!("{method} is not available here"),
            )),
            share: vec![],
        }
    }
    fn notification(&mut self, _method: &str, _params: Value) {}
    fn segments(&self) -> Vec<Segment> {
        vec![]
    }
}

/// One way of calling a module.
pub trait ModuleHandle: Send + Sync + std::fmt::Debug {
    /// Its tier.
    fn tier(&self) -> Tier;
    /// Sends one request and waits for the reply, serving callbacks.
    fn request(&self, req: Request<'_>, cb: &mut dyn Callbacks) -> Result<Response, ErrorObject>;
    /// Stops the module: polite `shutdown`, then kill after `grace`.
    fn shutdown(&self, grace: Duration);
    /// The most memory its process held during the last request, in bytes.
    /// The kernel's own for a library.
    fn peak_memory(&self) -> Option<u64> {
        None
    }
    /// For downcasting (the compiled-kernel plug needs the T2 table).
    fn as_any(&self) -> &dyn std::any::Any;
}

/// The high-water mark of the resident memory of a process, where the
/// system tells it (`/proc`).
pub(crate) fn peak_of(pid: &str) -> Option<u64> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let line = text.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
    let kib: u64 = line.trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(kib * 1024)
}

/// A transport failure as an ErrorObject.
pub fn transport_error(module: &ModuleId, e: &TransportError) -> ErrorObject {
    let mut o = ErrorObject::new(e.code(), e.to_string()).with_module(module.as_str());
    if let TransportError::Closed { stderr, code, .. } = e {
        o = o.with_detail("stderr", json!(stderr));
        if let Some(c) = code {
            o = o.with_detail("exit_code", json!(c));
        }
    }
    o
}

/// A module's JSON-RPC error as an ErrorObject (`host.module_error`
/// wrapping the module's own object, D-096).
pub fn module_error(module: &ModuleId, e: &RpcError) -> ErrorObject {
    // A module without some method answers with JSON-RPC's own error.
    let code = match e.code {
        -32601 => codes::MODULE_NOT_IMPLEMENTED,
        _ => codes::HOST_MODULE_ERROR,
    };
    let inner = e
        .error_object()
        .unwrap_or_else(|| ErrorObject::new(code, e.message.clone()));
    ErrorObject::new(
        codes::HOST_MODULE_ERROR,
        format!("module {module} failed: {}", inner.message),
    )
    .with_module(module.as_str())
    .with_cause(inner)
}

/// An ErrorObject as a JSON-RPC error for the wire.
pub fn rpc_error(e: &ErrorObject) -> RpcError {
    RpcError {
        code: i64::from(e.jsonrpc_code()),
        message: e.message.clone(),
        data: serde_json::to_value(e).ok(),
    }
}

/// Builds `inputs` / `outputs` and decodes the reply for header-based tiers.
pub(crate) fn port_params(
    params: &mut Map<String, Value>,
    inputs: &[(String, Arc<PxfObject>)],
    outputs: &[(String, String)],
    encode: impl Fn(&PxfObject) -> Result<Value, ErrorObject>,
) -> Result<(), ErrorObject> {
    if !inputs.is_empty() {
        let mut m = Map::new();
        for (port, obj) in inputs {
            m.insert(port.clone(), encode(obj)?);
        }
        params.insert("inputs".into(), Value::Object(m));
    }
    if !outputs.is_empty() {
        let mut m = Map::new();
        for (port, ty) in outputs {
            m.insert(port.clone(), json!({"type": ty, "schema": "1.0"}));
        }
        params.insert("outputs".into(), Value::Object(m));
    }
    Ok(())
}

/// An object as an `ObjRef` with an `shm://` header (T1).
pub fn shm_objref(obj: &PxfObject) -> Result<Value, ErrorObject> {
    let header =
        fem_pxf::shm::encode_header(obj).map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
    Ok(json!({
        "type": obj.object_type(),
        "schema": obj.header().schema.split('/').nth(1).unwrap_or("1.0"),
        "header": header,
    }))
}

pub(crate) fn decode_outputs(
    module: &ModuleId,
    result: &Value,
    segments: Vec<Segment>,
) -> Result<Vec<(String, PxfObject)>, ErrorObject> {
    let Some(outs) = result.get("outputs").and_then(Value::as_object) else {
        return Ok(vec![]);
    };
    let resolver: BTreeMap<String, Segment> = segments
        .into_iter()
        .map(|s| (fem_pxf::shm::segment_name(&s), s))
        .collect();
    let mut v = Vec::new();
    for (port, r) in outs {
        let Some(header) = r.get("header") else {
            continue;
        };
        let obj = fem_pxf::shm::decode(header, &resolver).map_err(|e| {
            ErrorObject::new(codes::HOST_PORT_TYPE, format!("output {port}: {e}"))
                .with_module(module.as_str())
                .with_detail("port", port.clone())
        })?;
        v.push((port.clone(), obj));
    }
    Ok(v)
}

// ---------------------------------------------------------- Ctrl-C

/// The user's Ctrl-C count, shared with whoever counts it
/// (`HostConfig::cancel`).
pub(crate) type CtrlC = Option<Arc<AtomicU8>>;

/// The first Ctrl-C lets the step finish; the second one stops the running
/// call (D-092).
pub(crate) fn interrupted(ctrl_c: &CtrlC) -> bool {
    ctrl_c
        .as_ref()
        .is_some_and(|c| c.load(Ordering::Relaxed) >= 2)
}

/// The error of a call that the user stopped.
pub(crate) fn interrupted_error(module: &ModuleId, method: &str) -> ErrorObject {
    ErrorObject::new(
        codes::RUNTIME_CANCELLED,
        format!("the user stopped the run during {method}"),
    )
    .with_module(module.as_str())
}

/// Drives `fut` to its end, or gives `None` when the user stops the run
/// first; `fut` is dropped then.
async fn unless_interrupted<F: std::future::Future>(ctrl_c: &CtrlC, fut: F) -> Option<F::Output> {
    // A signal handler only sets the count, so somebody has to look.
    const LOOK: Duration = Duration::from_millis(50);
    if ctrl_c.is_none() {
        return Some(fut.await);
    }
    let mut fut = std::pin::pin!(fut);
    loop {
        if let Ok(v) = tokio::time::timeout(LOOK, &mut fut).await {
            return Some(v);
        }
        if interrupted(ctrl_c) {
            return None;
        }
    }
}

// ---------------------------------------------------------------- T1

/// A T1 module: one process, one socket, one call at a time (D-087).
#[derive(Debug)]
pub struct T1Handle {
    module: ModuleId,
    rt: Arc<Runtime>,
    proc: std::sync::Mutex<Option<ModuleProcess>>,
    cancel_grace: Duration,
    ctrl_c: CtrlC,
}

struct T1Bridge<'a> {
    cb: &'a mut dyn Callbacks,
}

impl Handler for T1Bridge<'_> {
    fn request(&mut self, method: &str, params: Value) -> Reply {
        let r = self.cb.request(method, params, Tier::T1);
        Reply {
            result: r.result.map_err(|e| rpc_error(&e)),
            share: r.share,
        }
    }
    fn notification(&mut self, _module: &ModuleId, method: &str, params: Value) {
        self.cb.notification(method, params);
    }
}

impl T1Handle {
    /// Starts the process.
    pub fn spawn(
        rt: Arc<Runtime>,
        module: ModuleId,
        command: Vec<String>,
        cwd: PathBuf,
        threads: u32,
        env: Vec<(String, String)>,
        cancel_grace: Duration,
    ) -> Result<T1Handle, ErrorObject> {
        std::fs::create_dir_all(&cwd).map_err(|e| {
            ErrorObject::new(codes::TRANSPORT_SPAWN, format!("{}: {e}", cwd.display()))
        })?;
        let spec = SpawnSpec {
            module: module.clone(),
            command,
            cwd,
            env,
            threads,
        };
        let p = block_on_io(rt.io(), ModuleProcess::spawn(spec))
            .map_err(|e| transport_error(&module, &e))?;
        Ok(T1Handle {
            module,
            rt,
            proc: std::sync::Mutex::new(Some(p)),
            cancel_grace,
            ctrl_c: None,
        })
    }

    /// Lets the user's Ctrl-C reach running calls (`HostConfig::cancel`).
    pub fn with_cancel(mut self, ctrl_c: Option<Arc<AtomicU8>>) -> T1Handle {
        self.ctrl_c = ctrl_c;
        self
    }

    /// The OS process id, while it runs.
    pub fn pid(&self) -> Option<u32> {
        let g = self.proc.try_lock().ok()?;
        g.as_ref().and_then(|p| p.pid())
    }
}

struct ThreadWaker {
    thread: std::thread::Thread,
    woken: std::sync::atomic::AtomicBool,
}

impl std::task::Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.woken.store(true, std::sync::atomic::Ordering::Release);
        self.thread.unpark();
    }
}

/// Drives a future on the calling thread, with the I/O runtime's reactor
/// and timers (D-053). The module's callbacks therefore run on the thread
/// that made the call (the scheduler thread for fem-exec), and a callback
/// may itself call another module: each level blocks its own thread, so
/// nesting works (D-098). The I/O threads keep polling sockets meanwhile.
pub(crate) fn block_on_io<F: std::future::Future>(io: &IoHandle, fut: F) -> F::Output {
    use std::sync::atomic::Ordering;
    let _enter = io.tokio().enter();
    let w = Arc::new(ThreadWaker {
        thread: std::thread::current(),
        woken: std::sync::atomic::AtomicBool::new(false),
    });
    let waker = std::task::Waker::from(w.clone());
    let mut cx = std::task::Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut);
    loop {
        if let std::task::Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        // A wake for this level sets its own flag, so a wake consumed by a
        // nested level is never lost.
        while !w.woken.swap(false, Ordering::AcqRel) {
            std::thread::park();
        }
    }
}

impl ModuleHandle for T1Handle {
    fn tier(&self) -> Tier {
        Tier::T1
    }

    fn request(&self, req: Request<'_>, cb: &mut dyn Callbacks) -> Result<Response, ErrorObject> {
        let mut params = req.params;
        port_params(&mut params, req.inputs, req.outputs, shm_objref)?;
        let mut share: Vec<Segment> = Vec::new();
        for (_, obj) in req.inputs {
            for s in fem_pxf::shm::segments(obj) {
                if !share.iter().any(|x| x.id() == s.id()) {
                    share.push(s);
                }
            }
        }
        let mut guard = self.proc.try_lock().map_err(|_| {
            ErrorObject::new(
                codes::HOST_SERVICE_FAILED,
                format!("module {} is busy: one call at a time", self.module),
            )
            .with_module(self.module.as_str())
        })?;
        let module = &self.module;
        let grace = self.cancel_grace;
        let (result, alive) = block_on_io(self.rt.io(), async {
            let Some(p) = guard.as_mut() else {
                return (
                    Err(ErrorObject::new(
                        codes::TRANSPORT_CLOSED,
                        format!("module {module} is not running"),
                    )
                    .with_module(module.as_str())),
                    false,
                );
            };
            // Counts the peak from here (`/proc/<pid>/clear_refs`, Linux);
            // elsewhere there is none.
            if let Some(pid) = p.pid() {
                let _ = std::fs::write(format!("/proc/{pid}/clear_refs"), "5");
            }
            let mut bridge = T1Bridge { cb: &mut *cb };
            let params = Value::Object(params);
            let call = p.call_with(&share, req.method, params, req.deadline, &mut bridge);
            let stopped = match unless_interrupted(&self.ctrl_c, call).await {
                Some(Ok(Ok(v))) => return (Ok(v), true),
                Some(Ok(Err(e))) => return (Err(module_error(module, &e)), true),
                Some(Err(e @ TransportError::Timeout { .. })) => transport_error(module, &e),
                // Nothing went wrong with the process: a segment that cannot
                // be shared, a message that is too large.
                Some(Err(
                    e @ (TransportError::FdPass(_) | TransportError::FrameTooLarge { .. }),
                )) if !p.is_waiting() => {
                    return (Err(transport_error(module, &e)), true);
                }
                Some(Err(e)) => return (Err(transport_error(module, &e)), false),
                None => interrupted_error(module, req.method),
            };
            let alive = p.cancel_pending(grace, &mut bridge).await.unwrap_or(false);
            if !alive {
                p.kill().await;
            }
            (Err(stopped), alive)
        });
        if !alive {
            if let Some(mut p) = guard.take() {
                block_on_io(self.rt.io(), p.kill());
            }
            tracing::warn!(target: "host", module = %self.module, "module process ended");
        }
        drop(guard);
        let result = result?;
        let outputs = decode_outputs(&self.module, &result, {
            let mut segs = cb.segments();
            for (_, o) in req.inputs {
                segs.extend(fem_pxf::shm::segments(o));
            }
            segs
        })?;
        Ok(Response { result, outputs })
    }

    fn shutdown(&self, grace: Duration) {
        let p = self.proc.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(p) = p {
            let _ = block_on_io(self.rt.io(), p.shutdown(grace));
        }
    }

    fn peak_memory(&self) -> Option<u64> {
        let p = self.proc.try_lock().ok()?;
        peak_of(&p.as_ref()?.pid()?.to_string())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

// ---------------------------------------------------------------- T0

/// A T0 module: one process run per call, files in a call folder. T0
/// modules cannot call services (there is no channel back); state between
/// calls lives in `FEM_STATE_DIR`.
#[derive(Debug)]
pub struct T0Handle {
    module: ModuleId,
    rt: Arc<Runtime>,
    command: Vec<String>,
    calls_dir: PathBuf,
    state_dir: PathBuf,
    env: Vec<(String, String)>,
    alloc: Arc<Allocator>,
    counter: std::sync::atomic::AtomicU64,
    ctrl_c: CtrlC,
}

impl T0Handle {
    /// A handle; nothing starts until the first call.
    pub fn new(
        rt: Arc<Runtime>,
        module: ModuleId,
        command: Vec<String>,
        calls_dir: PathBuf,
        env: Vec<(String, String)>,
        alloc: Arc<Allocator>,
    ) -> T0Handle {
        let state_dir = calls_dir.join(format!("{module}.state"));
        T0Handle {
            module,
            rt,
            command,
            calls_dir,
            state_dir,
            env,
            alloc,
            counter: std::sync::atomic::AtomicU64::new(0),
            ctrl_c: None,
        }
    }

    /// Copies what the module keeps between calls to `dir`, or back from
    /// it; `configure.json` belongs to the run. Tells whether there was
    /// anything.
    pub(crate) fn copy_state(&self, dir: &Path, back: bool) -> std::io::Result<bool> {
        let (from, to) = match back {
            true => (dir, self.state_dir.as_path()),
            false => (self.state_dir.as_path(), dir),
        };
        let mut any = false;
        let mut open = vec![PathBuf::new()];
        while let Some(sub) = open.pop() {
            let Ok(list) = std::fs::read_dir(from.join(&sub)) else {
                continue;
            };
            for e in list {
                let e = e?;
                let path = sub.join(e.file_name());
                if e.file_type()?.is_dir() {
                    open.push(path);
                } else if path != Path::new("configure.json") {
                    let to = to.join(&path);
                    std::fs::create_dir_all(to.parent().unwrap_or(&to))?;
                    std::fs::copy(e.path(), to)?;
                    any = true;
                }
            }
        }
        Ok(any)
    }

    /// Lets the user's Ctrl-C end running calls (`HostConfig::cancel`).
    pub fn with_cancel(mut self, ctrl_c: Option<Arc<AtomicU8>>) -> T0Handle {
        self.ctrl_c = ctrl_c;
        self
    }
}

impl ModuleHandle for T0Handle {
    fn tier(&self) -> Tier {
        Tier::T0
    }

    fn request(&self, req: Request<'_>, _cb: &mut dyn Callbacks) -> Result<Response, ErrorObject> {
        // The handshake, configure and shutdown happen without a process: a
        // T0 module is started once per run call (spec, lifecycle).
        match req.method {
            "initialize" => {
                return Ok(Response {
                    result: json!({"module": self.module.as_str(), "transport": "file"}),
                    outputs: vec![],
                });
            }
            "configure" => {
                std::fs::create_dir_all(&self.state_dir)
                    .map_err(|e| ErrorObject::new(codes::TRANSPORT_T0_FAILED, e.to_string()))?;
                let p = self.state_dir.join("configure.json");
                std::fs::write(&p, serde_json::to_vec_pretty(&req.params).expect("json"))
                    .map_err(|e| ErrorObject::new(codes::TRANSPORT_T0_FAILED, e.to_string()))?;
                return Ok(Response::default());
            }
            "shutdown" => return Ok(Response::default()),
            _ => {}
        }
        let n = self
            .counter
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = self.calls_dir.join(format!("{}-{n}", self.module));
        std::fs::create_dir_all(&self.state_dir)
            .map_err(|e| ErrorObject::new(codes::TRANSPORT_T0_FAILED, e.to_string()))?;
        let mut params = req.params;
        params.insert("method".into(), json!(req.method));
        let mut env = self.env.clone();
        env.push(("FEM_STATE_DIR".into(), self.state_dir.display().to_string()));
        // A module may leave out optional ports; JSON values (`scalars`, a step
        // result) come in response.json.
        let (mut outputs, mut optional) = (Vec::new(), Vec::new());
        for (port, ty) in req.outputs {
            let t = fem_schema::iface::PortType::parse(ty);
            let object = t
                .alternatives
                .iter()
                .any(|(n, _)| fem_pxf::spec_for(&format!("{n}/1.0")).is_some());
            match object && !t.optional && !ty.contains("[]") {
                true => outputs.push(port.clone()),
                false if object => optional.push(port.clone()),
                false => {}
            }
        }
        let call = T0Call {
            module: self.module.clone(),
            command: self.command.clone(),
            dir,
            params: Value::Object(params),
            inputs: req.inputs.to_vec(),
            outputs,
            optional,
            env,
        };
        // Dropping the call ends its process: there is no way to ask it.
        let run = async {
            let run = fem_transport::t0::run(&call, &self.alloc);
            match req.deadline {
                None => run.await,
                Some(d) => match tokio::time::timeout(d, run).await {
                    Ok(r) => r,
                    Err(_) => Err(TransportError::Timeout {
                        module: self.module.clone(),
                        after_s: d.as_secs_f64(),
                    }),
                },
            }
        };
        let run = unless_interrupted(&self.ctrl_c, run);
        let out = block_on_io(self.rt.io(), run)
            .ok_or_else(|| interrupted_error(&self.module, req.method))?
            .map_err(|e| transport_error(&self.module, &e))?;
        let result = out.response.unwrap_or_else(|| json!({}));
        Ok(Response {
            result,
            outputs: out.outputs,
        })
    }

    fn shutdown(&self, _grace: Duration) {}

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// `port`, then `port[1]`, `port[2]`, ...: the objects of a list port.
pub fn list_item(port: &str, k: usize) -> String {
    match k {
        0 => port.into(),
        _ => format!("{port}[{k}]"),
    }
}
