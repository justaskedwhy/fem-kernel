//! T1: one module process, its control socket and its logs (D-081).
//!
//! All functions are async and run on fem-runtime's I/O threads (D-053),
//! e.g. through `IoHandle::spawn`; compute threads never wait on a module.

use std::collections::{BTreeMap, VecDeque};
use std::os::fd::AsRawFd;
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use fem_ids::{ModuleId, SegmentId};
use fem_shm::{Segment, WeakSegment};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader, Interest};
use tokio::net::UnixStream;
use tokio::process::{Child, Command};
use tokio::task::JoinHandle;

use crate::fdpass;
use crate::frame::{self, MAX_FRAME};
use crate::message::{Id, Message, RpcError};
use crate::{Result, TransportError};

/// Lines of stderr kept for `transport.closed`.
pub const STDERR_TAIL: usize = 20;

/// How to start a module process (from its manifest's `[[entry.driver]]`).
#[derive(Clone, Debug)]
pub struct SpawnSpec {
    /// The module.
    pub module: ModuleId,
    /// Program and arguments.
    pub command: Vec<String>,
    /// Working folder: the module's call folder in the run folder (D-061).
    pub cwd: PathBuf,
    /// Extra environment.
    pub env: Vec<(String, String)>,
    /// Cores granted (D-052), given to the module as `FEM_THREADS`.
    pub threads: u32,
}

/// What the module sends while a call is open: its own requests (service
/// calls, `core.alloc`, leases) and notifications (`log`, `progress`).
/// fem-host implements it; fem-transport never interprets method names.
pub trait Handler: Send {
    /// Answers one request from the module.
    fn request(&mut self, method: &str, params: Value) -> Reply;

    /// Takes one notification. The default writes `log` and `progress` to
    /// the run log.
    fn notification(&mut self, module: &ModuleId, method: &str, params: Value) {
        match method {
            "log" => {
                let text = params
                    .get("message")
                    .and_then(|m| m.as_str())
                    .unwrap_or_default();
                tracing::info!(target: "module", module = %module, "{text}");
            }
            "progress" => tracing::debug!(target: "module", module = %module, progress = %params),
            _ => {
                tracing::debug!(target: "module", module = %module, method, "notification ignored")
            }
        }
    }
}

/// The answer to a module's request: the result, and segments to share
/// before it (for example the output buffer `core.alloc` just made).
#[derive(Debug)]
pub struct Reply {
    /// Result or error.
    pub result: std::result::Result<Value, RpcError>,
    /// Shared before the response is sent (each at most once per process).
    pub share: Vec<Segment>,
}

impl Reply {
    /// A plain result.
    pub fn ok(v: Value) -> Reply {
        Reply {
            result: Ok(v),
            share: Vec::new(),
        }
    }

    /// An error.
    pub fn err(e: RpcError) -> Reply {
        Reply {
            result: Err(e),
            share: Vec::new(),
        }
    }
}

/// A handler that offers no services: every request gets "method not
/// found".
#[derive(Debug, Default)]
pub struct NoServices;

impl Handler for NoServices {
    fn request(&mut self, method: &str, _params: Value) -> Reply {
        Reply::err(RpcError::method_not_found(method))
    }
}

/// One running T1 module process.
#[derive(Debug)]
pub struct ModuleProcess {
    module: ModuleId,
    child: Child,
    sock: UnixStream,
    max_frame: usize,
    next_id: u64,
    pending: Option<u64>,
    shared: BTreeMap<SegmentId, (String, WeakSegment)>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    logs: Vec<JoinHandle<()>>,
}

fn capture<R: AsyncRead + Unpin + Send + 'static>(
    module: ModuleId,
    stream: &'static str,
    r: R,
    tail: Option<Arc<Mutex<VecDeque<String>>>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut lines = BufReader::new(r).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            log_line(&module, stream, &line);
            if let Some(t) = &tail {
                let mut t = t.lock().unwrap_or_else(|p| p.into_inner());
                if t.len() == STDERR_TAIL {
                    t.pop_front();
                }
                t.push_back(line);
            }
        }
    })
}

/// Writes a line of a module's output to the run log. The SDKs write one JSON
/// object per record (level, message, logger, call) to stderr; anything else is
/// an info line (D-049, D-081).
fn log_line(module: &ModuleId, stream: &'static str, line: &str) {
    let record = (stream == "stderr" && line.starts_with('{'))
        .then(|| serde_json::from_str::<Value>(line).ok())
        .flatten();
    let field = |k: &str| record.as_ref()?.get(k)?.as_str();
    let (Some(level), Some(text)) = (field("level"), field("message")) else {
        tracing::info!(target: "module", module = %module, stream, "{line}");
        return;
    };
    let logger = field("logger").unwrap_or_default();
    match level {
        "error" => tracing::error!(target: "module", module = %module, logger, "{text}"),
        "warn" => tracing::warn!(target: "module", module = %module, logger, "{text}"),
        "debug" => tracing::debug!(target: "module", module = %module, logger, "{text}"),
        "trace" => tracing::trace!(target: "module", module = %module, logger, "{text}"),
        _ => tracing::info!(target: "module", module = %module, logger, "{text}"),
    }
}

impl ModuleProcess {
    /// Starts the process with its control socket at descriptor 3
    /// (`FEM_SOCKET_FD=3`). stdout and stderr go to the run log (L-31).
    pub async fn spawn(spec: SpawnSpec) -> Result<ModuleProcess> {
        let spawn_err = |msg: String| TransportError::Spawn {
            module: spec.module.clone(),
            command: spec.command.clone(),
            msg,
        };
        let (program, args) = spec
            .command
            .split_first()
            .ok_or_else(|| spawn_err("empty command".into()))?;
        let (ours, theirs) =
            std::os::unix::net::UnixStream::pair().map_err(|e| spawn_err(e.to_string()))?;
        ours.set_nonblocking(true)
            .map_err(|e| spawn_err(e.to_string()))?;
        let sock = UnixStream::from_std(ours).map_err(|e| spawn_err(e.to_string()))?;
        let mut cmd = Command::new(program);
        cmd.args(args)
            .current_dir(&spec.cwd)
            .envs(spec.env.iter().map(|(k, v)| (k, v)))
            .env("FEM_SOCKET_FD", fdpass::MODULE_SOCKET_FD.to_string())
            .env("FEM_THREADS", spec.threads.to_string())
            .env("FEM_MODULE_ID", spec.module.as_str())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        fdpass::set_pre_exec(&mut cmd, theirs.as_raw_fd());
        let mut child = cmd.spawn().map_err(|e| spawn_err(e.to_string()))?;
        drop(theirs);
        let tail = Arc::new(Mutex::new(VecDeque::new()));
        let mut logs = Vec::new();
        if let Some(out) = child.stdout.take() {
            logs.push(capture(spec.module.clone(), "stdout", out, None));
        }
        if let Some(err) = child.stderr.take() {
            logs.push(capture(
                spec.module.clone(),
                "stderr",
                err,
                Some(tail.clone()),
            ));
        }
        tracing::info!(target: "transport", module = %spec.module, pid = child.id(), "module started");
        Ok(ModuleProcess {
            module: spec.module,
            child,
            sock,
            max_frame: MAX_FRAME,
            next_id: 1,
            pending: None,
            shared: BTreeMap::new(),
            stderr_tail: tail,
            logs,
        })
    }

    /// The module.
    pub fn module(&self) -> &ModuleId {
        &self.module
    }

    /// The OS process id, while it runs.
    pub fn pid(&self) -> Option<u32> {
        self.child.id()
    }

    /// Segments shared with this process and not yet closed.
    pub fn shared_count(&self) -> usize {
        self.shared.len()
    }

    /// The version handshake: sends `initialize` with the kernel's offer
    /// and returns the module's choice (spec, "Versioning").
    pub async fn initialize(
        &mut self,
        offer: Value,
    ) -> Result<std::result::Result<Value, RpcError>> {
        self.call("initialize", offer, None, &mut NoServices).await
    }

    /// Sends a request and waits for its response, answering the module's
    /// own requests and passing its notifications to `handler` meanwhile.
    /// A module error comes back as `Ok(Err(..))`; transport failures as
    /// `Err`. `deadline` is optional: there is no default timeout (D-081).
    pub async fn call(
        &mut self,
        method: &str,
        params: Value,
        deadline: Option<Duration>,
        handler: &mut dyn Handler,
    ) -> Result<std::result::Result<Value, RpcError>> {
        self.close_unused().await?;
        let id = self.next_id;
        self.next_id += 1;
        // Before sending, so that a caller who gives up can still cancel it.
        self.pending = Some(id);
        self.send(&Message::request(id, method, params)).await?;
        let wait = self.wait_response(Id::Num(id), handler);
        let out = match deadline {
            None => wait.await,
            Some(d) => match tokio::time::timeout(d, wait).await {
                Ok(r) => r,
                Err(_) => {
                    return Err(TransportError::Timeout {
                        module: self.module.clone(),
                        after_s: d.as_secs_f64(),
                    });
                }
            },
        };
        self.pending = None;
        out
    }

    /// After a call's deadline passed, or after its future was dropped: sends `$/cancel` for it and waits up
    /// to `grace` for the module's answer (D-098, default 2 s). `Ok(true)`
    /// when it answered in time, so the process can be used again;
    /// `Ok(false)` when it did not, and the caller should kill it.
    pub async fn cancel_pending(
        &mut self,
        grace: Duration,
        handler: &mut dyn Handler,
    ) -> Result<bool> {
        let Some(id) = self.pending else {
            return Ok(true);
        };
        self.notify("$/cancel", json!({ "id": id })).await?;
        let wait = self.wait_response(Id::Num(id), handler);
        match tokio::time::timeout(grace, wait).await {
            Ok(Ok(_)) => {
                self.pending = None;
                Ok(true)
            }
            Ok(Err(e)) => Err(e),
            Err(_) => Ok(false),
        }
    }

    async fn wait_response(
        &mut self,
        id: Id,
        handler: &mut dyn Handler,
    ) -> Result<std::result::Result<Value, RpcError>> {
        loop {
            let msg = self.recv().await?;
            match msg {
                Message::Response { id: rid, result } if rid == id => return Ok(result),
                Message::Response { id: rid, .. } => {
                    tracing::warn!(target: "transport", module = %self.module, ?rid, "response to an unknown request ignored");
                }
                Message::Notification { method, params } => {
                    handler.notification(&self.module, &method, params);
                }
                Message::Request {
                    id: rid,
                    method,
                    params,
                } => {
                    let reply = handler.request(&method, params);
                    self.close_unused().await?;
                    for seg in &reply.share {
                        self.share(seg).await?;
                    }
                    self.send(&Message::Response {
                        id: rid,
                        result: reply.result,
                    })
                    .await?;
                }
            }
        }
    }

    /// Sends a notification (e.g. `$/cancel`).
    pub async fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        self.send(&Message::notification(method, params)).await
    }

    /// Shares a segment: sends `$/segment_open` with its descriptor attached
    /// (SCM_RIGHTS). Each segment is sent at most once per process.
    pub async fn share(&mut self, seg: &Segment) -> Result<()> {
        if self.shared.contains_key(&seg.id()) {
            return Ok(());
        }
        let fd = seg.share_fd().ok_or_else(|| {
            TransportError::FdPass(format!(
                "segment {} is not shared memory (backing {:?})",
                seg.id(),
                seg.backing()
            ))
        })?;
        let name = fem_pxf::shm::segment_name(seg);
        let msg = Message::notification(
            "$/segment_open",
            json!({"name": name, "len": seg.len(), "sealed": seg.is_sealed()}),
        );
        let bytes = frame::encode(&msg.to_bytes(), self.max_frame)?;
        let sent = self
            .sock
            .async_io(Interest::WRITABLE, || {
                fdpass::send_with_fd(std::os::fd::AsFd::as_fd(&self.sock), &bytes, fd)
            })
            .await
            .map_err(|e| self.io_failure(e))?;
        if sent < bytes.len() && !frame::write(&mut self.sock, &bytes[sent..]).await {
            return Err(self.closed().await);
        }
        self.shared.insert(seg.id(), (name, seg.downgrade()));
        Ok(())
    }

    /// Tells the module to unmap a segment (`$/segment_closed`).
    pub async fn close_segment(&mut self, id: SegmentId) -> Result<()> {
        if let Some((name, _)) = self.shared.remove(&id) {
            self.notify("$/segment_closed", json!({ "name": name }))
                .await?;
        }
        Ok(())
    }

    /// Closes every shared segment the kernel no longer has. A module keeps
    /// its own mapping of the memory, so without this the memory of old time
    /// steps would stay in use as long as the process runs.
    pub async fn close_unused(&mut self) -> Result<()> {
        let gone: Vec<SegmentId> = self
            .shared
            .iter()
            .filter(|(_, (_, seg))| !seg.is_alive())
            .map(|(id, _)| *id)
            .collect();
        for id in gone {
            self.close_segment(id).await?;
        }
        Ok(())
    }

    /// Polite stop: `shutdown`, then wait up to `grace` for the reply and
    /// the exit, then kill. Returns the exit code if there was one.
    pub async fn shutdown(mut self, grace: Duration) -> Result<Option<i32>> {
        let polite = self
            .call("shutdown", json!({}), Some(grace), &mut NoServices)
            .await;
        if let Err(e) = &polite {
            tracing::warn!(target: "transport", module = %self.module, "shutdown: {e}");
        }
        let status = match tokio::time::timeout(grace, self.child.wait()).await {
            Ok(Ok(s)) => Some(s),
            _ => {
                tracing::warn!(target: "transport", module = %self.module, "did not exit in time; killing");
                let _ = self.child.kill().await;
                self.child.wait().await.ok()
            }
        };
        self.join_logs().await;
        Ok(status.and_then(|s| s.code()))
    }

    /// Kills the process at once (crash handling, kernel exit).
    pub async fn kill(&mut self) {
        let _ = self.child.kill().await;
    }

    async fn send(&mut self, msg: &Message) -> Result<()> {
        let bytes = frame::encode(&msg.to_bytes(), self.max_frame)?;
        if !frame::write(&mut self.sock, &bytes).await {
            return Err(self.closed().await);
        }
        Ok(())
    }

    async fn recv(&mut self) -> Result<Message> {
        match frame::read(&mut self.sock, self.max_frame).await? {
            Some(body) => Message::from_slice(&body),
            None => Err(self.closed().await),
        }
    }

    fn io_failure(&self, e: std::io::Error) -> TransportError {
        TransportError::FdPass(format!("module {}: {e}", self.module))
    }

    async fn join_logs(&mut self) {
        for h in self.logs.drain(..) {
            let _ = tokio::time::timeout(Duration::from_secs(2), h).await;
        }
    }

    /// The process is gone (socket closed): collect its exit status and the
    /// end of its stderr. A dead module is noticed at once, not after a
    /// timeout.
    async fn closed(&mut self) -> TransportError {
        let status = match tokio::time::timeout(Duration::from_secs(5), self.child.wait()).await {
            Ok(Ok(s)) => Some(s),
            _ => {
                let _ = self.child.kill().await;
                self.child.wait().await.ok()
            }
        };
        self.join_logs().await;
        let stderr = self
            .stderr_tail
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .cloned()
            .collect();
        TransportError::Closed {
            module: self.module.clone(),
            code: status.and_then(|s| s.code()),
            signal: status.and_then(|s| s.signal()),
            stderr,
        }
    }
}
