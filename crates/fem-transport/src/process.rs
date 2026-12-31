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
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt, Interest};
use tokio::net::UnixStream;
use tokio::process::{Child, Command};
use tokio::task::JoinHandle;

use crate::fdpass;
use crate::frame::{self, MAX_FRAME};
use crate::group::Group;
use crate::message::{Id, Message, RpcError};
use crate::{Result, TransportError};

/// Lines of stderr kept for `transport.closed`.
pub const STDERR_TAIL: usize = 20;

/// Longer lines of a module's output are cut here: a progress bar may never
/// end its line.
pub const MAX_LINE: usize = 64 << 10;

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
    group: Group,
    sock: UnixStream,
    /// Bytes that are to be sent, and bytes that came. A call may be given up
    /// at any point, in the middle of a frame too: what is left of it then
    /// stays here, and the next message goes on from there.
    outbox: VecDeque<u8>,
    inbox: Vec<u8>,
    max_frame: usize,
    next_id: u64,
    pending: Option<u64>,
    shared: BTreeMap<SegmentId, (String, WeakSegment)>,
    stderr_tail: Tail,
    logs: Vec<JoinHandle<()>>,
}

/// The last lines of a module's stderr.
pub(crate) type Tail = Arc<Mutex<VecDeque<String>>>;

/// Cuts a stream of bytes into lines. What is not UTF-8 is replaced, and a
/// line ends at [`MAX_LINE`]; the rest of it is left out.
#[derive(Default)]
struct Lines {
    line: Vec<u8>,
    cut: bool,
}

impl Lines {
    fn take(&mut self, bytes: &[u8], say: &mut dyn FnMut(String)) {
        for piece in bytes.split_inclusive(|b| *b == b'\n') {
            let (text, ends) = match piece.strip_suffix(b"\n") {
                Some(t) => (t, true),
                None => (piece, false),
            };
            if !self.cut {
                let room = MAX_LINE - self.line.len();
                self.line.extend_from_slice(&text[..text.len().min(room)]);
                if text.len() > room {
                    self.say(" [the rest of this line was left out]", say);
                    self.cut = true;
                }
            }
            if ends && !std::mem::take(&mut self.cut) {
                self.say("", say);
            }
        }
    }

    fn end(&mut self, say: &mut dyn FnMut(String)) {
        if !self.line.is_empty() {
            self.say("", say);
        }
    }

    fn say(&mut self, more: &str, say: &mut dyn FnMut(String)) {
        let line = std::mem::take(&mut self.line);
        let line = line.strip_suffix(b"\r").unwrap_or(&line);
        say(String::from_utf8_lossy(line).into_owned() + more);
    }
}

/// Reads one output of a module to its end, into the run log.
pub(crate) fn capture<R: AsyncRead + Unpin + Send + 'static>(
    module: ModuleId,
    stream: &'static str,
    mut r: R,
    tail: Option<Tail>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut say = |line: String| {
            log_line(&module, stream, &line);
            if let Some(t) = &tail {
                let mut t = t.lock().unwrap_or_else(|p| p.into_inner());
                if t.len() == STDERR_TAIL {
                    t.pop_front();
                }
                t.push_back(line);
            }
        };
        let mut lines = Lines::default();
        let mut buf = vec![0u8; 8 << 10];
        while let Ok(n @ 1..) = r.read(&mut buf).await {
            lines.take(&buf[..n], &mut say);
        }
        lines.end(&mut say);
    })
}

/// Waits for the logs to have everything, not for ever: a process that left
/// the group may hold the other end.
pub(crate) async fn join_logs(logs: &mut Vec<JoinHandle<()>>) {
    for h in logs.drain(..) {
        let _ = tokio::time::timeout(Duration::from_secs(2), h).await;
    }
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
            .kill_on_drop(true)
            .process_group(0);
        fdpass::set_pre_exec(&mut cmd, theirs.as_raw_fd());
        let mut child = cmd.spawn().map_err(|e| spawn_err(e.to_string()))?;
        let group = Group::of(child.id());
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
            group,
            sock,
            outbox: VecDeque::new(),
            inbox: Vec::new(),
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

    /// Whether a request was sent whose answer has not come.
    pub fn is_waiting(&self) -> bool {
        self.pending.is_some()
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
    /// It counts from the start of sending: a module that is busy does not
    /// read, and a large request then waits for it.
    pub async fn call(
        &mut self,
        method: &str,
        params: Value,
        deadline: Option<Duration>,
        handler: &mut dyn Handler,
    ) -> Result<std::result::Result<Value, RpcError>> {
        self.call_with(&[], method, params, deadline, handler).await
    }

    /// [`ModuleProcess::call`] that shares the segments of the request first,
    /// within the deadline too.
    pub async fn call_with(
        &mut self,
        share: &[Segment],
        method: &str,
        params: Value,
        deadline: Option<Duration>,
        handler: &mut dyn Handler,
    ) -> Result<std::result::Result<Value, RpcError>> {
        let work = self.exchange(share, method, params, handler);
        match deadline {
            None => work.await,
            Some(d) => match tokio::time::timeout(d, work).await {
                Ok(r) => r,
                Err(_) => Err(TransportError::Timeout {
                    module: self.module.clone(),
                    after_s: d.as_secs_f64(),
                }),
            },
        }
    }

    async fn exchange(
        &mut self,
        share: &[Segment],
        method: &str,
        params: Value,
        handler: &mut dyn Handler,
    ) -> Result<std::result::Result<Value, RpcError>> {
        self.close_unused().await?;
        for seg in share {
            self.share(seg).await?;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.queue(&Message::request(id, method, params))?;
        // From here on a caller who gives up has something to cancel.
        self.pending = Some(id);
        self.flush().await?;
        let out = self.wait_response(Id::Num(id), handler).await;
        self.pending = None;
        out
    }

    /// After a call's deadline passed, or after its future was dropped: sends
    /// `$/cancel` for it and waits up to `grace` in all, for the module to
    /// read it and to answer (D-098, default 2 s). `Ok(true)`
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
        let ask = async {
            self.notify("$/cancel", json!({ "id": id })).await?;
            self.wait_response(Id::Num(id), handler).await
        };
        match tokio::time::timeout(grace, ask).await {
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
        // The descriptor goes with the first byte of its message, so nothing
        // may wait before it.
        self.flush().await?;
        let sent = self
            .sock
            .async_io(Interest::WRITABLE, || {
                fdpass::send_with_fd(std::os::fd::AsFd::as_fd(&self.sock), &bytes, fd)
            })
            .await
            .map_err(|e| self.io_failure(e))?;
        self.outbox.extend(&bytes[sent..]);
        self.shared.insert(seg.id(), (name, seg.downgrade()));
        self.flush().await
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
    /// the exit, then kill. What the module started and left running ends
    /// too. Returns the exit code if there was one.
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
                self.group.end();
                let _ = self.child.kill().await;
                self.child.wait().await.ok()
            }
        };
        self.group.end();
        join_logs(&mut self.logs).await;
        Ok(status.and_then(|s| s.code()))
    }

    /// Kills the process and what it started at once (crash handling, kernel
    /// exit).
    pub async fn kill(&mut self) {
        self.group.end();
        let _ = self.child.kill().await;
    }

    async fn send(&mut self, msg: &Message) -> Result<()> {
        self.queue(msg)?;
        self.flush().await
    }

    fn queue(&mut self, msg: &Message) -> Result<()> {
        let bytes = frame::encode(&msg.to_bytes(), self.max_frame)?;
        self.outbox.extend(bytes);
        Ok(())
    }

    /// Sends what is in the outbox. May be given up at any time.
    async fn flush(&mut self) -> Result<()> {
        while !self.outbox.is_empty() {
            let (next, _) = self.outbox.as_slices();
            match self.sock.write(next).await {
                Ok(n @ 1..) => drop(self.outbox.drain(..n)),
                _ => return Err(self.closed().await),
            }
        }
        // The largest message is not kept room for.
        self.outbox.shrink_to(64 << 10);
        Ok(())
    }

    /// The next message. May be given up at any time.
    async fn recv(&mut self) -> Result<Message> {
        loop {
            if let Some(body) = frame::split(&mut self.inbox, self.max_frame)? {
                return Message::from_slice(&body);
            }
            self.inbox.reserve(64 << 10);
            match self.sock.read_buf(&mut self.inbox).await {
                Ok(1..) => {}
                _ => return Err(self.closed().await),
            }
        }
    }

    fn io_failure(&self, e: std::io::Error) -> TransportError {
        TransportError::FdPass(format!("module {}: {e}", self.module))
    }

    /// The process is gone (socket closed): collect its exit status and the
    /// end of its stderr. A dead module is noticed at once, not after a
    /// timeout.
    async fn closed(&mut self) -> TransportError {
        let status = match tokio::time::timeout(Duration::from_secs(5), self.child.wait()).await {
            Ok(Ok(s)) => Some(s),
            _ => {
                self.group.end();
                let _ = self.child.kill().await;
                self.child.wait().await.ok()
            }
        };
        self.group.end();
        join_logs(&mut self.logs).await;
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
