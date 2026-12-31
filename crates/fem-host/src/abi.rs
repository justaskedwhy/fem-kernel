//! T2: a module library loaded into the kernel (D-088), through the C ABI
//! in `include/fem_module.h`. This is the only `unsafe` code of fem-host
//! (D-019): loading the library, calling its table and the callbacks it
//! calls back into. Every crossing from C into Rust runs under
//! `catch_unwind`, so a Rust panic never unwinds into C. A crash inside
//! the library takes the kernel down, as accepted in D-065.

#![allow(unsafe_code)]

use std::cell::UnsafeCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::AtomicU8;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use fem_ids::{ModuleId, codes};
use fem_pxf::PxfObject;
use fem_schema::ErrorObject;
use fem_shm::Segment;
use fem_transport::TransportError;
use serde_json::{Value, json};

use crate::handle::{
    Callbacks, CtrlC, ModuleHandle, Request, Response, Tier, interrupted, interrupted_error,
    port_params, shm_objref, transport_error,
};

/// The ABI version this kernel speaks.
pub const ABI_VERSION: u32 = 2;

/// `sizeof`, as the tables have it.
const fn size<T>() -> u32 {
    size_of::<T>() as u32
}

/// The header, for SDKs and `fem schema`.
pub const HEADER: &str = include_str!("../include/fem_module.h");

/// `fem_buffer`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct FemBuffer {
    /// Segment name.
    pub name: *const c_char,
    /// Start.
    pub ptr: *mut u8,
    /// Bytes.
    pub len: usize,
    /// 0 for inputs.
    pub writable: i32,
}

/// `fem_result`.
#[repr(C)]
#[derive(Debug)]
pub struct FemResult {
    json: *const c_char,
    bufs: *const FemBuffer,
    nbufs: usize,
    owner: *mut c_void,
}

impl FemResult {
    fn empty() -> FemResult {
        FemResult {
            json: std::ptr::null(),
            bufs: std::ptr::null(),
            nbufs: 0,
            owner: std::ptr::null_mut(),
        }
    }
}

type ServiceFn =
    unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char, *mut FemResult) -> i32;
type BatchFn = unsafe extern "C" fn(*mut c_void, *const c_char, *mut FemResult) -> i32;
type AllocFn = unsafe extern "C" fn(*mut c_void, usize, *mut FemBuffer) -> i32;
type LogFn = unsafe extern "C" fn(*mut c_void, i32, *const c_char);
type FreeFn = unsafe extern "C" fn(*mut c_void, *mut FemResult);
type CancelledFn = unsafe extern "C" fn(*mut c_void) -> i32;

/// `fem_host_api`.
#[repr(C)]
#[derive(Debug)]
pub struct FemHostApi {
    abi_version: u32,
    struct_size: u32,
    cx: *mut c_void,
    service: ServiceFn,
    batch: BatchFn,
    alloc: AllocFn,
    log: LogFn,
    free_result: FreeFn,
    is_cancelled: CancelledFn,
}

type CallFn = unsafe extern "C" fn(
    *mut c_void,
    *const FemHostApi,
    *const c_char,
    *const c_char,
    *const FemBuffer,
    usize,
    *mut FemResult,
) -> i32;

/// `fem_module_v1`.
#[repr(C)]
#[derive(Debug)]
struct FemModuleV1 {
    abi_version: u32,
    struct_size: u32,
    state: *mut c_void,
    call: Option<CallFn>,
    free_result: Option<unsafe extern "C" fn(*mut c_void, *mut FemResult)>,
    close: Option<unsafe extern "C" fn(*mut c_void)>,
}

type OpenFn = unsafe extern "C" fn(*mut FemModuleV1) -> i32;

/// What the kernel keeps alive for a result it gave the module.
struct Owned {
    _json: CString,
    _names: Vec<CString>,
    bufs: Vec<FemBuffer>,
    _segments: Vec<Segment>,
}

/// When a call should stop: its deadline, or the user's second Ctrl-C.
struct Stop {
    deadline: Option<Instant>,
    ctrl_c: CtrlC,
}

impl Stop {
    fn timed_out(&self) -> bool {
        self.deadline.is_some_and(|d| Instant::now() >= d)
    }
}

/// What the `cx` pointer points at. `frame` belongs to the thread that runs
/// the call; any thread of the module may read the rest.
struct CallCx<'a> {
    stop: Stop,
    thread: ThreadId,
    /// What another thread asked for first; the call fails for it.
    strays: OnceLock<&'static str>,
    frame: UnsafeCell<Frame<'a>>,
}

/// One module call's callback frame.
struct Frame<'a> {
    cb: &'a mut dyn Callbacks,
    // Boxed so each result keeps its address: the module holds `owner`.
    #[allow(clippy::vec_box)]
    owned: Vec<Box<Owned>>,
    /// Write pointers of segments the module allocated, kept alive here.
    allocated: Vec<(CString, Segment)>,
}

/// A raw buffer for [`T2Handle::call_raw`].
#[derive(Debug)]
pub struct RawBuf<'a> {
    /// Name used in the params.
    pub name: &'a str,
    /// The data, read-only for the module.
    pub data: RawData<'a>,
}

/// Read-only or writable bytes.
#[derive(Debug)]
pub enum RawData<'a> {
    /// The module may only read it.
    Read(&'a [f64]),
    /// The module writes it.
    Write(&'a mut [f64]),
}

/// A loaded T2 library.
pub struct T2Handle {
    module: ModuleId,
    table: Mutex<FemModuleV1>,
    ctrl_c: CtrlC,
    // Keeps the code mapped; dropped last.
    _lib: libloading::Library,
}

impl std::fmt::Debug for T2Handle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("T2Handle")
            .field("module", &self.module)
            .finish()
    }
}

// SAFETY: the module's state pointer is only used under `table`'s mutex,
// one call at a time (D-087); the library itself is plain code.
unsafe impl Send for T2Handle {}
// SAFETY: as above, every use goes through the mutex.
unsafe impl Sync for T2Handle {}

fn err(module: &ModuleId, code: fem_ids::ErrorCode, msg: String) -> ErrorObject {
    ErrorObject::new(code, msg).with_module(module.as_str())
}

impl T2Handle {
    /// Loads `library` and calls its open function `symbol`.
    pub fn load(module: ModuleId, library: &Path, symbol: &str) -> Result<T2Handle, ErrorObject> {
        // SAFETY: loading runs the library's initializers. Modules are
        // trusted once validated (D-011); the folder hash was checked.
        let lib = unsafe { libloading::Library::new(library) }.map_err(|e| {
            err(
                &module,
                codes::HOST_NO_TIER,
                format!("cannot load {}: {e}", library.display()),
            )
        })?;
        let mut table = FemModuleV1 {
            abi_version: ABI_VERSION,
            struct_size: size::<FemModuleV1>(),
            state: std::ptr::null_mut(),
            call: None,
            free_result: None,
            close: None,
        };
        {
            // SAFETY: the symbol has the signature fem_module.h declares.
            let open: libloading::Symbol<'_, OpenFn> = unsafe { lib.get(symbol.as_bytes()) }
                .map_err(|e| err(&module, codes::HOST_NO_TIER, format!("{symbol}: {e}")))?;
            // SAFETY: `table` is a valid, writable fem_module_v1.
            let rc = unsafe { open(&mut table) };
            if rc != 0 {
                return Err(err(
                    &module,
                    codes::HOST_MODULE_ERROR,
                    format!("{symbol} returned {rc}"),
                ));
            }
        }
        if table.abi_version != ABI_VERSION {
            let m = format!(
                "{} was built for version {} of the module ABI, this kernel has version {ABI_VERSION}",
                library.display(),
                table.abi_version
            );
            return Err(err(&module, codes::HOST_ABI_VERSION, m)
                .with_hint("build the module again with the SDK of this kernel"));
        }
        if table.struct_size != size::<FemModuleV1>() {
            let m = format!(
                "{} gives a fem_module_v1 of {} bytes; in version {ABI_VERSION} of the module ABI it has {}",
                library.display(),
                table.struct_size,
                size::<FemModuleV1>()
            );
            return Err(err(&module, codes::HOST_ABI_VERSION, m).with_hint(
                "set struct_size to sizeof(fem_module_v1), with the fem_module.h of this kernel",
            ));
        }
        if table.call.is_none() {
            return Err(err(
                &module,
                codes::HOST_ABI_VERSION,
                "fem_module_v1.call is NULL".into(),
            ));
        }
        Ok(T2Handle {
            module,
            table: Mutex::new(table),
            ctrl_c: None,
            _lib: lib,
        })
    }

    /// Lets the user's Ctrl-C reach running calls (`HostConfig::cancel`).
    pub fn with_cancel(mut self, ctrl_c: Option<Arc<AtomicU8>>) -> T2Handle {
        self.ctrl_c = ctrl_c;
        self
    }

    fn invoke(
        &self,
        method: &str,
        params: &Value,
        bufs: &[FemBuffer],
        deadline: Option<Duration>,
        cb: &mut dyn Callbacks,
    ) -> Result<(Value, Vec<Segment>), ErrorObject> {
        let table = self.table.try_lock().map_err(|_| {
            err(
                &self.module,
                codes::HOST_SERVICE_CYCLE,
                format!("module {} is busy: one call at a time", self.module),
            )
        })?;
        let cx = CallCx {
            stop: Stop {
                deadline: deadline.map(|d| Instant::now() + d),
                ctrl_c: self.ctrl_c.clone(),
            },
            thread: std::thread::current().id(),
            strays: OnceLock::new(),
            frame: UnsafeCell::new(Frame {
                cb,
                owned: Vec::new(),
                allocated: Vec::new(),
            }),
        };
        let api = FemHostApi {
            abi_version: ABI_VERSION,
            struct_size: size::<FemHostApi>(),
            cx: (&raw const cx).cast_mut().cast(),
            service: host_service,
            batch: host_batch,
            alloc: host_alloc,
            log: host_log,
            free_result: host_free,
            is_cancelled: host_is_cancelled,
        };
        let m = CString::new(method).expect("method has no NUL");
        let p = CString::new(params.to_string()).expect("JSON has no NUL");
        let mut out = FemResult::empty();
        let call = table.call.expect("checked at load");
        // SAFETY: every pointer is valid for the call: `api` and `cx`
        // live on this stack frame, `bufs` points at live segments, and the
        // module state is used under the mutex.
        let rc = unsafe {
            call(
                table.state,
                &api,
                m.as_ptr(),
                p.as_ptr(),
                bufs.as_ptr(),
                bufs.len(),
                &mut out,
            )
        };
        let text = if out.json.is_null() {
            String::new()
        } else {
            // SAFETY: the module returns a NUL-terminated string it owns
            // until free_result.
            unsafe { CStr::from_ptr(out.json) }
                .to_string_lossy()
                .into_owned()
        };
        if let Some(free) = table.free_result {
            // SAFETY: hands the module its own result back, once.
            unsafe { free(table.state, &mut out) };
        }
        let CallCx {
            stop,
            strays,
            frame,
            ..
        } = cx;
        if let Some(what) = strays.into_inner() {
            let m = format!(
                "{method} of {} called {what} from a thread of its own; only the thread that the kernel called may ask it for something",
                self.module
            );
            return Err(err(&self.module, codes::HOST_WRONG_THREAD, m).with_hint(
                "let the threads compute, and ask the kernel before they start or after they ended; is_cancelled (check_cancel) is safe from any thread",
            ));
        }
        let segments: Vec<Segment> = frame
            .into_inner()
            .allocated
            .into_iter()
            .map(|(_, s)| s)
            .collect();
        let v: Value = if text.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(&text).map_err(|e| {
                err(
                    &self.module,
                    codes::TRANSPORT_BAD_MESSAGE,
                    format!("result is not JSON: {e}"),
                )
            })?
        };
        if rc != 0 {
            let inner: ErrorObject = serde_json::from_value(v.clone()).unwrap_or_else(|_| {
                ErrorObject::new(codes::HOST_MODULE_ERROR, format!("returned {rc}: {v}"))
            });
            if inner.code.as_str() == codes::RUNTIME_CANCELLED.as_str() {
                // The module did what it was asked to; the error is the reason.
                if let (true, Some(d)) = (stop.timed_out(), deadline) {
                    let e = TransportError::Timeout {
                        module: self.module.clone(),
                        after_s: d.as_secs_f64(),
                    };
                    return Err(transport_error(&self.module, &e));
                }
                if interrupted(&stop.ctrl_c) {
                    return Err(interrupted_error(&self.module, method));
                }
            }
            return Err(ErrorObject::new(
                codes::HOST_MODULE_ERROR,
                format!("module {} failed: {}", self.module, inner.message),
            )
            .with_module(self.module.as_str())
            .with_cause(inner));
        }
        Ok((v, segments))
    }

    /// A call with plain f64 buffers instead of objects: the batched
    /// paths of compiled kernels and operators (D-086).
    pub fn call_raw(
        &self,
        method: &str,
        params: &Value,
        bufs: &mut [RawBuf<'_>],
        cb: &mut dyn Callbacks,
    ) -> Result<Value, ErrorObject> {
        let names: Vec<CString> = bufs
            .iter()
            .map(|b| CString::new(b.name).expect("name has no NUL"))
            .collect();
        let fb: Vec<FemBuffer> = bufs
            .iter_mut()
            .zip(&names)
            .map(|(b, n)| match &mut b.data {
                RawData::Read(d) => FemBuffer {
                    name: n.as_ptr(),
                    ptr: d.as_ptr() as *mut u8,
                    len: std::mem::size_of_val(*d),
                    writable: 0,
                },
                RawData::Write(d) => FemBuffer {
                    name: n.as_ptr(),
                    ptr: d.as_mut_ptr().cast(),
                    len: std::mem::size_of_val(*d),
                    writable: 1,
                },
            })
            .collect();
        self.invoke(method, params, &fb, None, cb).map(|(v, _)| v)
    }
}

impl Drop for T2Handle {
    fn drop(&mut self) {
        let t = self.table.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some(close) = t.close.take() {
            // SAFETY: the module's own state, closed once.
            unsafe { close(t.state) };
        }
    }
}

/// Buffers for segments: names kept alive by the caller.
fn segment_buffers(segs: &[Segment], writable: bool) -> (Vec<CString>, Vec<FemBuffer>) {
    let names: Vec<CString> = segs
        .iter()
        .map(|s| CString::new(fem_pxf::shm::segment_name(s)).expect("no NUL"))
        .collect();
    let bufs = segs
        .iter()
        .zip(&names)
        .map(|(s, n)| {
            let (ptr, len) = match s.try_read() {
                Some(g) => (g.bytes().as_ptr() as *mut u8, g.bytes().len()),
                None => (std::ptr::null_mut(), 0),
            };
            FemBuffer {
                name: n.as_ptr(),
                ptr,
                len,
                writable: i32::from(writable),
            }
        })
        .collect();
    (names, bufs)
}

impl ModuleHandle for T2Handle {
    fn tier(&self) -> Tier {
        Tier::T2
    }

    fn request(&self, req: Request<'_>, cb: &mut dyn Callbacks) -> Result<Response, ErrorObject> {
        let mut params = req.params;
        port_params(&mut params, req.inputs, req.outputs, shm_objref)?;
        let mut segs: Vec<Segment> = Vec::new();
        for (_, o) in req.inputs {
            for s in fem_pxf::shm::segments(o) {
                if !segs.iter().any(|x| x.id() == s.id()) {
                    segs.push(s);
                }
            }
        }
        let (_names, bufs) = segment_buffers(&segs, false);
        let (result, allocated) =
            self.invoke(req.method, &Value::Object(params), &bufs, req.deadline, cb)?;
        let mut all = allocated;
        all.extend(cb.segments());
        all.extend(segs);
        let outputs = crate::handle::decode_outputs(&self.module, &result, all)?;
        Ok(Response { result, outputs })
    }

    fn shutdown(&self, _grace: std::time::Duration) {}

    fn peak_memory(&self) -> Option<u64> {
        crate::handle::peak_of("self")
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

// ------------------------------------------------- callbacks from C

fn guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

/// What another thread gets for an answer. It cannot be made for the call,
/// whose results belong to its own thread.
const STRAY: &CStr = c"{\"code\": \"host.wrong_thread\", \"category\": \"invalid_params\", \"message\": \"only the thread that the kernel called may ask it for something\"}";

/// The frame of the call, or `None` for another thread than the one that
/// runs it: the kernel's lists would break. `what` is what it asked for.
///
/// # Safety
/// `cx` is the [`CallCx`] `invoke` passed in, still on its stack.
unsafe fn frame<'a>(cx: *mut c_void, what: &'static str) -> Option<&'a mut Frame<'a>> {
    // SAFETY: see the function's contract; `frame` lies in an UnsafeCell and
    // the rest is only read.
    let cx = unsafe { &*cx.cast::<CallCx<'a>>() };
    if std::thread::current().id() != cx.thread {
        let _ = cx.strays.set(what);
        return None;
    }
    // SAFETY: this is the only thread that gets here.
    Some(unsafe { &mut *cx.frame.get() })
}

/// [`STRAY`] as the result of a service.
fn stray(out: *mut FemResult) -> i32 {
    if !out.is_null() {
        let json = STRAY.as_ptr();
        // SAFETY: the module passed a writable fem_result.
        unsafe {
            out.write(FemResult {
                json,
                ..FemResult::empty()
            });
        }
    }
    1
}

/// # Safety
/// `s` is NULL or a NUL-terminated string.
unsafe fn text(s: *const c_char) -> String {
    if s.is_null() {
        String::new()
    } else {
        // SAFETY: see the function's contract.
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }
}

fn fill(frame: &mut Frame<'_>, out: *mut FemResult, v: &Value, share: Vec<Segment>) {
    let json = CString::new(v.to_string()).expect("JSON has no NUL");
    let (names, bufs) = segment_buffers(&share, false);
    let mut owned = Box::new(Owned {
        _json: json,
        _names: names,
        bufs,
        _segments: share,
    });
    let r = FemResult {
        json: owned._json.as_ptr(),
        bufs: owned.bufs.as_ptr(),
        nbufs: owned.bufs.len(),
        owner: (&mut *owned as *mut Owned).cast(),
    };
    frame.owned.push(owned);
    if !out.is_null() {
        // SAFETY: the module passed a writable fem_result.
        unsafe { out.write(r) };
    }
}

fn answer(frame: &mut Frame<'_>, out: *mut FemResult, r: crate::handle::CallbackReply) -> i32 {
    match r.result {
        Ok(v) => {
            fill(frame, out, &v, r.share);
            0
        }
        Err(e) => {
            fill(frame, out, &serde_json::to_value(&e).expect("json"), vec![]);
            1
        }
    }
}

unsafe extern "C" fn host_service(
    cx: *mut c_void,
    name: *const c_char,
    args: *const c_char,
    out: *mut FemResult,
) -> i32 {
    guard(2, || {
        // SAFETY: called by the module during `invoke`, with its cx.
        let Some(f) = (unsafe { frame(cx, "a service") }) else {
            return stray(out);
        };
        // SAFETY: C strings from the module.
        let (name, args) = unsafe { (text(name), text(args)) };
        let params: Value = serde_json::from_str(&args).unwrap_or(Value::Null);
        let r = f.cb.request(&name, params, Tier::T2);
        answer(f, out, r)
    })
}

unsafe extern "C" fn host_batch(cx: *mut c_void, batch: *const c_char, out: *mut FemResult) -> i32 {
    guard(2, || {
        // SAFETY: as in host_service.
        let Some(f) = (unsafe { frame(cx, "batch") }) else {
            return stray(out);
        };
        // SAFETY: a C string from the module.
        let b = unsafe { text(batch) };
        let params: Value = serde_json::from_str(&b).unwrap_or(Value::Null);
        let r = f.cb.request("batch", params, Tier::T2);
        answer(f, out, r)
    })
}

unsafe extern "C" fn host_alloc(cx: *mut c_void, bytes: usize, out: *mut FemBuffer) -> i32 {
    guard(2, || {
        // SAFETY: as in host_service.
        let Some(f) = (unsafe { frame(cx, "alloc") }) else {
            return 1;
        };
        let r =
            f.cb.request("core.memory.alloc", json!({"bytes": bytes}), Tier::T2);
        let Ok(_) = r.result else {
            return 1;
        };
        let Some(seg) = r.share.into_iter().next() else {
            return 1;
        };
        let Some(mut g) = seg.try_write() else {
            return 1;
        };
        let ptr = g.bytes_mut().as_mut_ptr();
        let len = g.bytes_mut().len();
        drop(g);
        let name = CString::new(fem_pxf::shm::segment_name(&seg)).expect("no NUL");
        let buf = FemBuffer {
            name: name.as_ptr(),
            ptr,
            len,
            writable: 1,
        };
        f.allocated.push((name, seg));
        if !out.is_null() {
            // SAFETY: the module passed a writable fem_buffer.
            unsafe { out.write(buf) };
        }
        0
    })
}

unsafe extern "C" fn host_log(cx: *mut c_void, level: i32, msg: *const c_char) {
    guard((), || {
        // SAFETY: as in host_service.
        let Some(f) = (unsafe { frame(cx, "log") }) else {
            return;
        };
        // SAFETY: a C string from the module.
        let m = unsafe { text(msg) };
        let lv = ["error", "warn", "info", "debug", "trace"]
            .get(level.clamp(0, 4) as usize)
            .copied()
            .unwrap_or("info");
        f.cb.notification("log", json!({"level": lv, "message": m}));
    })
}

unsafe extern "C" fn host_free(cx: *mut c_void, r: *mut FemResult) {
    guard((), || {
        if r.is_null() {
            return;
        }
        // SAFETY: as in host_service.
        let Some(f) = (unsafe { frame(cx, "free_result") }) else {
            return;
        };
        // SAFETY: a fem_result the kernel filled.
        let owner = unsafe { (*r).owner };
        f.owned
            .retain(|o| !std::ptr::eq(&**o as *const Owned, owner.cast::<Owned>()));
    })
}

unsafe extern "C" fn host_is_cancelled(cx: *mut c_void) -> i32 {
    guard(0, || {
        // SAFETY: as in host_service, except that it may be another thread.
        // It makes a shared reference to `stop` alone, which nothing writes.
        let stop = unsafe { &(*cx.cast::<CallCx<'_>>()).stop };
        i32::from(stop.timed_out() || interrupted(&stop.ctrl_c))
    })
}

/// For tests: objects as buffers the way [`T2Handle::request`] passes them.
pub fn input_segments(inputs: &[(String, Arc<PxfObject>)]) -> Vec<Segment> {
    let mut segs: Vec<Segment> = Vec::new();
    for (_, o) in inputs {
        for s in fem_pxf::shm::segments(o) {
            if !segs.iter().any(|x| x.id() == s.id()) {
                segs.push(s);
            }
        }
    }
    segs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The declarations of the header without comments and spacing.
    fn declarations() -> String {
        let mut left = HEADER;
        let mut all = String::new();
        while let Some((before, rest)) = left.split_once("/*") {
            all += before;
            all += " ";
            left = rest.split_once("*/").expect("a comment ends").1;
        }
        all += left;
        all.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// A module built with the old header reads the wrong places of the new
    /// tables, and only the version can tell.
    #[test]
    fn another_header_is_another_version() {
        const KNOWN: [(u32, &str); 2] = [(1, "43c484e728072547"), (2, "78fd8c9c4a70a768")];
        let hash = blake3::hash(declarations().as_bytes()).to_hex();
        let line = (ABI_VERSION, &hash[..16]);
        assert!(HEADER.contains(&format!("#define FEM_ABI_VERSION {ABI_VERSION}u")));
        assert!(
            KNOWN.last() == Some(&line),
            "the declarations of fem_module.h changed: raise FEM_ABI_VERSION there, ABI_VERSION \
             here and in fem-module-rt, then add this line: {line:?}"
        );
    }
}
