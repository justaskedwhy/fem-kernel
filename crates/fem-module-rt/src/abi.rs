//! The module's side of `fem_module.h`: the structs, the functions of the
//! `fem_module_v1` table and the calls back into the kernel. The only
//! `unsafe` code of the reference modules; each crossing from C runs under
//! `catch_unwind`, so a panic becomes an error object, never an unwind
//! into the kernel.

#![allow(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

use fem_schema::generated::iface::Interface;
use serde_json::{Map, Value, json};

use crate::{Cx, ErrorObject, Module, Obj, Res, codes, fail};

/// The ABI version the modules speak.
pub const ABI_VERSION: u32 = 2;

/// `sizeof`, as the tables have it.
pub(crate) const fn size<T>() -> u32 {
    size_of::<T>() as u32
}

/// `fem_buffer`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct FemBuffer {
    pub(crate) name: *const c_char,
    pub(crate) ptr: *mut u8,
    pub(crate) len: usize,
    pub(crate) writable: i32,
}

/// `fem_result`.
#[repr(C)]
#[derive(Debug)]
pub struct FemResult {
    pub(crate) json: *const c_char,
    pub(crate) bufs: *const FemBuffer,
    pub(crate) nbufs: usize,
    pub(crate) owner: *mut c_void,
}

impl FemResult {
    pub(crate) fn empty() -> FemResult {
        FemResult {
            json: std::ptr::null(),
            bufs: std::ptr::null(),
            nbufs: 0,
            owner: std::ptr::null_mut(),
        }
    }
}

/// `fem_host_api`.
#[repr(C)]
#[derive(Debug)]
pub struct FemHostApi {
    pub(crate) abi_version: u32,
    pub(crate) struct_size: u32,
    pub(crate) cx: *mut c_void,
    pub(crate) service:
        unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char, *mut FemResult) -> i32,
    pub(crate) batch: unsafe extern "C" fn(*mut c_void, *const c_char, *mut FemResult) -> i32,
    pub(crate) alloc: unsafe extern "C" fn(*mut c_void, usize, *mut FemBuffer) -> i32,
    pub(crate) log: unsafe extern "C" fn(*mut c_void, i32, *const c_char),
    pub(crate) free_result: unsafe extern "C" fn(*mut c_void, *mut FemResult),
    pub(crate) is_cancelled: unsafe extern "C" fn(*mut c_void) -> i32,
}

pub(crate) type CallFn = unsafe extern "C" fn(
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
pub struct FemModuleV1 {
    pub(crate) abi_version: u32,
    pub(crate) struct_size: u32,
    pub(crate) state: *mut c_void,
    pub(crate) call: Option<CallFn>,
    pub(crate) free_result: Option<unsafe extern "C" fn(*mut c_void, *mut FemResult)>,
    pub(crate) close: Option<unsafe extern "C" fn(*mut c_void)>,
}

/// What a module can ask the kernel for during a call.
pub trait HostCalls {
    /// One service call.
    fn service(&self, name: &str, args: &Value) -> Res<Value>;
    /// One service call; copies an f64 array of the object it answers.
    fn read(&self, name: &str, args: &Value, path: &str) -> Res<Vec<f64>>;
    /// One batch.
    fn batch(&self, batch: &Value) -> Res<Value>;
    /// A kernel buffer, filled by `fill`; gives its name.
    fn alloc(&self, bytes: usize, fill: &mut dyn FnMut(&mut [u8])) -> Res<String>;
    /// A log line, 0 = error to 4 = trace.
    fn log(&self, level: i32, msg: &str);
    /// Whether the kernel wants the call to end (D-098, D-127).
    fn is_cancelled(&self) -> bool;
}

/// The kernel behind a `fem_host_api`.
struct Host<'a> {
    api: &'a FemHostApi,
}

/// A `fem_result` of the kernel, given back when dropped.
struct HostResult<'a> {
    api: &'a FemHostApi,
    raw: FemResult,
}

impl HostResult<'_> {
    fn json(&self) -> Value {
        if self.raw.json.is_null() {
            return Value::Null;
        }
        // SAFETY: the kernel returns a NUL-terminated string that lives
        // until free_result, which only Drop calls.
        let s = unsafe { CStr::from_ptr(self.raw.json) }.to_string_lossy();
        serde_json::from_str(&s).unwrap_or(Value::Null)
    }
}

impl Drop for HostResult<'_> {
    fn drop(&mut self) {
        // SAFETY: the api is valid for the whole call and the result is
        // given back exactly once.
        unsafe { (self.api.free_result)(self.api.cx, &mut self.raw) }
    }
}

fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).expect("NUL removed")
}

/// The buffers of a call by name.
///
/// # Safety
/// `bufs` points at `n` valid buffers whose memory stays alive and is not
/// written for `'a`.
unsafe fn buffers<'a>(bufs: *const FemBuffer, n: usize) -> BTreeMap<String, &'a [u8]> {
    if bufs.is_null() || n == 0 {
        return BTreeMap::new();
    }
    // SAFETY: see the function's contract.
    let list = unsafe { std::slice::from_raw_parts(bufs, n) };
    list.iter()
        .filter(|b| !b.ptr.is_null() && !b.name.is_null())
        .map(|b| {
            // SAFETY: as above; names are NUL-terminated.
            unsafe {
                (
                    CStr::from_ptr(b.name).to_string_lossy().into_owned(),
                    std::slice::from_raw_parts(b.ptr.cast_const(), b.len),
                )
            }
        })
        .collect()
}

impl Host<'_> {
    fn ask(
        &self,
        what: &str,
        f: impl FnOnce(&FemHostApi, *mut FemResult) -> i32,
    ) -> Res<HostResult<'_>> {
        let mut raw = FemResult::empty();
        let rc = f(self.api, &mut raw);
        let r = HostResult { api: self.api, raw };
        if rc == 0 {
            return Ok(r);
        }
        let v = r.json();
        Err(serde_json::from_value(v.clone())
            .unwrap_or_else(|_| fail(codes::HOST_MODULE_ERROR, format!("{what} failed: {v}"))))
    }

    fn call_service(&self, name: &str, args: &Value) -> Res<HostResult<'_>> {
        let (n, a) = (cstring(name), cstring(&args.to_string()));
        self.ask(name, |api, out| {
            // SAFETY: the strings and `out` outlive the call.
            unsafe { (api.service)(api.cx, n.as_ptr(), a.as_ptr(), out) }
        })
    }
}

impl HostCalls for Host<'_> {
    fn service(&self, name: &str, args: &Value) -> Res<Value> {
        self.call_service(name, args).map(|r| r.json())
    }

    fn read(&self, name: &str, args: &Value, path: &str) -> Res<Vec<f64>> {
        let r = self.call_service(name, args)?;
        let v = r.json();
        // SAFETY: the kernel keeps the buffers until `r` is dropped, and
        // the view does not outlive this function.
        let bufs = unsafe { buffers(r.raw.bufs, r.raw.nbufs) };
        let obj = Obj::decode(&v["header"], &|n| bufs.get(n).copied())?;
        obj.f64(path).map(<[f64]>::to_vec)
    }

    fn batch(&self, batch: &Value) -> Res<Value> {
        let b = cstring(&batch.to_string());
        self.ask("batch", |api, out| {
            // SAFETY: as in call_service.
            unsafe { (api.batch)(api.cx, b.as_ptr(), out) }
        })
        .map(|r| r.json())
    }

    fn alloc(&self, bytes: usize, fill: &mut dyn FnMut(&mut [u8])) -> Res<String> {
        let mut b = FemBuffer {
            name: std::ptr::null(),
            ptr: std::ptr::null_mut(),
            len: 0,
            writable: 0,
        };
        // SAFETY: `b` is a writable fem_buffer.
        let rc = unsafe { (self.api.alloc)(self.api.cx, bytes, &mut b) };
        if rc != 0 || b.ptr.is_null() || b.name.is_null() || b.len < bytes {
            return Err(fail(
                codes::MODULE_OUT_OF_MEMORY,
                format!("the kernel gave no buffer of {bytes} bytes"),
            ));
        }
        // SAFETY: a fresh kernel buffer of at least `bytes` bytes that
        // nobody else uses until the call returns.
        fill(unsafe { std::slice::from_raw_parts_mut(b.ptr, bytes) });
        // SAFETY: a NUL-terminated name kept for the whole call.
        Ok(unsafe { CStr::from_ptr(b.name) }
            .to_string_lossy()
            .into_owned())
    }

    fn log(&self, level: i32, msg: &str) {
        let m = cstring(msg);
        // SAFETY: the string outlives the call.
        unsafe { (self.api.log)(self.api.cx, level, m.as_ptr()) }
    }

    fn is_cancelled(&self) -> bool {
        // SAFETY: the api is valid for the whole call.
        unsafe { (self.api.is_cancelled)(self.api.cx) != 0 }
    }
}

/// What the kernel holds: the module and the text of its manifest.
struct State<M> {
    module: M,
    manifest: &'static str,
    /// What its type says about the operations.
    interface: Option<&'static Interface>,
}

/// The interface of the type in the manifest.
fn interface(manifest: &str) -> Option<&'static Interface> {
    let m: fem_schema::Manifest = fem_schema::from_toml(manifest).ok()?;
    fem_schema::iface::descriptor(&m.module.type_.to_string())
}

/// Refuses params of another type than the interface gives them, as the
/// SDKs do.
fn check_params(i: &Interface, op: &str, given: &Map<String, Value>) -> Res<()> {
    let Some(o) = fem_schema::iface::operation(i, op) else {
        return Ok(());
    };
    for (key, ty) in &o.params {
        let Some(v) = given.get(key).filter(|v| !v.is_null()) else {
            continue;
        };
        let ok = match ty.trim_end_matches('?') {
            "number" => v.is_number(),
            "int" => v.is_i64() || v.is_u64(),
            "string" => v.is_string(),
            "string[]" => v.as_array().is_some_and(|a| a.iter().all(Value::is_string)),
            _ => true,
        };
        if !ok {
            let m = format!("{op}.{key}: {v} is not a value of type {ty}");
            return Err(fail(codes::SCHEMA_INVALID, m));
        }
    }
    Ok(())
}

/// The kernel API this crate speaks.
const KERNEL_API: &str = "1.0";

/// The answer to `initialize`: who the module is, from its manifest.
fn descriptor(manifest: &str, params: &Value) -> Res<Value> {
    let m: fem_schema::Manifest = fem_schema::from_toml(manifest)
        .map_err(|e| fail(codes::HOST_MANIFEST, format!("the module's manifest: {e}")))?;
    // Minor 0 is the oldest of its major, so a kernel of the same major
    // knows it.
    let kernel = params.get("kernel_api").and_then(Value::as_str);
    let kernel = kernel.unwrap_or(KERNEL_API);
    let major = |v: &str| v.split('.').next().map(str::to_string);
    if major(kernel) != major(KERNEL_API) {
        let m = format!("the kernel speaks API {kernel}, this module speaks {KERNEL_API}");
        let e = fail(codes::SCHEMA_UNSUPPORTED_VERSION, m);
        return Err(e.with_hint("build the module with the fem-module-rt of this kernel"));
    }
    Ok(json!({
        "module": m.module.id.as_str(),
        "version": m.module.version.as_str(),
        "kernel_api": KERNEL_API,
        "pxf": "1.0",
        "interface": m.interface.implements.first().map(|i| i.as_str()),
        "transport": "T2",
    }))
}

fn dispatch<M: Module>(
    State {
        module: m,
        manifest,
        interface,
    }: &mut State<M>,
    host: &dyn HostCalls,
    method: &str,
    params: Value,
    bufs: &BTreeMap<String, &[u8]>,
) -> Res<Value> {
    match method {
        "initialize" => descriptor(manifest, &params),
        "configure" => m.configure(&params).map(|()| Value::Object(Map::new())),
        "run" => {
            let Value::Object(mut p) = params else {
                return Err(fail(codes::TRANSPORT_BAD_MESSAGE, "run without params"));
            };
            let op = p
                .remove("operation")
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_default();
            p.remove("outputs");
            if let Some(i) = interface {
                check_params(i, &op, &p)?;
            }
            let mut inputs = BTreeMap::new();
            for (port, v) in p
                .remove("inputs")
                .as_ref()
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
            {
                let o = Obj::decode(&v["header"], &|n| bufs.get(n).copied())?;
                inputs.insert(port.clone(), o);
            }
            let mut cx = Cx {
                params: p,
                inputs,
                host,
            };
            m.run(&op, &mut cx)?.write(host)
        }
        "checkpoint" => m.checkpoint(),
        "restore" => m.restore(&params).map(|()| Value::Object(Map::new())),
        "shutdown" => Ok(Value::Object(Map::new())),
        _ => Err(fail(
            codes::MODULE_NOT_IMPLEMENTED,
            format!("no method `{method}`"),
        )),
    }
}

/// `fem_module_v1.call`.
///
/// # Safety
/// Called by the kernel as `fem_module.h` says; `state` is the box
/// [`open`] made for the same `M`.
unsafe extern "C" fn call<M: Module>(
    state: *mut c_void,
    api: *const FemHostApi,
    method: *const c_char,
    params: *const c_char,
    bufs: *const FemBuffer,
    nbufs: usize,
    out: *mut FemResult,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: both are at the start of the table in every version.
        let theirs = unsafe { ((*api).abi_version, (*api).struct_size) };
        if theirs != (ABI_VERSION, size::<FemHostApi>()) {
            let m = format!(
                "the kernel has version {} of the module ABI, this module version {ABI_VERSION}",
                theirs.0
            );
            return Err(fail(codes::HOST_ABI_VERSION, m));
        }
        // SAFETY: the kernel passes valid pointers that outlive the call
        // and makes one call at a time (D-087).
        let (m, api, method, params, bufs) = unsafe {
            (
                &mut *state.cast::<State<M>>(),
                &*api,
                CStr::from_ptr(method).to_string_lossy().into_owned(),
                CStr::from_ptr(params).to_string_lossy().into_owned(),
                buffers(bufs, nbufs),
            )
        };
        let params: Value = serde_json::from_str(&params)
            .map_err(|e| fail(codes::TRANSPORT_BAD_MESSAGE, format!("params: {e}")))?;
        dispatch(m, &Host { api }, &method, params, &bufs)
    }))
    .unwrap_or_else(|p| {
        let msg = p
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "panic".into());
        Err(fail(codes::MODULE_UNHANDLED_EXCEPTION, msg))
    });
    let (rc, v) = match r {
        Ok(v) => (0, v),
        Err(e) => (
            1,
            serde_json::to_value::<ErrorObject>(e).unwrap_or_default(),
        ),
    };
    if !out.is_null() {
        let mut o = FemResult::empty();
        o.json = cstring(&v.to_string()).into_raw();
        // SAFETY: the kernel passed a writable fem_result.
        unsafe { out.write(o) };
    }
    rc
}

/// `fem_module_v1.free_result`.
unsafe extern "C" fn free_result(_state: *mut c_void, r: *mut FemResult) {
    if r.is_null() {
        return;
    }
    // SAFETY: a result `call` filled; the pointer is cleared so a second
    // free does nothing.
    unsafe {
        let json = (*r).json;
        (*r).json = std::ptr::null();
        if !json.is_null() {
            drop(CString::from_raw(json.cast_mut()));
        }
    }
}

/// `fem_module_v1.close`.
unsafe extern "C" fn close<M: Module>(state: *mut c_void) {
    if !state.is_null() {
        // SAFETY: the box `open` made, closed once by the kernel.
        let b = unsafe { Box::from_raw(state.cast::<State<M>>()) };
        let _ = catch_unwind(AssertUnwindSafe(move || drop(b)));
    }
}

/// Fills the module table; [`export_module!`](crate::export_module) calls it.
///
/// # Safety
/// `out` is NULL or a writable `fem_module_v1`.
pub unsafe fn open<M: Module>(out: *mut FemModuleV1, manifest: &'static str) -> i32 {
    if out.is_null() {
        return 1;
    }
    // SAFETY: both are at the start of the table in every version.
    let theirs = unsafe { ((*out).abi_version, (*out).struct_size) };
    if theirs != (ABI_VERSION, size::<FemModuleV1>()) {
        // SAFETY: as above; the rest of the table may be shorter than ours.
        unsafe { (*out).abi_version = ABI_VERSION };
        return 0;
    }
    let Ok(m) = catch_unwind(|| M::default()) else {
        return 1;
    };
    let m = Box::new(State {
        module: m,
        manifest,
        interface: interface(manifest),
    });
    // SAFETY: see the function's contract.
    unsafe {
        out.write(FemModuleV1 {
            abi_version: ABI_VERSION,
            struct_size: size::<FemModuleV1>(),
            state: Box::into_raw(m).cast(),
            call: Some(call::<M>),
            free_result: Some(free_result),
            close: Some(close::<M>),
        });
    }
    0
}

/// Exports a [`Module`](crate::Module) type as `fem_module_open_v1`. The
/// `fem-module.toml` next to the crate's `Cargo.toml` says who it is.
#[macro_export]
macro_rules! export_module {
    ($t:ty) => {
        /// The entry point `fem_module.h` names.
        ///
        /// # Safety
        /// `out` is NULL or a writable `fem_module_v1`.
        #[allow(unsafe_code)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn fem_module_open_v1(out: *mut $crate::abi::FemModuleV1) -> i32 {
            // SAFETY: the kernel passes a writable fem_module_v1.
            unsafe {
                $crate::abi::open::<$t>(
                    out,
                    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/fem-module.toml")),
                )
            }
        }
    };
}
