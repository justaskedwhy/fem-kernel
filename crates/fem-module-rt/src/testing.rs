//! Runs a module in its own tests through the real C ABI, with a small
//! stand-in for the kernel: heap buffers and one closure for services.

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_void};

use serde_json::{Map, Value, json};

use crate::abi::{FemBuffer, FemHostApi, FemModuleV1, FemResult, HostCalls, open};
use crate::{ErrorObject, Module, Obj, Out, Res};

/// Answers the module's service calls.
pub type Services<'s> = &'s mut dyn FnMut(&str, Value) -> Res<Value>;

/// Aligned bytes the kernel would hold in a segment.
struct Segment {
    name: CString,
    data: Vec<[u64; 8]>,
    len: usize,
}

impl Segment {
    fn new(n: usize, len: usize) -> Segment {
        Segment {
            name: CString::new(format!("fem-{n:x}")).expect("no NUL"),
            data: vec![[0; 8]; len.div_ceil(64).max(1)],
            len,
        }
    }

    fn buffer(&mut self, writable: i32) -> FemBuffer {
        FemBuffer {
            name: self.name.as_ptr(),
            ptr: self.data.as_mut_ptr().cast(),
            len: self.len,
            writable,
        }
    }
}

struct Kernel<'s> {
    segments: Vec<Segment>,
    results: Vec<CString>,
    services: Services<'s>,
}

/// Stores test objects in [`Segment`]s.
struct Store(std::cell::RefCell<Vec<Segment>>);

impl HostCalls for Store {
    fn service(&self, _: &str, _: &Value) -> Res<Value> {
        unreachable!("only stores objects")
    }
    fn read(&self, _: &str, _: &Value, _: &str) -> Res<Vec<f64>> {
        unreachable!("only stores objects")
    }
    fn batch(&self, _: &Value) -> Res<Value> {
        unreachable!("only stores objects")
    }
    fn alloc(&self, bytes: usize, fill: &mut dyn FnMut(&mut [u8])) -> Res<String> {
        let mut segs = self.0.borrow_mut();
        // Inputs get names no call allocation can have.
        let mut s = Segment::new(0x1000 + segs.len(), bytes);
        fill(&mut bytemuck::cast_slice_mut(&mut s.data)[..bytes]);
        let name = s.name.to_string_lossy().into_owned();
        segs.push(s);
        Ok(name)
    }
    fn log(&self, _: i32, _: &str) {}
}

/// # Safety
/// `cx` is the [`Kernel`] of the running call.
unsafe fn kernel<'k>(cx: *mut c_void) -> &'k mut Kernel<'k> {
    // SAFETY: see the function's contract.
    unsafe { &mut *cx.cast() }
}

unsafe extern "C" fn service(
    cx: *mut c_void,
    name: *const c_char,
    args: *const c_char,
    out: *mut FemResult,
) -> i32 {
    // SAFETY: the module calls back with the pointers of its call.
    unsafe {
        let k = kernel(cx);
        let args = serde_json::from_str(&CStr::from_ptr(args).to_string_lossy()).unwrap();
        let (rc, v) = match (k.services)(&CStr::from_ptr(name).to_string_lossy(), args) {
            Ok(v) => (0, v),
            Err(e) => (1, serde_json::to_value(e).unwrap()),
        };
        k.results.push(CString::new(v.to_string()).unwrap());
        let mut r = FemResult::empty();
        r.json = k.results.last().unwrap().as_ptr();
        out.write(r);
        rc
    }
}

unsafe extern "C" fn batch(cx: *mut c_void, b: *const c_char, out: *mut FemResult) -> i32 {
    // SAFETY: as in `service`; a batch goes to the closure as "batch".
    unsafe { service(cx, c"batch".as_ptr(), b, out) }
}

unsafe extern "C" fn alloc(cx: *mut c_void, bytes: usize, out: *mut FemBuffer) -> i32 {
    // SAFETY: as in `service`.
    unsafe {
        let k = kernel(cx);
        k.segments.push(Segment::new(k.segments.len(), bytes));
        out.write(k.segments.last_mut().unwrap().buffer(1));
    }
    0
}

unsafe extern "C" fn log(_: *mut c_void, _: i32, msg: *const c_char) {
    // SAFETY: as in `service`.
    eprintln!(
        "module: {}",
        unsafe { CStr::from_ptr(msg) }.to_string_lossy()
    );
}

unsafe extern "C" fn free(_: *mut c_void, _: *mut FemResult) {}

/// An object a tested module gave back.
#[derive(Debug, Clone)]
pub struct Answer {
    /// The run's JSON answer.
    pub json: Value,
    segments: std::collections::BTreeMap<String, Vec<[u64; 8]>>,
}

impl Answer {
    /// One output object.
    pub fn output(&self, port: &str) -> Obj<'_> {
        let o = &self.json["outputs"][port];
        assert!(o.is_object(), "no output {port} in {}", self.json);
        Obj::decode(&o["header"], &|n| {
            self.segments.get(n).map(|s| bytemuck::cast_slice(s))
        })
        .expect("a readable object")
    }
}

/// One loaded module.
pub struct Loaded<M: Module> {
    table: FemModuleV1,
    _m: std::marker::PhantomData<M>,
}

impl<M: Module> std::fmt::Debug for Loaded<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Loaded").finish()
    }
}

impl<M: Module> Loaded<M> {
    /// Opens the module and configures it.
    pub fn new(params: Value) -> Res<Loaded<M>> {
        let mut table = FemModuleV1 {
            abi_version: 0,
            state: std::ptr::null_mut(),
            call: None,
            free_result: None,
            close: None,
        };
        // SAFETY: `table` is a writable fem_module_v1.
        assert_eq!(unsafe { open::<M>(&mut table) }, 0);
        let mut m = Loaded {
            table,
            _m: std::marker::PhantomData,
        };
        m.call("configure", params, vec![], &mut |n, _| {
            panic!("service {n} during configure")
        })?;
        Ok(m)
    }

    /// Runs an operation without services.
    pub fn run(&mut self, op: &str, params: Value, inputs: Vec<(&str, Out)>) -> Res<Answer> {
        self.run_with(op, params, inputs, &mut |n, _| {
            panic!("unexpected service {n}")
        })
    }

    /// Runs an operation; `services` answers its calls.
    pub fn run_with(
        &mut self,
        op: &str,
        mut params: Value,
        inputs: Vec<(&str, Out)>,
        services: Services<'_>,
    ) -> Res<Answer> {
        params["operation"] = json!(op);
        self.call("run", params, inputs, services)
    }

    fn call(
        &mut self,
        method: &str,
        mut params: Value,
        inputs: Vec<(&str, Out)>,
        services: Services<'_>,
    ) -> Res<Answer> {
        let store = Store(Default::default());
        let mut m = Map::new();
        for (port, o) in inputs {
            let ty = o.object_type().to_string();
            let h = o.write(&store)?;
            m.insert(
                port.into(),
                json!({"type": ty, "schema": "1.0", "header": h}),
            );
        }
        if !m.is_empty() {
            params["inputs"] = Value::Object(m);
        }
        let mut segs = store.0.into_inner();
        let bufs: Vec<FemBuffer> = segs.iter_mut().map(|s| s.buffer(0)).collect();
        let mut k = Kernel {
            segments: Vec::new(),
            results: Vec::new(),
            services,
        };
        let api = FemHostApi {
            abi_version: 1,
            cx: (&raw mut k).cast(),
            service,
            batch,
            alloc,
            log,
            free_result: free,
        };
        let (method, params) = (
            CString::new(method).expect("no NUL"),
            CString::new(params.to_string()).expect("no NUL"),
        );
        let mut out = FemResult::empty();
        // SAFETY: every pointer lives on this frame for the whole call.
        let (rc, text) = unsafe {
            let rc = (self.table.call.expect("set by open"))(
                self.table.state,
                &api,
                method.as_ptr(),
                params.as_ptr(),
                bufs.as_ptr(),
                bufs.len(),
                &mut out,
            );
            let t = CStr::from_ptr(out.json).to_string_lossy().into_owned();
            (self.table.free_result.expect("set by open"))(self.table.state, &mut out);
            (rc, t)
        };
        let v: Value = serde_json::from_str(&text).expect("modules answer JSON");
        if rc != 0 {
            return Err(serde_json::from_value::<ErrorObject>(v).expect("an error object"));
        }
        Ok(Answer {
            json: v,
            segments: segs
                .into_iter()
                .chain(k.segments)
                .map(|s| (s.name.to_string_lossy().into_owned(), s.data))
                .collect(),
        })
    }
}

impl<M: Module> Drop for Loaded<M> {
    fn drop(&mut self) {
        if let Some(close) = self.table.close.take() {
            // SAFETY: the state `open` made, closed once.
            unsafe { close(self.table.state) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cx, Reply, codes};

    #[derive(Default)]
    struct Scale {
        by: f64,
    }

    impl Module for Scale {
        fn configure(&mut self, p: &Value) -> Res<()> {
            self.by = p["by"].as_f64().unwrap_or(2.0);
            Ok(())
        }
        fn run(&mut self, op: &str, cx: &mut Cx<'_>) -> Res<Reply> {
            match op {
                "scale" => {
                    let y = cx.input("x")?.f64("values")?;
                    let y = y.iter().map(|v| v * self.by).collect();
                    Ok(Reply::new().output("y", Out::vector(y)).value("n", 1))
                }
                "ask" => {
                    let id = cx.object("core.vector.combine", json!({"terms": []}))?;
                    Ok(Reply::new().kernel_object("y", id))
                }
                "panic" => panic!("boom"),
                _ => Err(crate::no_operation(op)),
            }
        }
    }

    #[test]
    fn a_module_runs_through_the_c_abi() {
        let mut m = Loaded::<Scale>::new(json!({"by": 3.0})).unwrap();
        let a = m
            .run("scale", json!({}), vec![("x", Out::vector(vec![1.0, 2.0]))])
            .unwrap();
        assert_eq!(a.output("y").f64("values").unwrap(), [3.0, 6.0]);
        assert_eq!(a.json["n"], 1);
        let a = m
            .run_with("ask", json!({}), vec![], &mut |n, _| {
                assert_eq!(n, "core.vector.combine");
                Ok(json!({"ref": "obj:7"}))
            })
            .unwrap();
        assert_eq!(a.json["outputs"]["y"]["ref"], "obj:7");
    }

    #[test]
    fn errors_and_panics_come_back_as_error_objects() {
        let mut m = Loaded::<Scale>::new(json!({})).unwrap();
        let e = m.run("nope", json!({}), vec![]).unwrap_err();
        assert_eq!(e.code.as_str(), codes::MODULE_NOT_IMPLEMENTED.0);
        let e = m.run("scale", json!({}), vec![]).unwrap_err();
        assert!(e.message.contains("no input `x`"), "{}", e.message);
        let e = m.run("panic", json!({}), vec![]).unwrap_err();
        assert_eq!(e.code.as_str(), codes::MODULE_UNHANDLED_EXCEPTION.0);
        let e = m
            .run_with("ask", json!({}), vec![], &mut |_, _| {
                Err(crate::fail(codes::HOST_SERVICE_MISSING, "not here"))
            })
            .unwrap_err();
        assert_eq!(e.code.as_str(), codes::HOST_SERVICE_MISSING.0);
    }
}
