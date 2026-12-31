//! Runs a module in its own tests through the real C ABI, with a small
//! stand-in for the kernel: heap buffers and one closure for services.

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_void};

use serde_json::{Map, Value, json};

use crate::abi::{FemBuffer, FemHostApi, FemModuleV1, FemResult, HostCalls, open};
use crate::{ErrorObject, Module, Obj, Out, Res};

/// Answers the module's service calls. Vectors go both ways as
/// `{"vector": [..]}` in place of an object.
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
    results: Vec<(CString, Vec<FemBuffer>)>,
    services: Services<'s>,
    cancelled: bool,
}

impl Kernel<'_> {
    /// Objects the module shared, as plain numbers.
    fn unwrap_vectors(&self, v: &mut Value) {
        if v.get("header").is_some() {
            let segs = &self.segments;
            let find = |n: &str| {
                let s = segs.iter().find(|s| s.name.to_string_lossy() == n)?;
                Some(&bytemuck::cast_slice(&s.data)[..s.len])
            };
            let o = Obj::decode(&v["header"], &find).expect("a readable object");
            *v = json!({ "vector": o.f64("values").expect("a vector") });
            return;
        }
        match v {
            Value::Array(a) => a.iter_mut().for_each(|v| self.unwrap_vectors(v)),
            Value::Object(m) => m.values_mut().for_each(|v| self.unwrap_vectors(v)),
            _ => {}
        }
    }

    /// The other way round for an answer.
    fn wrap_vector(&mut self, v: &mut Value) -> Vec<FemBuffer> {
        let Some(x) = v.get("vector").map(numbers) else {
            return vec![];
        };
        let store = Store(Default::default());
        let header = Out::vector(x).write(&store).expect("a header");
        let mut segs = store.0.into_inner();
        for s in &mut segs {
            // A name of its own among all buffers of the call.
            let name = format!("fem-{:x}", 0x10_0000 + self.segments.len());
            let text = header
                .to_string()
                .replace(&*s.name.to_string_lossy(), &name);
            s.name = CString::new(name).expect("no NUL");
            *v = json!({"ref": "obj:0", "header": serde_json::from_str::<Value>(&text).unwrap()});
        }
        let bufs = segs.iter_mut().map(|s| s.buffer(0)).collect();
        self.segments.extend(segs);
        bufs
    }
}

fn numbers(v: &Value) -> Vec<f64> {
    let v = v.as_array().map(Vec::as_slice).unwrap_or_default();
    v.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect()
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
    fn is_cancelled(&self) -> bool {
        false
    }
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
        let mut args = serde_json::from_str(&CStr::from_ptr(args).to_string_lossy()).unwrap();
        k.unwrap_vectors(&mut args);
        let (rc, mut v) = match (k.services)(&CStr::from_ptr(name).to_string_lossy(), args) {
            Ok(v) => (0, v),
            Err(e) => (1, serde_json::to_value(e).unwrap()),
        };
        let bufs = k.wrap_vector(&mut v);
        k.results.push((CString::new(v.to_string()).unwrap(), bufs));
        let (json, bufs) = k.results.last().unwrap();
        let mut r = FemResult::empty();
        r.json = json.as_ptr();
        r.bufs = bufs.as_ptr();
        r.nbufs = bufs.len();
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

unsafe extern "C" fn is_cancelled(cx: *mut c_void) -> i32 {
    // SAFETY: as in `service`.
    i32::from(unsafe { kernel(cx) }.cancelled)
}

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

/// The manifest `initialize` answers from in tests.
const MANIFEST: &str = r#"manifest_version = 1
[module]
id = "fem.ref.tested"
version = "1.2.3"
type = "linalg"
license = "Apache-2.0"
[interface]
implements = ["linalg/1"]
[[entry.driver]]
tier = "T2"
library = "libtested.so"
"#;

/// One loaded module.
pub struct Loaded<M: Module> {
    table: FemModuleV1,
    /// Every later call finds itself cancelled.
    pub cancelled: bool,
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
            abi_version: crate::abi::ABI_VERSION,
            struct_size: crate::abi::size::<FemModuleV1>(),
            state: std::ptr::null_mut(),
            call: None,
            free_result: None,
            close: None,
        };
        // SAFETY: `table` is a writable fem_module_v1.
        assert_eq!(unsafe { open::<M>(&mut table, MANIFEST) }, 0);
        let mut m = Loaded {
            table,
            cancelled: false,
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
            cancelled: self.cancelled,
        };
        let api = FemHostApi {
            abi_version: crate::abi::ABI_VERSION,
            struct_size: crate::abi::size::<FemHostApi>(),
            cx: (&raw mut k).cast(),
            service,
            batch,
            alloc,
            log,
            free_result: free,
            is_cancelled,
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

/// A small dense `M u'' + C u' + K u + f(t, u) = 0` (its force is `-f`) that answers the
/// services time integrators call.
#[derive(Default)]
pub struct Dense {
    /// Matrices by name, row by row.
    pub ops: std::collections::BTreeMap<String, Vec<Vec<f64>>>,
    /// The rest `f` and its derivative by `u`.
    pub rest: Option<Rest>,
    /// The start and size of the fields, when there is more than one.
    pub fields: Vec<(usize, usize)>,
    /// Entries of the module's histories by name, oldest first.
    pub history: std::collections::BTreeMap<String, Vec<Vec<f64>>>,
    /// The steps that `integrate` took.
    pub taken: Vec<f64>,
    /// Linear solves so far.
    pub solves: usize,
}

/// `(t, u) -> (f, df/du)`.
pub type Rest = Box<dyn Fn(f64, &[f64]) -> (Vec<f64>, Vec<Vec<f64>>)>;

impl std::fmt::Debug for Dense {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dense").field("ops", &self.ops).finish()
    }
}

impl Dense {
    /// The `TimeSystem` of these matrices.
    pub fn time_system(&self) -> Out {
        let order = |n: &str| match (n, self.ops.contains_key("C")) {
            ("K", _) => 0,
            ("M", true) => 2,
            _ => 1,
        };
        let top = if self.ops.contains_key("C") { 2 } else { 1 };
        let atoms: Vec<Value> = self
            .ops
            .keys()
            .map(|n| json!({"order": order(n), "matrix": n}))
            .collect();
        let mut meta =
            json!({"atoms": atoms, "densities": [], "classical": true, "max_order": top});
        if !self.fields.is_empty() {
            let one = |(k, f): (usize, &(usize, usize))| json!({"field": format!("f{k}"), "start": f.0, "size": f.1});
            meta["field_split"] =
                json!(self.fields.iter().enumerate().map(one).collect::<Vec<_>>());
        }
        if self.rest.is_some() {
            meta["force"] = json!({"nonlinear": true, "form": "f"});
        }
        Out::new("TimeSystem", meta)
    }

    fn matrix(&self, v: &Value) -> Vec<Vec<f64>> {
        match v.as_str() {
            Some(n) => self.ops[n].clone(),
            None => panic!("not a matrix: {v}"),
        }
    }

    /// Answers one service call.
    pub fn answer(&mut self, name: &str, a: &Value) -> Res<Value> {
        let vec = |v: &Value| numbers(&v["vector"]);
        let mul = |m: &[Vec<f64>], x: &[f64]| -> Vec<f64> {
            m.iter()
                .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        };
        let t = a["t"].as_f64().unwrap_or(0.0);
        let keep = |ops: &mut std::collections::BTreeMap<_, _>, m: Vec<Vec<f64>>| {
            let id = format!("obj:{}", ops.len() + 1);
            ops.insert(id.clone(), m);
            Ok(json!({ "ref": id }))
        };
        match name {
            "core.assemble.combination" => {
                let n = self.ops.values().next().map_or(0, Vec::len);
                let mut s = vec![vec![0.0; n]; n];
                for term in a["terms"].as_array().into_iter().flatten() {
                    let c = term[0].as_f64().unwrap_or(0.0);
                    for (s, r) in s.iter_mut().zip(self.matrix(&term[1])) {
                        for (s, v) in s.iter_mut().zip(r) {
                            *s += c * v;
                        }
                    }
                }
                if a["mode"] == "action" {
                    return Ok(json!({"vector": mul(&s, &vec(&a["x"]))}));
                }
                keep(&mut self.ops, s)
            }
            "core.assemble.force" => {
                let u = vec(&a["u"]);
                let f = self.rest.as_ref();
                Ok(
                    json!({"vector": f.map_or(vec![0.0; u.len()], |f| f(t, &u).0.iter().map(|v| -v).collect())}),
                )
            }
            "core.assemble.jacobian" => {
                let j = self.rest.as_ref().expect("a rest")(t, &vec(&a["u"])).1;
                keep(&mut self.ops, j)
            }
            "core.assemble.lumped" => {
                let m = self.matrix(&a["op"]);
                let d: Vec<f64> = m.iter().map(|r| r.iter().sum()).collect();
                Ok(json!({ "vector": d }))
            }
            "core.linalg.solve" => {
                self.solves += 1;
                let (mut m, mut b) = (self.matrix(&a["a"]), vec(&a["b"]));
                let n = b.len();
                // Gauss-Jordan; test systems need no pivoting.
                for c in 0..n {
                    let pivot = m[c].clone();
                    for r in (0..n).filter(|r| *r != c) {
                        let f = m[r][c] / pivot[c];
                        for (x, p) in m[r].iter_mut().zip(&pivot) {
                            *x -= f * p;
                        }
                        b[r] -= f * b[c];
                    }
                }
                let x: Vec<f64> = (0..n).map(|r| b[r] / m[r][r]).collect();
                Ok(json!({ "vector": x }))
            }
            "core.constraints.apply" => Ok(a["x"].clone()),
            "core.vector.norm" => {
                let (x, r) = (vec(&a["x"]), vec(&a["ref"]));
                let (at, rt) = (a["atol"].as_f64(), a["rtol"].as_f64());
                let (at, rt) = (at.unwrap_or(0.0), rt.unwrap_or(0.0));
                let s = x
                    .iter()
                    .zip(&r)
                    .map(|(x, r)| (x / (at + rt * r.abs())).powi(2));
                Ok(json!({"value": (s.sum::<f64>() / x.len() as f64).sqrt()}))
            }
            "core.history.open" => {
                let name = a["name"].as_str().unwrap_or_default();
                self.history.entry(name.into()).or_default();
                Ok(json!({ "handle": name }))
            }
            _ if name.starts_with("core.history.") => {
                let h = self
                    .history
                    .get_mut(a["handle"].as_str().unwrap_or_default());
                let h = h.expect("an open history");
                match name.trim_start_matches("core.history.") {
                    "info" => return Ok(json!({"entries": h.len()})),
                    "append" => h.push(vec(&a["x"])),
                    "drop_oldest" => drop(h.drain(..a["n"].as_u64().unwrap_or(0) as usize)),
                    "read" => {
                        let k = a["k"].as_u64().unwrap_or(0) as usize;
                        return Ok(json!({"vector": h[h.len() - 1 - k]}));
                    }
                    _ => panic!("unexpected service {name}"),
                }
                Ok(json!({}))
            }
            _ => panic!("unexpected service {name}"),
        }
    }

    /// Runs one step; gives the new states and the `result`.
    pub fn step<M: Module>(
        &mut self,
        m: &mut Loaded<M>,
        params: Value,
        states: &[Vec<f64>],
    ) -> Res<(Vec<Vec<f64>>, Value)> {
        let port = |p: &str, k: usize| match k {
            0 => p.to_string(),
            _ => format!("{p}[{k}]"),
        };
        let names: Vec<String> = (0..states.len()).map(|k| port("state", k)).collect();
        let inputs = names.iter().zip(states);
        let inputs = inputs.map(|(n, s)| (n.as_str(), Out::vector(s.clone())));
        // A rejected step keeps nothing it put into the history.
        let before = self.history.clone();
        let r = m.run_with("step", params, inputs.collect(), &mut |n, a| {
            self.answer(n, &a)
        })?;
        let result = r.json["result"].clone();
        if result["status"] != "accepted" {
            self.history = before;
            return Ok((states.to_vec(), result));
        }
        let new = (0..states.len())
            .map(|k| {
                r.output(&port("state_new", k))
                    .f64("values")
                    .map(<[f64]>::to_vec)
            })
            .collect::<Res<_>>()?;
        Ok((new, result))
    }

    /// `init`, then steps from 0 to `end` starting with `dt`; gives the
    /// final states and the number of steps taken and rejected.
    pub fn integrate<M: Module>(
        &mut self,
        params: Value,
        mut states: Vec<Vec<f64>>,
        end: f64,
        mut dt: f64,
    ) -> Res<(Vec<Vec<f64>>, usize, usize)> {
        let mut m = Loaded::<M>::new(params)?;
        let sys = self.time_system();
        m.run(
            "init",
            json!({"t0": 0.0, "t_end": end, "dt0": dt}),
            vec![("system", sys)],
        )?;
        self.taken.clear();
        let (mut t, mut n, mut rejected) = (0.0, 0, 0);
        while t < end * (1.0 - 1e-12) {
            let p = json!({"t": t, "dt": dt, "t_next_output": end, "t_end": end});
            let (new, r) = self.step(&mut m, p, &states)?;
            if r["status"] == "accepted" {
                let taken = r["dt_taken"].as_f64().expect("dt_taken");
                assert!(taken > 0.0 && taken <= dt * (1.0 + 1e-9), "{taken} of {dt}");
                t += taken;
                self.taken.push(taken);
                states = new;
                n += 1;
            } else {
                rejected += 1;
                assert!(rejected < 1000, "too many rejected steps");
            }
            dt = r["dt_next"].as_f64().unwrap_or(dt);
        }
        assert!((t - end).abs() < 1e-9 * end, "stopped at {t}");
        Ok((states, n, rejected))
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

    #[test]
    fn a_module_says_who_it_is_and_which_methods_it_lacks() {
        let mut m = Loaded::<Scale>::new(json!({})).unwrap();
        let mut ask = |method: &str| {
            let none: Services<'_> = &mut |n, _| panic!("service {n}");
            m.call(method, json!({"kernel_api": "1.0"}), vec![], none)
        };
        let a = ask("initialize").unwrap().json;
        assert_eq!(a["module"], "fem.ref.tested");
        assert_eq!(a["version"], "1.2.3");
        assert_eq!(a["interface"], "linalg/1");
        assert_eq!(ask("shutdown").unwrap().json, json!({}));
        let e = ask("dance").unwrap_err();
        assert_eq!(e.code.as_str(), codes::MODULE_NOT_IMPLEMENTED.0);
    }
}
