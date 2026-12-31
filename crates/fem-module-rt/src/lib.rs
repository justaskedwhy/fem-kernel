//! What the reference modules in `modules/` share. A module is a Rust type
//! with a [`Module::run`] method; [`export_module!`] puts it behind the C
//! ABI of `fem_module.h` (tier T2), so the kernel loads it like any other
//! compiled module.
//!
//! ```ignore
//! #[derive(Default)]
//! struct Scale;
//!
//! impl Module for Scale {
//!     fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
//!         let x = cx.input("x")?.f64("values")?;
//!         let y: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();
//!         Ok(Reply::new().output("y", Out::vector(y)))
//!     }
//! }
//! fem_module_rt::export_module!(Scale);
//! ```
//!
//! This is internal to the reference modules, not an SDK (those are M5).

// Module errors are ErrorObjects, the wire type of every boundary (D-096).
#![allow(clippy::result_large_err)]

pub mod abi;
mod object;
pub mod testing;

use std::collections::BTreeMap;

pub use fem_ids::{ErrorCode, codes};
pub use fem_schema::ErrorObject;
pub use object::{CellNodes, DType, Obj, Out};
use serde_json::{Map, Value, json};

use crate::abi::HostCalls;

/// A module's result.
pub type Res<T> = Result<T, ErrorObject>;

/// One reference module.
pub trait Module: Default + Send + 'static {
    /// The slot's params, once before the first run.
    fn configure(&mut self, _params: &Value) -> Res<()> {
        Ok(())
    }

    /// One operation of the module's interface.
    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply>;

    /// Private state a resumed run needs, as `{"data": ..}` or
    /// `{"base64": ".."}`; empty when there is none (D-035).
    fn checkpoint(&mut self) -> Res<Value> {
        Ok(Value::Object(Map::new()))
    }

    /// Takes back what [`checkpoint`](Module::checkpoint) gave.
    fn restore(&mut self, _state: &Value) -> Res<()> {
        Ok(())
    }
}

/// Asks the kernel whether a long loop should end. Copied into the loops
/// of a module, so that a call ends well within the 2 s the conformance
/// tests allow.
#[derive(Copy, Clone)]
pub struct Stop<'a>(Option<&'a dyn HostCalls>);

impl std::fmt::Debug for Stop<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Stop")
    }
}

impl Stop<'_> {
    /// Never stops, for tests of a loop alone.
    pub const NEVER: Stop<'static> = Stop(None);

    /// `runtime.cancelled` when the kernel wants the call to end.
    pub fn check(self) -> Res<()> {
        match self.0 {
            Some(h) if h.is_cancelled() => Err(fail(
                codes::RUNTIME_CANCELLED,
                "the kernel asked the call to end",
            )),
            _ => Ok(()),
        }
    }

    /// [`check`](Stop::check) in step `i` of a loop of cheap steps: every
    /// 1024th one asks.
    pub fn at(self, i: usize) -> Res<()> {
        if i % 1024 == 0 { self.check() } else { Ok(()) }
    }
}

/// An error with a code of the catalog.
pub fn fail(code: fem_ids::ErrorCode, msg: impl Into<String>) -> ErrorObject {
    ErrorObject::new(code, msg)
}

/// The error for an operation the module does not have.
pub fn no_operation(operation: &str) -> ErrorObject {
    fail(
        codes::MODULE_NOT_IMPLEMENTED,
        format!("no operation `{operation}`"),
    )
}

/// The error for a parameter the module cannot use.
pub fn bad_param(key: &str, why: impl std::fmt::Display) -> ErrorObject {
    let mut e = fail(codes::HOST_MODULE_ERROR, format!("params.{key}: {why}"));
    e.category = fem_ids::Category::InvalidParams.into();
    e
}

/// One call: its params, its input objects and the kernel's services.
pub struct Cx<'a> {
    params: Map<String, Value>,
    inputs: BTreeMap<String, Obj<'a>>,
    host: &'a dyn HostCalls,
}

impl std::fmt::Debug for Cx<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cx")
            .field("params", &self.params)
            .field("inputs", &self.inputs.keys())
            .finish()
    }
}

impl<'a> Cx<'a> {
    /// Params of the call without `inputs`, `outputs` and `operation`.
    pub fn params(&self) -> &Map<String, Value> {
        &self.params
    }

    /// One param, or `null`.
    pub fn param(&self, key: &str) -> &Value {
        self.params.get(key).unwrap_or(&Value::Null)
    }

    /// A number param.
    pub fn number(&self, key: &str) -> Res<f64> {
        self.param(key)
            .as_f64()
            .ok_or_else(|| bad_param(key, "a number is required"))
    }

    /// An input object.
    pub fn input(&self, port: &str) -> Res<&Obj<'a>> {
        self.inputs.get(port).ok_or_else(|| {
            let mut e = fail(codes::HOST_MODULE_ERROR, format!("no input `{port}`"));
            e.category = fem_ids::Category::InvalidInput.into();
            e
        })
    }

    /// An input object the caller may leave out.
    pub fn input_opt(&self, port: &str) -> Option<&Obj<'a>> {
        self.inputs.get(port)
    }

    /// Names of the inputs given.
    pub fn input_names(&self) -> impl Iterator<Item = &str> {
        self.inputs.keys().map(String::as_str)
    }

    /// Calls a kernel service (it must be in `[requires.services]`).
    pub fn service(&self, name: &str, args: Value) -> Res<Value> {
        self.host.service(name, &args)
    }

    /// Calls a service that answers with one object and gives its id.
    pub fn object(&self, name: &str, args: Value) -> Res<String> {
        let v = self.host.service(name, &args)?;
        reference(&v).ok_or_else(|| {
            fail(
                codes::HOST_MODULE_ERROR,
                format!("{name} answered without an object: {v}"),
            )
        })
    }

    /// Calls a service and copies one f64 array of its result object.
    pub fn read(&self, name: &str, args: Value, path: &str) -> Res<Vec<f64>> {
        self.host.read(name, &args, path)
    }

    /// Sends a batch of service calls (D-098).
    pub fn batch(&self, batch: Value) -> Res<Value> {
        self.host.batch(&batch)
    }

    /// Gives an object to the kernel in a service argument.
    pub fn share(&self, out: Out) -> Res<Value> {
        Ok(json!({ "header": out.write(self.host)? }))
    }

    /// The check for long loops.
    pub fn stop(&self) -> Stop<'a> {
        Stop(Some(self.host))
    }

    /// Logs at info level.
    pub fn info(&self, msg: &str) {
        self.host.log(2, msg);
    }

    /// Logs a warning.
    pub fn warn(&self, msg: &str) {
        self.host.log(1, msg);
    }
}

/// The `obj:<n>` id in a service result.
pub fn reference(v: &Value) -> Option<String> {
    v.get("ref").and_then(Value::as_str).map(str::to_string)
}

#[derive(Debug)]
enum Port {
    New(Out),
    Kernel(String),
}

/// What an operation answers.
#[derive(Debug, Default)]
pub struct Reply {
    result: Map<String, Value>,
    outputs: Vec<(String, Port)>,
    warnings: Vec<Value>,
}

impl Reply {
    /// An empty answer.
    pub fn new() -> Reply {
        Reply::default()
    }

    /// Adds an output object.
    pub fn output(mut self, port: &str, out: Out) -> Reply {
        self.outputs.push((port.into(), Port::New(out)));
        self
    }

    /// Adds an object the kernel already holds (`obj:<n>` from a service).
    pub fn kernel_object(mut self, port: &str, id: impl Into<String>) -> Reply {
        self.outputs.push((port.into(), Port::Kernel(id.into())));
        self
    }

    /// Adds a plain JSON result.
    pub fn value(mut self, key: &str, v: impl Into<Value>) -> Reply {
        self.result.insert(key.into(), v.into());
        self
    }

    /// Adds a warning, which the run's report shows.
    pub fn warning(mut self, code: fem_ids::ErrorCode, message: impl Into<String>) -> Reply {
        self.warnings
            .push(json!({"code": code.as_str(), "message": message.into()}));
        self
    }

    pub(crate) fn write(self, host: &dyn HostCalls) -> Res<Value> {
        let mut m = self.result;
        let mut outs = Map::new();
        for (port, p) in self.outputs {
            let v = match p {
                Port::New(o) => {
                    let ty = o.object_type().to_string();
                    json!({"type": ty, "schema": "1.0", "header": o.write(host)?})
                }
                Port::Kernel(id) => json!({ "ref": id }),
            };
            outs.insert(port, v);
        }
        if !outs.is_empty() {
            m.insert("outputs".into(), Value::Object(outs));
        }
        if !self.warnings.is_empty() {
            m.insert("warnings".into(), Value::Array(self.warnings));
        }
        Ok(Value::Object(m))
    }
}
