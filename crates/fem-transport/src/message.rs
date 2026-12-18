//! JSON-RPC 2.0 messages (spec, "Shared envelope"; schema
//! `schemas/msg/envelope/1.0.json`). Lenient on unknown fields (D-070).

use fem_ids::{Category, ErrorCode};
use fem_schema::ErrorObject;
use serde_json::{Map, Value, json};

use crate::{Result, TransportError};

/// A request id: the kernel uses numbers; a module may use strings.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Id {
    /// A number.
    Num(u64),
    /// A string.
    Str(String),
}

impl Id {
    fn to_json(&self) -> Value {
        match self {
            Id::Num(n) => json!(n),
            Id::Str(s) => json!(s),
        }
    }

    fn from_json(v: &Value) -> Option<Id> {
        match v {
            Value::Number(n) => n.as_u64().map(Id::Num),
            Value::String(s) => Some(Id::Str(s.clone())),
            _ => None,
        }
    }
}

/// A JSON-RPC error. `code` is one of the eight category numbers (D-096);
/// `data` is the spec's ErrorObject.
#[derive(Clone, Debug, PartialEq)]
pub struct RpcError {
    /// JSON-RPC number.
    pub code: i64,
    /// Short message.
    pub message: String,
    /// The ErrorObject, as sent.
    pub data: Option<Value>,
}

impl RpcError {
    /// An error with a catalog code: number from its category, ErrorObject
    /// in `data`.
    pub fn new(code: ErrorCode, message: impl Into<String>) -> RpcError {
        let message = message.into();
        let cat = code.category().unwrap_or(Category::Internal);
        let obj = ErrorObject::new(code, message.clone());
        RpcError {
            code: i64::from(cat.jsonrpc_code()),
            message,
            data: serde_json::to_value(obj).ok(),
        }
    }

    /// The standard JSON-RPC "method not found" (-32601).
    pub fn method_not_found(method: &str) -> RpcError {
        RpcError {
            code: -32601,
            message: format!("method {method:?} not found"),
            data: None,
        }
    }

    /// The ErrorObject in `data`, if it parses.
    pub fn error_object(&self) -> Option<ErrorObject> {
        self.data
            .as_ref()
            .and_then(|d| serde_json::from_value(d.clone()).ok())
    }

    /// The dotted error code in `data`, if any (e.g. `"solver.not_converged"`).
    pub fn error_code(&self) -> Option<String> {
        self.data
            .as_ref()
            .and_then(|d| d.get("code"))
            .and_then(Value::as_str)
            .map(str::to_string)
    }

    fn to_json(&self) -> Value {
        let mut m = Map::new();
        m.insert("code".into(), json!(self.code));
        m.insert("message".into(), json!(self.message));
        if let Some(d) = &self.data {
            m.insert("data".into(), d.clone());
        }
        Value::Object(m)
    }
}

/// One message on the wire.
#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    /// Asks for an answer.
    Request {
        /// Matches the response.
        id: Id,
        /// e.g. `"run"`, `"core.history.append"`.
        method: String,
        /// Always an object (empty when absent).
        params: Value,
    },
    /// Answers a request.
    Response {
        /// The request's id.
        id: Id,
        /// The result or the error.
        result: std::result::Result<Value, RpcError>,
    },
    /// No answer expected: logs, progress, `$/cancel`, `$/segment_open`.
    Notification {
        /// e.g. `"log"`.
        method: String,
        /// Always an object (empty when absent).
        params: Value,
    },
}

impl Message {
    /// A request with a numeric id.
    pub fn request(id: u64, method: &str, params: Value) -> Message {
        Message::Request {
            id: Id::Num(id),
            method: method.into(),
            params,
        }
    }

    /// A notification.
    pub fn notification(method: &str, params: Value) -> Message {
        Message::Notification {
            method: method.into(),
            params,
        }
    }

    /// The JSON form.
    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        m.insert("jsonrpc".into(), json!("2.0"));
        match self {
            Message::Request { id, method, params } => {
                m.insert("id".into(), id.to_json());
                m.insert("method".into(), json!(method));
                m.insert("params".into(), params.clone());
            }
            Message::Response { id, result } => {
                m.insert("id".into(), id.to_json());
                match result {
                    Ok(v) => m.insert("result".into(), v.clone()),
                    Err(e) => m.insert("error".into(), e.to_json()),
                };
            }
            Message::Notification { method, params } => {
                m.insert("method".into(), json!(method));
                m.insert("params".into(), params.clone());
            }
        }
        Value::Object(m)
    }

    /// The frame body (compact JSON).
    pub fn to_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(&self.to_json()).expect("JSON values serialize")
    }

    /// Parses a frame body.
    pub fn from_slice(bytes: &[u8]) -> Result<Message> {
        let v: Value = serde_json::from_slice(bytes)
            .map_err(|e| TransportError::bad(format!("not JSON: {e}"), bytes))?;
        Message::from_json(&v).map_err(|msg| TransportError::bad(msg, bytes))
    }

    /// Reads a JSON value as a message.
    pub fn from_json(v: &Value) -> std::result::Result<Message, String> {
        let o = v.as_object().ok_or("a message is a JSON object")?;
        if o.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Err("missing \"jsonrpc\": \"2.0\"".into());
        }
        let params = match o.get("params") {
            None | Some(Value::Null) => json!({}),
            Some(p @ Value::Object(_)) => p.clone(),
            Some(_) => return Err("params must be an object".into()),
        };
        let id = match o.get("id") {
            None | Some(Value::Null) => None,
            Some(i) => {
                Some(Id::from_json(i).ok_or("id must be a non-negative integer or a string")?)
            }
        };
        match (o.get("method"), id) {
            (Some(m), id) => {
                let method = m.as_str().ok_or("method must be a string")?.to_string();
                Ok(match id {
                    Some(id) => Message::Request { id, method, params },
                    None => Message::Notification { method, params },
                })
            }
            (None, Some(id)) => {
                let result = match (o.get("result"), o.get("error")) {
                    (Some(r), None) => Ok(r.clone()),
                    (None, Some(e)) => {
                        let code = e
                            .get("code")
                            .and_then(Value::as_i64)
                            .ok_or("error.code must be an integer")?;
                        let message = e
                            .get("message")
                            .and_then(Value::as_str)
                            .ok_or("error.message must be a string")?
                            .to_string();
                        Err(RpcError {
                            code,
                            message,
                            data: e.get("data").cloned(),
                        })
                    }
                    _ => return Err("a response has exactly one of result and error".into()),
                };
                Ok(Message::Response { id, result })
            }
            (None, None) => Err("neither a request, a response nor a notification".into()),
        }
    }
}
