//! Transport errors, each with its catalog code ("Modules, transport and
//! services").

use fem_ids::{Category, ErrorCode, ModuleId, codes};
use fem_pxf::PxfError;

/// Shorthand for results of this crate.
pub type Result<T> = std::result::Result<T, TransportError>;

/// Everything that can go wrong talking to a module process.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TransportError {
    /// The command would not start.
    #[error("module {module}: command {command:?} would not start: {msg}")]
    Spawn {
        /// The module.
        module: ModuleId,
        /// The command line from the manifest.
        command: Vec<String>,
        /// The OS error.
        msg: String,
    },
    /// The process died or closed its socket.
    #[error("module {module} stopped ({}){}", how(*code, *signal), said(stderr))]
    Closed {
        /// The module.
        module: ModuleId,
        /// Exit code, when it exited normally.
        code: Option<i32>,
        /// Signal, when it was killed by one.
        signal: Option<i32>,
        /// The last lines it wrote to stderr (at most 20).
        stderr: Vec<String>,
    },
    /// A frame longer than the limit (16 MiB).
    #[error("frame of {len} bytes is over the {max} byte limit")]
    FrameTooLarge {
        /// Length announced or built.
        len: usize,
        /// The limit.
        max: usize,
    },
    /// A frame that is not JSON or not a JSON-RPC message.
    #[error("bad message: {msg}; bytes: {bytes}")]
    BadMessage {
        /// What is wrong.
        msg: String,
        /// The start of the frame, for the log.
        bytes: String,
    },
    /// The optional per-call deadline passed (D-081: no default).
    #[error("module {module}: no reply within {after_s} s")]
    Timeout {
        /// The module.
        module: ModuleId,
        /// The deadline in seconds.
        after_s: f64,
    },
    /// A memory descriptor could not be passed.
    #[error("passing a memory descriptor failed: {0}")]
    FdPass(String),
    /// A T0 program exited with an error.
    #[error("T0 command `{}` failed ({}){}", command.join(" "), how(*code, None), said(stderr))]
    T0Failed {
        /// The command line.
        command: Vec<String>,
        /// Its exit code.
        code: Option<i32>,
        /// The last lines it wrote to stderr.
        stderr: Vec<String>,
    },
    /// A T0 program finished without writing an output it should have.
    #[error("T0 output {port:?} missing: {path}")]
    T0MissingOutput {
        /// The output port.
        port: String,
        /// The file that should be there.
        path: String,
    },
    /// Reading or writing a PXF file (T0) failed.
    #[error(transparent)]
    Pxf(#[from] PxfError),
}

impl TransportError {
    /// The catalog code.
    pub fn code(&self) -> ErrorCode {
        match self {
            TransportError::Spawn { .. } => codes::TRANSPORT_SPAWN,
            TransportError::Closed { .. } => codes::TRANSPORT_CLOSED,
            TransportError::FrameTooLarge { .. } => codes::TRANSPORT_FRAME_TOO_LARGE,
            TransportError::BadMessage { .. } => codes::TRANSPORT_BAD_MESSAGE,
            TransportError::Timeout { .. } => codes::TRANSPORT_TIMEOUT,
            TransportError::FdPass(_) => codes::TRANSPORT_FD_PASS,
            TransportError::T0Failed { .. } => codes::TRANSPORT_T0_FAILED,
            TransportError::T0MissingOutput { .. } => codes::TRANSPORT_T0_MISSING_OUTPUT,
            TransportError::Pxf(e) => e.code(),
        }
    }

    /// The category of the code.
    pub fn category(&self) -> Category {
        self.code().category().unwrap_or(Category::Internal)
    }

    /// The error as the spec's ErrorObject.
    pub fn to_error_object(&self) -> fem_schema::ErrorObject {
        fem_schema::ErrorObject::new(self.code(), self.to_string())
    }

    pub(crate) fn bad(msg: impl Into<String>, bytes: &[u8]) -> TransportError {
        let n = bytes.len().min(200);
        TransportError::BadMessage {
            msg: msg.into(),
            bytes: String::from_utf8_lossy(&bytes[..n]).into_owned(),
        }
    }
}

/// How a process ended.
fn how(code: Option<i32>, signal: Option<i32>) -> String {
    let name = |s| match s {
        4 => " (illegal instruction)",
        6 => " (abort)",
        7 => " (bus error)",
        8 => " (arithmetic error)",
        9 => " (killed, often for lack of memory)",
        11 => " (segmentation fault)",
        15 => " (terminated)",
        _ => "",
    };
    match (code, signal) {
        (_, Some(s)) => format!("signal {s}{}", name(s)),
        (Some(c), _) => format!("exit code {c}"),
        _ => "it closed the connection".into(),
    }
}

/// What a process wrote last.
fn said(stderr: &[String]) -> String {
    match stderr {
        [] => " and wrote nothing to stderr".into(),
        l => format!("; its last lines on stderr:\n{}", l.join("\n")),
    }
}
