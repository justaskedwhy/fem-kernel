//! T0: file-based modules (spec, driver tiers). Inputs are written as HDF5
//! files in a call folder, the module's command runs with placeholders
//! filled in, and the outputs are read back.
//!
//! Call folder layout:
//!
//! ```text
//! <dir>/request.json        the same params a T1 run call carries
//! <dir>/in/<port>.h5        one file per input
//! <dir>/out/<port>.h5       one file per output, written by the module
//! <dir>/response.json       optional: metrics and warnings
//! ```
//!
//! Placeholders in the command: `{dir}`, `{request}`, `{response}`,
//! `{input}` (the `in` folder), `{output}` (the `out` folder),
//! `{input.<port>}` and `{output.<port>}` (one file).

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;

use fem_pxf::hdf5::{self, H5Options};
use fem_pxf::{PxfError, PxfObject};
use fem_shm::Allocator;
use serde_json::Value;
use tokio::process::Command;

use crate::group::Group;
use crate::process::{Tail, capture, join_logs};
use crate::{Result, TransportError};

/// One T0 call.
#[derive(Clone, Debug)]
pub struct T0Call {
    /// The module, for messages.
    pub module: fem_ids::ModuleId,
    /// Program and arguments, with placeholders.
    pub command: Vec<String>,
    /// The call folder (inside the run folder, D-061).
    pub dir: PathBuf,
    /// Written to `request.json`.
    pub params: Value,
    /// Input ports and their objects.
    pub inputs: Vec<(String, Arc<PxfObject>)>,
    /// Output ports the module must write.
    pub outputs: Vec<String>,
    /// Output ports it may write: read when their file is there, with the
    /// later objects of a list port (`<port>[1].h5`, ...).
    pub optional: Vec<String>,
    /// Extra environment.
    pub env: Vec<(String, String)>,
}

/// What a T0 call gave back.
#[derive(Debug)]
pub struct T0Output {
    /// Output ports and their objects, in the order asked.
    pub outputs: Vec<(String, PxfObject)>,
    /// `response.json`, if the module wrote one.
    pub response: Option<Value>,
}

fn io(path: &Path, e: std::io::Error) -> TransportError {
    TransportError::Pxf(PxfError::Io {
        path: path.display().to_string(),
        message: e.to_string(),
    })
}

/// Fills the placeholders of one argument.
pub fn fill(arg: &str, call: &T0Call) -> String {
    let d = &call.dir;
    let mut s = arg
        .replace("{dir}", &d.display().to_string())
        .replace("{request}", &d.join("request.json").display().to_string())
        .replace("{response}", &d.join("response.json").display().to_string());
    for (p, _) in &call.inputs {
        s = s.replace(
            &format!("{{input.{p}}}"),
            &d.join("in").join(format!("{p}.h5")).display().to_string(),
        );
    }
    for p in call.outputs.iter().chain(&call.optional) {
        s = s.replace(
            &format!("{{output.{p}}}"),
            &d.join("out").join(format!("{p}.h5")).display().to_string(),
        );
    }
    s.replace("{input}", &d.join("in").display().to_string())
        .replace("{output}", &d.join("out").display().to_string())
}

/// Runs one T0 call to the end and reads its outputs. Run it on the I/O
/// threads; the HDF5 reads and writes block briefly.
pub async fn run(call: &T0Call, alloc: &Allocator) -> Result<T0Output> {
    let indir = call.dir.join("in");
    let outdir = call.dir.join("out");
    std::fs::create_dir_all(&indir).map_err(|e| io(&indir, e))?;
    std::fs::create_dir_all(&outdir).map_err(|e| io(&outdir, e))?;
    let req = call.dir.join("request.json");
    std::fs::write(
        &req,
        serde_json::to_vec_pretty(&call.params).expect("serializes"),
    )
    .map_err(|e| io(&req, e))?;
    for (port, obj) in &call.inputs {
        let opts = H5Options {
            name: Some(port.clone()),
            ..H5Options::default()
        };
        hdf5::write(obj, &indir.join(format!("{port}.h5")), &opts)?;
    }
    let argv: Vec<String> = call.command.iter().map(|a| fill(a, call)).collect();
    let (program, args) = argv.split_first().ok_or_else(|| TransportError::T0Failed {
        command: call.command.clone(),
        code: None,
        stderr: vec!["empty command".into()],
    })?;
    let spawn_err = |e: std::io::Error| TransportError::Spawn {
        module: call.module.clone(),
        command: argv.clone(),
        msg: e.to_string(),
    };
    let mut child = Command::new(program)
        .args(args)
        .current_dir(&call.dir)
        .envs(call.env.iter().map(|(k, v)| (k, v)))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .process_group(0)
        .spawn()
        .map_err(spawn_err)?;
    // Ends what the module started, also when the call is given up.
    let mut group = Group::of(child.id());
    let tail = Tail::default();
    let mut logs = Vec::new();
    if let Some(out) = child.stdout.take() {
        logs.push(capture(call.module.clone(), "stdout", out, None));
    }
    if let Some(err) = child.stderr.take() {
        let tail = Some(tail.clone());
        logs.push(capture(call.module.clone(), "stderr", err, tail));
    }
    let status = child.wait().await.map_err(spawn_err)?;
    group.end();
    join_logs(&mut logs).await;
    if !status.success() {
        let tail = tail.lock().unwrap_or_else(|p| p.into_inner());
        return Err(TransportError::T0Failed {
            command: argv,
            code: status.code(),
            stderr: tail.iter().cloned().collect(),
        });
    }
    let mut outputs = Vec::new();
    for port in &call.outputs {
        let path = outdir.join(format!("{port}.h5"));
        if !path.exists() {
            return Err(TransportError::T0MissingOutput {
                port: port.clone(),
                path: path.display().to_string(),
            });
        }
        outputs.push((port.clone(), hdf5::read(&path, alloc)?));
    }
    for port in &call.optional {
        for i in 0.. {
            let name = match i {
                0 => port.clone(),
                _ => format!("{port}[{i}]"),
            };
            let path = outdir.join(format!("{name}.h5"));
            if !path.exists() {
                break;
            }
            outputs.push((name, hdf5::read(&path, alloc)?));
        }
    }
    let resp = call.dir.join("response.json");
    let response = match std::fs::read(&resp) {
        Ok(b) => {
            Some(serde_json::from_slice(&b).map_err(|e| TransportError::bad(e.to_string(), &b))?)
        }
        Err(_) => None,
    };
    Ok(T0Output { outputs, response })
}
