//! Calls on disk, to make them again: `objects/` of a run folder has every
//! call with `[diagnostics] keep_intermediates`, and `bad/` the one that
//! ended a run because its module stopped (D-141).
//!
//! `calls.jsonl` has one [`Kept`] per line, in the order in which the calls
//! ended. Objects are files named by their content, so one that many calls
//! share is written once.

use std::collections::{BTreeMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use fem_ids::{CallId, codes};
use fem_pxf::PxfObject;
use fem_schema::ErrorObject;
use fem_shm::Allocator;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::services::ObjTable;

/// The list of calls in a folder.
pub const CALLS: &str = "calls.jsonl";

/// One call as it was made and answered.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Kept {
    /// Its number in the run.
    pub call: u64,
    /// The call it was nested in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<u64>,
    /// Number of the module's instance in the run.
    pub instance: u32,
    /// `id@version` of the module.
    pub module: String,
    /// The slot: `mesh`, `linalg.default`.
    pub slot: String,
    /// The stage that made it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    /// `run`, or a lifecycle method.
    pub method: String,
    /// The operation of a `run`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation: Option<String>,
    /// All params.
    pub params: Map<String, Value>,
    /// The cores it was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cores: Option<u32>,
    /// Input ports and the files of their objects.
    pub inputs: Vec<(String, String)>,
    /// The output ports asked for, with their types.
    pub ports: Vec<(String, String)>,
    /// What came out.
    pub outputs: Vec<(String, String)>,
    /// The JSON result.
    #[serde(default)]
    pub result: Value,
    /// The error instead of a result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorObject>,
    /// What the module asked of the kernel during the call, in order.
    pub services: Vec<Asked>,
    /// False when the answers of the services were not kept.
    pub whole: bool,
}

/// One request of a module and the answer it got.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Asked {
    /// The service.
    pub service: String,
    /// Its result, with the ids its objects had in the run.
    #[serde(default)]
    pub result: Value,
    /// The error instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorObject>,
    /// Object ids in the result and their files.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub objects: BTreeMap<String, String>,
}

fn io(path: &Path, e: impl std::fmt::Display) -> ErrorObject {
    ErrorObject::new(codes::PXF_IO, format!("{}: {e}", path.display()))
}

/// Writes calls to a folder.
#[derive(Debug)]
pub struct Recorder {
    dir: PathBuf,
    calls: Mutex<Option<File>>,
}

impl Recorder {
    /// For the folder `dir`, made with the first call.
    pub fn new(dir: PathBuf) -> Recorder {
        Recorder {
            dir,
            calls: Mutex::new(None),
        }
    }

    /// The folder.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Keeps an object and returns the name of its file.
    pub fn object(&self, o: &PxfObject) -> Result<String, ErrorObject> {
        let name = format!("{}.h5", &o.content_hash().to_hex()[..32]);
        let path = self.dir.join(&name);
        if !path.exists() {
            std::fs::create_dir_all(&self.dir).map_err(|e| io(&self.dir, e))?;
            fem_pxf::hdf5::write(o, &path, &Default::default())
                .map_err(|e| ErrorObject::new(e.code(), format!("{}: {e}", path.display())))?;
        }
        Ok(name)
    }

    /// The same for a list of ports.
    pub fn ports(
        &self,
        list: &[(String, Arc<PxfObject>)],
    ) -> Result<Vec<(String, String)>, ErrorObject> {
        let one = |(p, o): &(String, Arc<PxfObject>)| Ok((p.clone(), self.object(o)?));
        list.iter().map(one).collect()
    }

    /// Adds a call to the list.
    pub fn call(&self, k: &Kept) -> Result<(), ErrorObject> {
        let path = self.dir.join(CALLS);
        let mut file = self.calls.lock().unwrap_or_else(|e| e.into_inner());
        if file.is_none() {
            std::fs::create_dir_all(&self.dir).map_err(|e| io(&self.dir, e))?;
            let new = OpenOptions::new().create(true).append(true).open(&path);
            *file = Some(new.map_err(|e| io(&path, e))?);
        }
        let f = file.as_mut().expect("just opened");
        let line = serde_json::to_string(k).map_err(|e| io(&path, e))?;
        writeln!(f, "{line}").map_err(|e| io(&path, e))
    }
}

/// The calls kept in `dir`, by their numbers.
pub fn read_calls(dir: &Path) -> Result<Vec<Kept>, ErrorObject> {
    let path = dir.join(CALLS);
    let f = File::open(&path).map_err(|e| io(&path, e))?;
    let mut all = Vec::new();
    for l in BufReader::new(f).lines() {
        let l = l.map_err(|e| io(&path, e))?;
        // A run that was killed may have left half a line.
        match serde_json::from_str::<Kept>(&l) {
            Ok(k) => all.push(k),
            Err(e) => tracing::warn!(target: "host", "{}: {e}", path.display()),
        }
    }
    all.sort_by_key(|k| k.call);
    Ok(all)
}

/// An object of a call.
pub fn read_object(
    dir: &Path,
    name: &str,
    alloc: &Allocator,
) -> Result<Arc<PxfObject>, ErrorObject> {
    let path = dir.join(name);
    let o = fem_pxf::hdf5::read(&path, alloc);
    o.map(Arc::new)
        .map_err(|e| ErrorObject::new(e.code(), format!("{}: {e}", path.display())))
}

/// The answers a replayed call gets instead of those of the kernel.
#[derive(Debug, Default)]
pub struct Answers {
    dir: PathBuf,
    left: Mutex<VecDeque<Asked>>,
}

impl Answers {
    /// From the folder of the calls.
    pub fn new(dir: PathBuf) -> Answers {
        Answers {
            dir,
            left: Mutex::default(),
        }
    }

    /// The answers for the call that comes next.
    pub fn next_call(&self, k: &Kept) {
        *self.left.lock().unwrap_or_else(|e| e.into_inner()) = k.services.clone().into();
    }

    /// The answer to a request, with its objects put in `objects`.
    pub(crate) fn answer(
        &self,
        service: &str,
        call: CallId,
        alloc: &Allocator,
        objects: &Mutex<ObjTable>,
    ) -> Result<Value, ErrorObject> {
        let next = self
            .left
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front();
        let other =
            |m: String| ErrorObject::new(codes::REPLAY_DIFFERS, m).with_detail("call", call.0);
        let Some(mut a) = next else {
            return Err(other(format!(
                "the module asks for {service}, and the run has no more answers for this call"
            ))
            .with_hint("the module does something else than in the run, or only its inputs were kept: run the problem with --keep-intermediates"));
        };
        if a.service != service {
            return Err(other(format!(
                "the module asks for {service}, where it asked for {} in the run",
                a.service
            )));
        }
        if let Some(e) = a.error {
            return Err(e);
        }
        let mut ids = BTreeMap::new();
        for (id, file) in &a.objects {
            let o = read_object(&self.dir, file, alloc)?;
            let new = objects.lock().unwrap_or_else(|e| e.into_inner()).put(o);
            ids.insert(id.as_str(), new);
        }
        rename(&mut a.result, &ids);
        Ok(a.result)
    }
}

/// Gives the objects a result names their new ids.
fn rename(v: &mut Value, ids: &BTreeMap<&str, String>) {
    match v {
        Value::String(s) => {
            if let Some(new) = ids.get(s.as_str()) {
                *s = new.clone();
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| rename(x, ids)),
        Value::Object(m) => m.values_mut().for_each(|x| rename(x, ids)),
        _ => {}
    }
}
