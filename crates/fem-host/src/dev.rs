//! Dev mode for the author of a module (D-023): the protocol trace, and the
//! stamp that tells whether the files of a running module changed, so that
//! [`crate::Host`] starts it again.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use fem_pxf::PxfObject;
use serde_json::{Map, Value, json};

use crate::registry::ModuleRecord;

/// The trace of an instance, in its folder of the run folder.
pub const TRACE_FILE: &str = "protocol.jsonl";

/// How often the files of a module are looked at.
const LOOK: Duration = Duration::from_millis(200);

/// Every message between the kernel and one instance, a JSON object a line.
/// Objects are there with their type and arrays, not their numbers.
#[derive(Debug)]
pub struct Trace {
    file: Mutex<std::fs::File>,
    start: Instant,
}

impl Trace {
    /// Goes on in `dir/protocol.jsonl`.
    pub fn open(dir: &Path) -> std::io::Result<Trace> {
        std::fs::create_dir_all(dir)?;
        let mut o = std::fs::OpenOptions::new();
        let file = o.create(true).append(true).open(dir.join(TRACE_FILE))?;
        Ok(Trace {
            file: Mutex::new(file),
            start: Instant::now(),
        })
    }

    /// One message. `body` has `method` and `params`, `result` or `error`.
    pub fn write(&self, from: &str, call: u64, body: Value) {
        let mut line = Map::new();
        line.insert("t".into(), json!(self.start.elapsed().as_secs_f64()));
        line.insert("call".into(), json!(call));
        line.insert("from".into(), json!(from));
        if let Value::Object(m) = body {
            line.extend(m);
        }
        let text = Value::Object(line).to_string() + "\n";
        let mut f = self.file.lock().unwrap_or_else(|e| e.into_inner());
        // A trace that cannot be written must not stop a run.
        let _ = f.write_all(text.as_bytes());
    }
}

/// What an object looks like in the trace.
pub(crate) fn sketch(o: &PxfObject) -> Value {
    let arrays = o.arrays().iter().map(|(k, a)| {
        let (d, s) = (a.meta().dtype.name(), a.shape());
        (k.to_string(), json!(format!("{d}{s:?}")))
    });
    let arrays: Map<String, Value> = arrays.collect();
    json!({"type": o.object_type(), "arrays": arrays})
}

/// The same for ports.
pub(crate) fn sketches(ports: &[(String, Arc<PxfObject>)]) -> Value {
    let all = ports.iter().map(|(p, o)| (p.clone(), sketch(o)));
    Value::Object(all.collect())
}

/// The files of a module: how many, their size, the newest.
type Seen = (u64, u64, Option<SystemTime>);

/// Tells when the files of a module are not those it was started from.
#[derive(Debug)]
pub(crate) struct Stamp {
    root: PathBuf,
    /// What its manifest starts or loads from a folder that is skipped: a
    /// C++ module is built into `build/`.
    built: Vec<PathBuf>,
    state: Mutex<(Seen, Instant)>,
}

impl Stamp {
    pub(crate) fn of(rec: &ModuleRecord) -> Stamp {
        let drivers = rec.drivers().iter();
        let files = drivers.flat_map(|d| d.library.iter().chain(d.command.first()));
        let skipped = |f: &&String| {
            let mut parts = Path::new(f.as_str()).components();
            parts.any(|c| is_made(&c.as_os_str().to_string_lossy()))
        };
        let built: Vec<_> = files.filter(skipped).map(|f| rec.root.join(f)).collect();
        Stamp {
            state: Mutex::new((look(&rec.root, &built), Instant::now())),
            root: rec.root.clone(),
            built,
        }
    }

    /// Whether they changed since the last time this said so.
    pub(crate) fn changed(&self) -> bool {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.1.elapsed() < LOOK {
            return false;
        }
        let now = look(&self.root, &self.built);
        let changed = now != s.0;
        *s = (now, Instant::now());
        changed
    }
}

/// Folders that tools fill, not the author: a run of `pytest` next to
/// `fem run --dev` is no change of the module.
fn is_made(name: &str) -> bool {
    const MADE: [&str; 7] = [
        ".git",
        ".fem",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "build",
    ];
    MADE.contains(&name) || name.ends_with(".egg-info")
}

fn look(root: &Path, built: &[PathBuf]) -> Seen {
    built.iter().fold(seen(root), |all, f| match f.metadata() {
        Ok(m) => add(all, (1, m.len(), m.modified().ok())),
        Err(_) => all,
    })
}

fn add(a: Seen, b: Seen) -> Seen {
    (a.0 + b.0, a.1 + b.1, a.2.max(b.2))
}

fn seen(root: &Path) -> Seen {
    let mut all: Seen = (0, 0, None);
    let Ok(dir) = std::fs::read_dir(root) else {
        return all;
    };
    for e in dir.flatten() {
        let name = e.file_name();
        let Ok(meta) = e.metadata() else { continue };
        // A file called `build` may be a script of the author's.
        if meta.is_dir() && is_made(&name.to_string_lossy()) {
            continue;
        }
        let one = match meta.is_dir() {
            true => seen(&e.path()),
            false => (1, meta.len(), meta.modified().ok()),
        };
        all = add(all, one);
    }
    all
}
