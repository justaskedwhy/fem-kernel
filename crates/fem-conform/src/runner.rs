//! Selects the tests, runs them in a process of their own when it can, and
//! writes the report.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use fem_host::{ModuleRecord, Origin, registry};
use fem_ids::codes;
use fem_schema::{ConformanceReport, ErrorObject};
use serde_json::{Value, json};

use crate::ctx::{Ctx, Stop};
use crate::{Level, Test, TestResult, suites};

/// Time a test may take.
pub const TEST_TIMEOUT: Duration = Duration::from_secs(30);

/// What to test and how.
#[derive(Clone, Debug)]
pub struct Options {
    /// The module's folder.
    pub module: PathBuf,
    /// `Basic` or `Strict`.
    pub level: Level,
    /// The timings too.
    pub perf: bool,
    /// Only these tests; empty for all.
    pub only: Vec<String>,
    /// Folder for the calls of failed tests (`--keep`).
    pub keep: Option<PathBuf>,
    /// A program that runs [`worker`] when it is started with
    /// `<args> <file>`. Without one the tests run in this process, and a
    /// crash of a T2 module ends it.
    pub program: Option<(PathBuf, Vec<String>)>,
    /// Time a test may take before the worker is stopped.
    pub timeout: Duration,
}

impl Options {
    /// All tests of `level` in this process.
    pub fn new(module: impl Into<PathBuf>, level: Level) -> Options {
        Options {
            module: module.into(),
            level,
            perf: false,
            only: vec![],
            keep: None,
            program: None,
            timeout: TEST_TIMEOUT,
        }
    }

    fn selected(&self, ty: &str) -> Result<Vec<&'static Test>, ErrorObject> {
        let Some(suite) = suites::of(ty) else {
            let m = format!("there is no test suite for modules of type {ty}");
            return Err(ErrorObject::new(codes::HOST_MANIFEST, m));
        };
        let of = suites::common::TESTS.iter();
        let of = of.chain(suite.tests).chain(suites::hook::TESTS);
        let of = of.chain(suites::service::TESTS);
        let of: Vec<&Test> = of.collect();
        for id in &self.only {
            if !of.iter().any(|t| t.id == id) {
                let m = format!("no test {id} for modules of type {ty}");
                return Err(ErrorObject::new(codes::SCHEMA_INVALID, m)
                    .with_hint("`fem conform --list` lists the tests"));
            }
        }
        let wanted = |t: &&&Test| match self.only.is_empty() {
            false => self.only.iter().any(|id| t.id == id),
            true => t.level <= self.level || (self.perf && t.level == Level::Perf),
        };
        let mut v: Vec<&'static Test> = of.iter().filter(wanted).copied().collect();
        // Within a level the order of the suites.
        v.sort_by_key(|t| t.level);
        Ok(v)
    }
}

fn result(t: &Test, verdict: &str, seconds: f64) -> Value {
    json!({
        "id": t.id,
        "level": t.level.as_str(),
        "purpose": t.purpose,
        "verdict": verdict,
        "seconds": seconds,
    })
}

/// The message of an error with those of its causes and the hints.
fn text(e: &ErrorObject) -> String {
    let mut s = e.message.clone();
    if let Some(h) = &e.hint {
        s += &format!("\nhint: {}", h.as_str());
    }
    if let Some(c) = &e.cause {
        s += &format!("\ncaused by {}: {}", c.code.as_str(), text(c));
    }
    s
}

/// Runs one test and gives its entry of the report.
fn one(cx: &mut Ctx, t: &Test, keep: Option<&Path>) -> Value {
    cx.begin(t.id);
    let start = Instant::now();
    let r = match (t.needs)(cx) {
        Ok(()) => (t.run)(cx),
        Err(why) => Err(Stop::Skip(why)),
    };
    let seconds = start.elapsed().as_secs_f64();
    let mut v = match r {
        Ok(()) if t.level == Level::Perf => {
            let mut v = result(t, "info", seconds);
            v["metrics"] = json!(cx.metrics);
            v
        }
        Ok(()) => result(t, "pass", seconds),
        Err(Stop::Skip(why)) => {
            let mut v = result(t, "skip", seconds);
            v["message"] = why.into();
            v
        }
        Err(Stop::Fail(e)) => {
            let mut v = result(t, "fail", seconds);
            v["code"] = e.code.as_str().into();
            v["message"] = text(&e).into();
            if !e.details.is_empty() {
                v["details"] = json!(e.details);
            }
            if let Some(dir) = keep.map(|d| d.join(t.id)) {
                match cx.keep(&dir) {
                    Ok(()) => v["kept"] = dir.display().to_string().into(),
                    Err(e) => cx.warnings.push(format!("--keep {}: {e}", dir.display())),
                }
            }
            v
        }
    };
    if !cx.warnings.is_empty() {
        v["warnings"] = json!(cx.warnings);
    }
    if let Some((default, used)) = cx.loosened {
        v["tolerance"] = json!({"default": default, "used": used});
    }
    v
}

fn open(module: &Path) -> Result<ModuleRecord, ErrorObject> {
    // As the modules of the kernel, which are tested like all others: only
    // they may have ids starting with `fem.`, which is checked where a
    // module is installed.
    registry::load_module(module, Origin::Builtin)
}

fn context(rec: ModuleRecord) -> Result<Ctx, ErrorObject> {
    let suite = suites::of(&rec.module_type()).ok_or_else(|| {
        let m = format!("there is no test suite for {}", rec.module_type());
        ErrorObject::new(codes::HOST_MANIFEST, m)
    })?;
    Ctx::new(rec, suite.sample)
}

fn io(what: &str, e: impl std::fmt::Display) -> ErrorObject {
    ErrorObject::new(codes::PXF_IO, format!("{what}: {e}"))
}

/// The other side of [`Options::program`]: runs the tests of a job file.
pub fn worker(job: &Path) -> Result<(), ErrorObject> {
    let text = std::fs::read_to_string(job).map_err(|e| io("job file", e))?;
    let job: Value = serde_json::from_str(&text).map_err(|e| io("job file", e))?;
    let path = |k: &str| job[k].as_str().map(PathBuf::from);
    let (Some(module), Some(out)) = (path("module"), path("out")) else {
        return Err(io("job file", "no module or out"));
    };
    let mut out = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(out)
        .map_err(|e| io("worker", e))?;
    let mut say = |v: Value| writeln!(out, "{v}").map_err(|e| io("worker", e));
    let keep = path("keep");
    let mut cx = context(open(&module)?)?;
    for id in job["tests"].as_array().into_iter().flatten() {
        let Some(t) = id.as_str().and_then(crate::test) else {
            continue;
        };
        say(json!({"start": t.id}))?;
        let v = one(&mut cx, t, keep.as_deref());
        say(json!({"result": v}))?;
    }
    Ok(())
}

/// Kills the worker when the runner ends early.
struct Guard(Child);

impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Lines of the worker so far; a line without its end is left for later.
fn lines(out: &Path) -> Vec<Value> {
    let text = std::fs::read_to_string(out).unwrap_or_default();
    let whole = text.rfind('\n').map_or("", |n| &text[..n]);
    let v = whole.lines().filter_map(|l| serde_json::from_str(l).ok());
    v.collect()
}

/// Runs `tests` in worker processes, a new one after each test that takes
/// its process down.
fn apart(
    o: &Options,
    program: &Path,
    args: &[String],
    tests: &[&'static Test],
    on: &mut dyn FnMut(Value) -> Result<(), ErrorObject>,
) -> Result<(), ErrorObject> {
    let dir = tempfile::tempdir().map_err(|e| io("folder for the worker", e))?;
    let mut left = tests;
    let mut round = 0;
    while !left.is_empty() {
        round += 1;
        let (job, out) = (
            dir.path().join(format!("{round}.json")),
            dir.path().join(format!("{round}.jsonl")),
        );
        let ids: Vec<&str> = left.iter().map(|t| t.id).collect();
        let text = json!({"module": o.module, "tests": ids, "keep": o.keep, "out": out});
        std::fs::write(&job, text.to_string()).map_err(|e| io("job file", e))?;
        let child = Command::new(program)
            .args(args)
            .arg(&job)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()
            .map_err(|e| io(&program.display().to_string(), e))?;
        let mut child = Guard(child);
        let mut done = 0;
        let mut since = Instant::now();
        let mut running = false;
        loop {
            // Whether it ended comes first, so that no last line is missed.
            let ended = child.0.try_wait().map_err(|e| io("worker", e))?;
            for v in lines(&out).into_iter().skip(done) {
                done += 1;
                since = Instant::now();
                running = v.get("start").is_some();
                if let Some(r) = v.get("result") {
                    on(r.clone())?;
                    left = &left[1..];
                }
            }
            if left.is_empty() {
                break;
            }
            if let Some(status) = ended {
                // Before its first test: nothing a new worker does better.
                if !running {
                    let m = format!("the tests ended early ({status})");
                    return Err(ErrorObject::new(codes::TRANSPORT_CLOSED, m));
                }
                let m = format!("the module took its process down ({status})");
                on(lost(left[0], codes::TRANSPORT_CLOSED.0, &m, since))?;
                left = &left[1..];
                break;
            }
            if running && since.elapsed() > o.timeout {
                let m = format!("no end after {:?}", o.timeout);
                on(lost(left[0], codes::TRANSPORT_TIMEOUT.0, &m, since))?;
                left = &left[1..];
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    Ok(())
}

fn lost(t: &Test, code: &str, message: &str, since: Instant) -> Value {
    let mut v = result(t, "fail", since.elapsed().as_secs_f64());
    v["code"] = code.into();
    v["message"] = message.into();
    v
}

fn typed<T: serde::de::DeserializeOwned>(v: Value) -> Result<T, ErrorObject> {
    serde_json::from_value(v).map_err(|e| io("conformance report", e))
}

/// Tests a module. `on` sees each result when it is there.
pub fn run(o: &Options, on: &mut dyn FnMut(&TestResult)) -> Result<ConformanceReport, ErrorObject> {
    let rec = open(&o.module)?;
    let tests = o.selected(&rec.module_type())?;
    let started = fem_plan::runfolder::rfc3339();
    let mut results: Vec<Value> = Vec::new();
    let mut keep = |v: Value| -> Result<(), ErrorObject> {
        on(&typed(v.clone())?);
        results.push(v);
        Ok(())
    };
    match &o.program {
        Some((p, args)) => apart(o, p, args, &tests, &mut keep)?,
        None => {
            let mut cx = context(rec.clone())?;
            for t in &tests {
                keep(one(&mut cx, t, o.keep.as_deref()))?;
            }
        }
    }
    let passed = !results.iter().any(|r| r["verdict"] == "fail");
    typed(json!({
        "report_version": 1,
        "module": {
            "id": rec.id,
            "version": rec.version.to_string(),
            "type": rec.module_type(),
            "tree_hash": rec.hash.to_hex(),
        },
        "suite": registry::CONFORMANCE_SUITE,
        "fixtures": fem_fixtures::VERSION,
        "kernel": {
            "version": env!("CARGO_PKG_VERSION"),
            "kernel_api": fem_host::KERNEL_API,
        },
        "level": o.level.min(Level::Strict).as_str(),
        "started": started,
        "passed": passed,
        "complete": o.only.is_empty(),
        "tests": results,
    }))
}
