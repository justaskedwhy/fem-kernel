//! The non-run commands of `fem` (LLD 14): modules, schema export, report,
//! view and version. fem-cli only parses the command line and prints; the
//! work is here so a library or a GUI can call the same functions.

use std::path::{Path, PathBuf};

use fem_host::{LockState, ModuleRecord, ModulesLock, Origin, Registry, SearchPath, UpdatePolicy};
use fem_ids::codes;
use fem_schema::{ErrorObject, Schema};
use serde_json::Value;

type Res<T> = Result<T, ErrorObject>;

/// The module search path of a project (D-087): `extra` (`--module-dir`),
/// `<project>/modules`, then, unless `isolated`, `~/.fem/modules`,
/// `FEM_MODULE_PATH` and the built-in folder.
pub fn search_path(project: &Path, extra: &[PathBuf], isolated: bool) -> SearchPath {
    if isolated {
        let mut dirs: Vec<_> = extra
            .iter()
            .map(|p| {
                let p = if p.is_absolute() {
                    p.clone()
                } else {
                    project.join(p)
                };
                (p, Origin::Extra)
            })
            .collect();
        dirs.push((project.join("modules"), Origin::Project));
        SearchPath { dirs }
    } else {
        SearchPath::standard(project, extra)
    }
}

/// Where the `fem modules` commands look.
#[derive(Clone, Debug)]
pub struct ModulesScope {
    /// The project folder (holds `modules/` and `modules.lock`).
    pub project: PathBuf,
    /// `--module-dir` folders.
    pub extra: Vec<PathBuf>,
    /// Only `extra` and `<project>/modules` (tests).
    pub isolated: bool,
}

impl ModulesScope {
    fn registry(&self) -> Result<Registry, Vec<ErrorObject>> {
        Registry::scan(&search_path(&self.project, &self.extra, self.isolated))
    }

    fn lock_path(&self) -> PathBuf {
        self.project.join(fem_host::LOCK_FILE)
    }

    fn lock(&self) -> Res<ModulesLock> {
        ModulesLock::load(&self.lock_path())
    }
}

/// One line of `fem modules list` / `verify`.
#[derive(Clone, Debug, PartialEq)]
pub struct ModuleRow {
    /// `id@version`.
    pub label: String,
    /// Module type.
    pub module_type: String,
    /// Where it was found (project, user, env, extra, builtin).
    pub origin: String,
    /// Its folder.
    pub root: PathBuf,
    /// First 12 hex digits of the tree hash.
    pub hash: String,
    /// `ok`, `unpinned`, `not conformant`, or the lock error.
    pub lock: String,
    /// The lock error, if any (`verify` fails on it).
    pub error: Option<ErrorObject>,
}

fn row(rec: &ModuleRecord, lock: &ModulesLock) -> ModuleRow {
    let (state, error) = match fem_host::check_lock(lock, rec, UpdatePolicy::Locked) {
        Ok(LockState::Ok) => ("ok".to_string(), None),
        Ok(LockState::Unpinned) => ("unpinned".to_string(), None),
        Ok(LockState::NotConformant) => ("pinned, no conformance record".to_string(), None),
        Err(e) => (format!("error [{}]", e.code.as_str()), Some(e)),
    };
    ModuleRow {
        label: rec.label(),
        module_type: rec.module_type(),
        origin: format!("{:?}", rec.origin).to_lowercase(),
        root: rec.root.clone(),
        hash: rec.hash.to_hex()[..12].to_string(),
        lock: state,
        error,
    }
}

/// `fem modules list`: every installed module with its lock state.
pub fn modules_list(scope: &ModulesScope) -> Result<Vec<ModuleRow>, Vec<ErrorObject>> {
    let reg = scope.registry()?;
    let lock = scope.lock().map_err(|e| vec![e])?;
    let mut rows: Vec<ModuleRow> = reg.modules().map(|r| row(r, &lock)).collect();
    rows.sort_by(|a, b| a.label.cmp(&b.label));
    Ok(rows)
}

/// `fem modules verify`: [`modules_list`] plus every lock entry whose module
/// is no longer installed. Fails (the error list) when anything does not
/// match the lock.
pub fn modules_verify(scope: &ModulesScope) -> Result<Vec<ModuleRow>, Vec<ErrorObject>> {
    let reg = scope.registry()?;
    let lock = scope.lock().map_err(|e| vec![e])?;
    let rows: Vec<ModuleRow> = reg.modules().map(|r| row(r, &lock)).collect();
    let mut errs: Vec<ErrorObject> = rows.iter().filter_map(|r| r.error.clone()).collect();
    for (id, m) in &lock.entries {
        if !reg.modules().any(|r| r.id.as_str() == id) {
            errs.push(ErrorObject::new(
                codes::PLAN_MODULE_MISSING,
                format!(
                    "{id}@{} is in modules.lock but not installed",
                    m.version.as_str()
                ),
            ));
        }
    }
    if errs.is_empty() { Ok(rows) } else { Err(errs) }
}

/// `fem modules lock [ID...]`: pins the installed version and hash of the
/// named modules (all when `ids` is empty) in `modules.lock`.
pub fn modules_lock(scope: &ModulesScope, ids: &[String]) -> Result<Vec<String>, Vec<ErrorObject>> {
    let reg = scope.registry()?;
    let mut lock = scope.lock().map_err(|e| vec![e])?;
    let mut pinned = Vec::new();
    let mut errs = Vec::new();
    for id in ids {
        if !reg.modules().any(|r| r.id.as_str() == id) {
            errs.push(ErrorObject::new(
                codes::PLAN_MODULE_MISSING,
                format!("no installed module {id}"),
            ));
        }
    }
    if !errs.is_empty() {
        return Err(errs);
    }
    for rec in reg.modules() {
        if ids.is_empty() || ids.iter().any(|i| i == rec.id.as_str()) {
            lock.pin(rec);
            pinned.push(rec.label());
        }
    }
    lock.save(&scope.lock_path()).map_err(|e| vec![e])?;
    pinned.sort();
    Ok(pinned)
}

/// `fem modules add <path>` or `git+https://host/repo[@tag]`: checks the
/// module's manifest, copies the folder to `<project>/modules/<id>` and pins
/// it. A module from git (D-105) is pinned with its repository and commit.
pub fn modules_add(scope: &ModulesScope, src: &str) -> Res<String> {
    if let Some(url) = src.strip_prefix("git+") {
        let got = crate::git::fetch(url)?;
        return install(scope, got.dir.path(), Some((&got.url, &got.commit)));
    }
    install(scope, Path::new(src), None)
}

fn install(scope: &ModulesScope, from: &Path, git: Option<(&str, &str)>) -> Res<String> {
    let pin = |rec: &fem_host::ModuleRecord| -> Res<()> {
        let mut lock = scope.lock()?;
        lock.pin(rec);
        if let Some((url, commit)) = git {
            lock.set_source(&rec.id, url, commit);
        }
        lock.save(&scope.lock_path())
    };
    let rec = fem_host::load_module(from, Origin::Extra)?;
    let dest = scope.project.join("modules").join(rec.id.as_str());
    if dest.exists() {
        let old = fem_host::load_module(&dest, Origin::Project)?;
        if old.hash == rec.hash {
            pin(&old)?;
            return Ok(old.label());
        }
        return Err(ErrorObject::new(
            codes::PLAN_PROBLEM,
            format!(
                "{} is already installed at {} with other content",
                old.label(),
                dest.display()
            ),
        )
        .with_hint("remove that folder first, or bump the module's version"));
    }
    copy_dir(from, &dest)?;
    let installed = fem_host::load_module(&dest, Origin::Project)?;
    pin(&installed)?;
    Ok(installed.label())
}

fn copy_dir(from: &Path, to: &Path) -> Res<()> {
    let io = |p: &Path, e: std::io::Error| {
        ErrorObject::new(codes::PLAN_PROBLEM, format!("{}: {e}", p.display()))
    };
    std::fs::create_dir_all(to).map_err(|e| io(to, e))?;
    for e in std::fs::read_dir(from).map_err(|e| io(from, e))? {
        let e = e.map_err(|e| io(from, e))?;
        let name = e.file_name();
        if name == ".git" {
            continue;
        }
        let (src, dst) = (e.path(), to.join(&name));
        let ty = e.file_type().map_err(|e| io(&src, e))?;
        if ty.is_dir() {
            copy_dir(&src, &dst)?;
        } else {
            std::fs::copy(&src, &dst).map_err(|e| io(&src, e))?;
        }
    }
    Ok(())
}

/// `fem modules diff <a> <b>`: what changed between two copies of a module.
pub fn modules_diff(a: &Path, b: &Path) -> Res<String> {
    let (lines, git) = fem_host::diff(a, b)?;
    if let Some(g) = git {
        return Ok(g);
    }
    let mut s = String::new();
    for l in &lines {
        match l {
            fem_host::DiffLine::Added(p) => s.push_str(&format!("+ {p}\n")),
            fem_host::DiffLine::Removed(p) => s.push_str(&format!("- {p}\n")),
            fem_host::DiffLine::Changed(p) => s.push_str(&format!("~ {p}\n")),
        }
    }
    if lines.is_empty() {
        s.push_str("no differences\n");
    }
    Ok(s)
}

/// Every schema the kernel reads or writes, as `(relative path, text)`,
/// for `fem schema --out DIR` (editors and SDK generators, D-070).
pub fn schema_files() -> Vec<(String, &'static str)> {
    use fem_schema::generated::{
        envelope::Message, error::ErrorObject as E, iface::Interface, lock::Lock,
        manifest::Manifest, problem::ProblemFile, run::RunRecord,
    };
    let mut v: Vec<(String, &'static str)> = vec![
        ("problem/1.0.json".into(), ProblemFile::SOURCE),
        ("manifest/1.0.json".into(), Manifest::SOURCE),
        ("lock/1.0.json".into(), Lock::SOURCE),
        ("error/1.0.json".into(), E::SOURCE),
        ("iface/1.0.json".into(), Interface::SOURCE),
        ("run/1.0.json".into(), RunRecord::SOURCE),
        ("msg/envelope/1.0.json".into(), Message::SOURCE),
        (
            "msg/services/core/1.0.json".into(),
            fem_schema::services::SOURCE,
        ),
    ];
    for (t, src) in fem_schema::iface::SOURCES {
        v.push((format!("iface/{t}/1.toml"), src));
    }
    for (name, src) in fem_pxf::spec::SCHEMA_FILES {
        v.push((format!("pxf/{name}.json"), src));
    }
    v
}

/// Writes [`schema_files`] under `dir`; returns how many.
pub fn write_schemas(dir: &Path) -> Res<usize> {
    let files = schema_files();
    for (rel, text) in &files {
        let p = dir.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                ErrorObject::new(codes::PLAN_PROBLEM, format!("{}: {e}", parent.display()))
            })?;
        }
        std::fs::write(&p, text)
            .map_err(|e| ErrorObject::new(codes::PLAN_PROBLEM, format!("{}: {e}", p.display())))?;
    }
    Ok(files.len())
}

fn read_json(p: &Path) -> Res<Value> {
    let b = std::fs::read(p).map_err(|e| {
        ErrorObject::new(codes::PLAN_PROBLEM, format!("{}: {e}", p.display()))
            .with_hint("give a run folder (runs/<name>)")
    })?;
    serde_json::from_slice(&b)
        .map_err(|e| ErrorObject::new(codes::PLAN_PROBLEM, format!("{}: {e}", p.display())))
}

/// `fem report <run>`: run.json in readable form.
pub fn report_text(run: &Path) -> Res<String> {
    let r = read_json(&run.join("run.json"))?;
    let mut s = String::new();
    let get = |k: &str| r.get(k).cloned().unwrap_or(Value::Null);
    let text = |v: Value| match v {
        Value::String(s) => s,
        Value::Null => "-".into(),
        v => v.to_string(),
    };
    s.push_str(&format!("run      {}\n", run.display()));
    s.push_str(&format!(
        "status   {} (exit code {}){}\n",
        text(get("status")),
        text(get("exit_code")),
        if get("dry_run") == Value::Bool(true) {
            ", dry run"
        } else {
            ""
        }
    ));
    for k in ["started", "finished", "kernel_version", "problem_hash"] {
        if let Some(v) = r.get(k) {
            s.push_str(&format!("{k:<9}{}\n", text(v.clone())));
        }
    }
    if let Some(m) = r.get("memory") {
        s.push_str(&format!("memory   {m}\n"));
    }
    if let Some(Value::Array(ms)) = r.get("modules") {
        s.push_str("modules\n");
        for m in ms {
            s.push_str(&format!(
                "  {:<24} {:<16} {}\n",
                text(m.get("slot").cloned().unwrap_or(Value::Null)),
                text(m.get("id").cloned().unwrap_or(Value::Null))
                    + "@"
                    + &text(m.get("version").cloned().unwrap_or(Value::Null)),
                text(m.get("tier").cloned().unwrap_or(Value::Null)),
            ));
        }
    }
    if let Some(Value::Array(calls)) = r.get("calls") {
        let total: f64 = calls
            .iter()
            .filter_map(|c| c.get("duration_s").and_then(Value::as_f64))
            .sum();
        s.push_str(&format!(
            "calls    {} ({total:.3} s in modules)\n",
            calls.len()
        ));
    }
    if let Some(Value::Array(o)) = r.get("outputs") {
        s.push_str(&format!("outputs  {}\n", o.len()));
    }
    for (k, label) in [("errors", "error"), ("warnings", "warning")] {
        if let Some(Value::Array(es)) = r.get(k) {
            for e in es {
                s.push_str(&format!(
                    "{label}[{}]: {}\n",
                    text(e.get("code").cloned().unwrap_or(Value::Null)),
                    text(e.get("message").cloned().unwrap_or(Value::Null))
                ));
            }
        }
    }
    Ok(s)
}

/// `fem view <run>`: the VTKHDF files a writer module left in the run
/// folder (D-084). The kernel's own results.h5 is PXF, not VTKHDF.
pub fn view_files(run: &Path) -> Res<Vec<PathBuf>> {
    let mut v = Vec::new();
    let mut stack = vec![run.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|x| x.to_str()) == Some("vtkhdf") {
                v.push(p);
            }
        }
    }
    v.sort();
    if v.is_empty() {
        return Err(ErrorObject::new(
            codes::PLAN_PROBLEM,
            format!("{}: no .vtkhdf output in this run folder", run.display()),
        )
        .with_hint("add a [[writer]] module (the VTKHDF writer is a reference module)"));
    }
    Ok(v)
}

/// `fem version`: kernel, protocol, PXF, ABI and schema versions.
pub fn versions() -> Vec<(&'static str, String)> {
    let mut v = vec![
        ("kernel", env!("CARGO_PKG_VERSION").to_string()),
        ("kernel api", fem_host::KERNEL_API.to_string()),
        ("protocol", "msg.envelope/1.0".to_string()),
        ("pxf", fem_pxf::PXF_VERSION.to_string()),
        ("t2 abi", fem_host::ABI_VERSION.to_string()),
    ];
    let schemas: Vec<String> = fem_schema::SUPPORTED
        .iter()
        .map(|s| format!("{}/{}.{}", s.name, s.major, s.minor))
        .collect();
    v.push(("schemas", schemas.join(", ")));
    v
}
