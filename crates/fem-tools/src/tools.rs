//! The non-run commands of `fem` (LLD 14): modules, schema export, report,
//! view and version. fem-cli only parses the command line and prints; the
//! work is here so a library or a GUI can call the same functions.

use std::path::{Path, PathBuf};

use fem_host::{
    KnownModules, LockState, ModuleRecord, ModulesLock, Origin, Registry, SearchPath, Trust,
    UpdatePolicy,
};
use fem_ids::codes;
use fem_schema::{ErrorObject, Schema};
use serde_json::Value;

pub(crate) type Res<T> = Result<T, ErrorObject>;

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
    pub(crate) fn registry(&self) -> Result<Registry, Vec<ErrorObject>> {
        Registry::scan(&SearchPath::of_project(
            &self.project,
            &self.extra,
            self.isolated,
        ))
    }

    /// The good modules, and what is wrong with the others.
    pub(crate) fn registry_with_errors(&self) -> (Registry, Vec<ErrorObject>) {
        Registry::scan_all(&SearchPath::of_project(
            &self.project,
            &self.extra,
            self.isolated,
        ))
    }

    pub(crate) fn lock_path(&self) -> PathBuf {
        self.project.join(fem_host::LOCK_FILE)
    }

    pub(crate) fn lock(&self) -> Res<ModulesLock> {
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
    /// What it does, in the words of its manifest.
    pub description: String,
    /// Its folder.
    pub root: PathBuf,
    /// First 12 hex digits of the tree hash.
    pub hash: String,
    /// `ok`, `unpinned`, `not conformant`, or the lock error.
    pub lock: String,
    /// Whether the lock names this version of it.
    pub pinned: bool,
    /// The files that were built here, which the hash does not cover.
    pub built: Vec<String>,
    /// The lock error, if any (`verify` fails on it).
    pub error: Option<ErrorObject>,
}

fn row(rec: &ModuleRecord, lock: &ModulesLock, known: &KnownModules) -> ModuleRow {
    let state = rec
        .check_build()
        .and_then(|()| fem_host::check_lock(lock, rec, UpdatePolicy::Locked));
    let (state, error) = match state {
        Ok(LockState::Ok) if rec.origin != Origin::Builtin && !known.trusts(rec) => {
            ("ok, not accepted on this computer".to_string(), None)
        }
        Ok(LockState::Ok) => ("ok".to_string(), None),
        Ok(LockState::Unpinned) => ("unpinned".to_string(), None),
        Ok(LockState::NotConformant) => ("pinned, no conformance record".to_string(), None),
        Err(e) => (format!("error [{}]", e.code.as_str()), Some(e)),
    };
    ModuleRow {
        label: rec.label(),
        module_type: rec.module_type(),
        origin: format!("{:?}", rec.origin).to_lowercase(),
        description: rec.manifest.module.description.clone().unwrap_or_default(),
        root: rec.root.clone(),
        hash: rec.hash.to_hex()[..12].to_string(),
        pinned: state != "unpinned",
        lock: state,
        built: rec.built.clone(),
        error,
    }
}

/// `fem modules list`: every installed module, or those of one type, with
/// its lock state.
pub fn modules_list(
    scope: &ModulesScope,
    ty: Option<&str>,
    hook: Option<&str>,
) -> Result<Vec<ModuleRow>, Vec<ErrorObject>> {
    let types = fem_schema::iface::descriptors().map(|(t, _)| t);
    let types: Vec<&str> = types.chain([PROVIDER]).collect();
    let hooks: Vec<&str> = fem_schema::hook::descriptors().map(|(n, _)| n).collect();
    for (what, name, known) in [("module type", ty, types), ("hook", hook, hooks)] {
        let Some(name) = name.filter(|n| !known.contains(n)) else {
            continue;
        };
        let m = format!("there is no {what} {name}");
        let known: Vec<String> = known.iter().map(|k| k.to_string()).collect();
        let hint = match fem_schema::suggest(name, &known) {
            Some(s) => format!("did you mean {s}?"),
            None => format!("there is {}", known.join(", ")),
        };
        return Err(vec![
            ErrorObject::new(codes::PLAN_PROBLEM, m).with_hint(hint),
        ]);
    }
    let reg = scope.registry()?;
    let lock = scope.lock().map_err(|e| vec![e])?;
    let known = KnownModules::user();
    let of_type = |r: &&ModuleRecord| ty.is_none_or(|t| r.module_type() == t);
    let has = |r: &&ModuleRecord| hook.is_none_or(|h| r.hook(h).is_some());
    let all = reg.modules().filter(of_type).filter(has);
    let mut rows: Vec<ModuleRow> = all.map(|r| row(r, &lock, &known)).collect();
    rows.sort_by(|a, b| a.label.cmp(&b.label));
    Ok(rows)
}

/// The type of the modules that fill no stage of the run.
const PROVIDER: &str = "provider";

/// One operator of `fem modules list --class` (D-139).
#[derive(Clone, Debug, PartialEq)]
pub struct OperatorRow {
    /// `<module id>:<name>`.
    pub id: String,
    /// Its class.
    pub class: String,
    /// How it is called and what comes out.
    pub usage: String,
}

/// The operators of a module, sorted by name.
pub fn operators(rec: &ModuleRecord) -> Vec<OperatorRow> {
    let value = |a: &fem_schema::generated::manifest::OperatorArg| {
        let unit = a.units.as_str();
        format!("{} in {unit}", a.shape.as_str())
    };
    let row = |o: fem_host::registry::ProvidedOperator<'_>| {
        let args: Vec<String> = o.entry.args.iter().map(value).collect();
        let name = o.id.rsplit(':').next().unwrap_or_default().to_string();
        OperatorRow {
            usage: format!("{name}({}) -> {}", args.join(", "), value(&o.entry.result)),
            class: o.class.into(),
            id: o.id,
        }
    };
    let mut rows: Vec<OperatorRow> = rec.operators().map(row).collect();
    rows.sort_by(|a, b| a.id.cmp(&b.id));
    rows
}

/// `fem modules list --class`: the operators of a class and those below it
/// (`time` has `time.memory.tempered`) that installed modules provide.
pub fn operators_list(
    scope: &ModulesScope,
    class: &str,
) -> Result<Vec<OperatorRow>, Vec<ErrorObject>> {
    let reg = scope.registry()?;
    let mut rows: Vec<OperatorRow> = reg.modules().flat_map(operators).collect();
    rows.retain(|r| fem_host::registry::class_is(&r.class, class));
    rows.sort_by(|a, b| (&a.class, &a.id).cmp(&(&b.class, &b.id)));
    Ok(rows)
}

/// What `fem modules verify` found.
#[derive(Clone, Debug, PartialEq)]
pub struct Verified {
    /// The modules of the project: those in its folder and those its lock
    /// names. Built-in ones come and go with the kernel.
    pub rows: Vec<ModuleRow>,
    /// What does not match the lock, or is not installed.
    pub errors: Vec<ErrorObject>,
}

impl Verified {
    fn matching(&self) -> usize {
        let ok = |r: &&ModuleRow| r.pinned && r.error.is_none();
        self.rows.iter().filter(ok).count()
    }

    /// The labels of the modules that the lock does not name.
    pub fn unpinned(&self) -> Vec<&str> {
        let not = self.rows.iter().filter(|r| !r.pinned);
        not.map(|r| r.label.as_str()).collect()
    }

    /// Whether the project runs what its lock says.
    pub fn ok(&self) -> bool {
        self.errors.is_empty() && self.unpinned().is_empty()
    }

    /// "4 match, 1 not pinned: x".
    pub fn verdict(&self) -> String {
        let mut all = vec![format!("{} match", self.matching())];
        let not = self.unpinned();
        if !not.is_empty() {
            all.push(format!("{} not pinned: {}", not.len(), not.join(", ")));
        }
        if !self.errors.is_empty() {
            all.push(format!("{} wrong", self.errors.len()));
        }
        all.join(", ")
    }
}

/// `fem modules verify`: compares the modules of the project with its lock.
/// Fails without a project or a lock, and with an installation that cannot be
/// read.
pub fn modules_verify(scope: &ModulesScope) -> Result<Verified, Vec<ErrorObject>> {
    let bad = |code, m: String, hint: &str| vec![ErrorObject::new(code, m).with_hint(hint)];
    if !scope.project.is_dir() {
        let m = format!("there is no folder {}", scope.project.display());
        let hint = "--project takes the folder with modules/ and modules.lock";
        return Err(bad(codes::PLAN_PROBLEM, m, hint));
    }
    if !scope.lock_path().is_file() {
        let whole = std::path::absolute(&scope.project);
        let whole = whole.unwrap_or_else(|_| scope.project.clone());
        let m = format!("there is no modules.lock in {}", whole.display());
        let hint =
            "the first `fem run` writes it, or `fem modules lock`; --project names another folder";
        return Err(bad(codes::PLAN_PROBLEM, m, hint));
    }
    let reg = scope.registry()?;
    let lock = scope.lock().map_err(|e| vec![e])?;
    let known = KnownModules::user();
    // What else lies in the user's own folder is no business of this project.
    let of_project = |r: &&ModuleRecord| match r.origin {
        Origin::Builtin => false,
        Origin::Project | Origin::Extra => true,
        Origin::User | Origin::Env => lock.get(&r.id).is_some(),
    };
    let rows: Vec<ModuleRow> = reg
        .modules()
        .filter(of_project)
        .map(|r| row(r, &lock, &known))
        .collect();
    let mut errors: Vec<ErrorObject> = rows.iter().filter_map(|r| r.error.clone()).collect();
    for (id, m) in &lock.entries {
        if !reg.modules().any(|r| r.id.as_str() == id) {
            errors.push(ErrorObject::new(
                codes::PLAN_MODULE_MISSING,
                format!(
                    "{id}@{} is in modules.lock but not installed",
                    m.version.as_str()
                ),
            ));
        }
    }
    Ok(Verified { rows, errors })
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
/// it. A module from git (D-105) is pinned with its repository and commit; a
/// C++ module that comes as source is built with CMake. `say` hears of what
/// takes long.
pub fn modules_add(scope: &ModulesScope, src: &str, say: &dyn Fn(&str)) -> Res<String> {
    if let Some(url) = src.strip_prefix("git+") {
        let got = crate::git::fetch(url)?;
        return install(scope, got.dir.path(), Some((&got.url, &got.commit)), say);
    }
    install(scope, Path::new(src), None, say)
}

fn install(
    scope: &ModulesScope,
    from: &Path,
    git: Option<(&str, &str)>,
    say: &dyn Fn(&str),
) -> Res<String> {
    let pin = |rec: &fem_host::ModuleRecord| -> Res<()> {
        let mut lock = scope.lock()?;
        lock.pin(rec);
        if let Some((url, commit)) = git {
            lock.set_source(&rec.id, url, commit);
        }
        lock.save(&scope.lock_path())
    };
    let rec = fem_host::load_module(from, Origin::Extra)?;
    let mut known = KnownModules::user();
    // Whoever works on a module names its folder with --module-dir.
    let real = |p: &Path| p.canonicalize().ok();
    let own = scope.extra.iter().filter_map(|d| real(d));
    let own = real(from).is_some_and(|f| own.into_iter().any(|d| f.starts_with(d)));
    if !own {
        known.check_version(&rec)?;
    }
    let dest = scope.project.join("modules").join(rec.id.as_str());
    if dest.exists() {
        let old = fem_host::load_module(&dest, Origin::Project)?;
        if old.hash != rec.hash {
            return Err(ErrorObject::new(
                codes::PLAN_PROBLEM,
                format!(
                    "{} is already installed at {} with other content",
                    old.label(),
                    dest.display()
                ),
            )
            .with_hint("raise the version in the new one's fem-module.toml, then remove that folder; `fem modules diff` shows what changed"));
        }
        if !own {
            known.record_version(&rec)?;
        }
        // The sources came with the project, not yet what is built of them.
        if let Some(b) = built(&old, say)? {
            place(&b, &dest)?;
        }
        pin(&old)?;
        return Ok(old.label());
    }
    let made = built(&rec, say)?;
    if !own {
        known.record_version(&rec)?;
    }
    copy_dir(from, &dest)?;
    if let Some(b) = made {
        place(&b, &dest)?;
    }
    let installed = fem_host::load_module(&dest, Origin::Project)?;
    pin(&installed)?;
    Ok(installed.label())
}

/// `fem modules build`: builds an installed C++ module again from its files
/// as they are now and pins it. Gives its label and its folder.
pub fn modules_build(scope: &ModulesScope, id: &str, say: &dyn Fn(&str)) -> Res<(String, PathBuf)> {
    let rec = crate::show::find(scope, id)?;
    let bad = |m: String| ErrorObject::new(codes::PLAN_PROBLEM, m).with_module(rec.id.as_str());
    if rec.origin == Origin::Builtin {
        return Err(bad(format!("{} is part of the kernel", rec.label())));
    }
    if !crate::build::has_source(&rec) {
        return Err(bad(format!(
            "{} has no CMakeLists.txt in {}: there is nothing to build",
            rec.label(),
            rec.root.display()
        )));
    }
    say(&format!("building {} with CMake", rec.label()));
    place(&crate::build::build(&rec)?, &rec.root)?;
    let new = fem_host::load_module(&rec.root, rec.origin)?;
    let mut lock = scope.lock()?;
    lock.pin(&new);
    lock.save(&scope.lock_path())?;
    Ok((new.label(), new.root))
}

/// `fem modules trust`: lets modules of the project run on this computer as
/// they are now (D-169). Gives their labels.
pub fn modules_trust(
    scope: &ModulesScope,
    ids: &[String],
) -> Result<Vec<String>, Vec<ErrorObject>> {
    let mut all = Vec::new();
    let mut errs = Vec::new();
    for id in ids {
        match crate::show::find(scope, id) {
            Ok(r) if r.origin == Origin::Builtin => {
                let m = format!("{} is part of the kernel and always runs", r.label());
                errs.push(ErrorObject::new(codes::PLAN_PROBLEM, m));
            }
            Ok(r) => all.push(r),
            Err(e) => errs.push(e),
        }
    }
    if !errs.is_empty() {
        return Err(errs);
    }
    let mut known = KnownModules::user();
    for r in &all {
        known.trust(r, Trust::Accepted).map_err(|e| vec![e])?;
    }
    Ok(all.iter().map(ModuleRecord::label).collect())
}

/// Builds a module that comes as source.
pub(crate) fn built(rec: &ModuleRecord, say: &dyn Fn(&str)) -> Res<Option<crate::build::Built>> {
    if !crate::build::is_needed(rec) {
        return Ok(None);
    }
    say(&format!("building {} with CMake", rec.label()));
    crate::build::build(rec).map(Some)
}

pub(crate) fn place(b: &crate::build::Built, dest: &Path) -> Res<()> {
    b.copy_to(dest)
}

pub(crate) fn copy_dir(from: &Path, to: &Path) -> Res<()> {
    let io = |p: &Path, e: std::io::Error| {
        ErrorObject::new(codes::PLAN_PROBLEM, format!("{}: {e}", p.display()))
    };
    std::fs::create_dir_all(to).map_err(|e| io(to, e))?;
    for e in std::fs::read_dir(from).map_err(|e| io(from, e))? {
        let e = e.map_err(|e| io(from, e))?;
        let name = e.file_name();
        // `.fem` says what was built on this machine: not for others to say.
        if name == ".git" || name == ".fem" {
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
        attestation::Attestation, conformance::ConformanceReport, envelope::Message,
        error::ErrorObject as E, iface::Interface, lock::Lock, manifest::Manifest,
        problem::ProblemFile, run::RunRecord,
    };
    let mut v: Vec<(String, &'static str)> = vec![
        ("problem/1.0.json".into(), ProblemFile::SOURCE),
        ("manifest/1.1.json".into(), Manifest::SOURCE),
        ("lock/1.0.json".into(), Lock::SOURCE),
        ("error/1.0.json".into(), E::SOURCE),
        ("iface/1.0.json".into(), Interface::SOURCE),
        ("run/1.0.json".into(), RunRecord::SOURCE),
        (
            "conformance/report/1.0.json".into(),
            ConformanceReport::SOURCE,
        ),
        ("attestation/1.0.json".into(), Attestation::SOURCE),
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

pub(crate) fn read_json(p: &Path) -> Res<Value> {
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
    for k in ["started", "finished"] {
        if let Some(v) = r.get(k) {
            s.push_str(&format!("{k:<9}{}\n", text(v.clone())));
        }
    }
    s.push_str(&format!(
        "kernel   {} (kernel API {})\n",
        text(r["kernel"]["version"].clone()),
        text(r["kernel"]["kernel_api"].clone())
    ));
    s.push_str(&format!(
        "problem  {}, hash {}\n",
        text(r["problem"]["path"].clone()),
        text(r["problem"]["hash"].clone())
    ));
    if let Some(Value::Array(l)) = r["problem"].get("overrides") {
        for o in l {
            s.push_str(&format!("  --set {}\n", text(o.clone())));
        }
    }
    if let Some(m) = r.get("memory") {
        let mib = |k: &str| m[k].as_f64().unwrap_or(0.0) / 1048576.0;
        // The budget is for the heap of the modules and of the kernel too
        // (D-153), when that was measured.
        let report = read_json(&run.join("report.json")).unwrap_or_default();
        let all = report["memory"]["process_peak"].as_f64();
        let peak = match all {
            Some(n) => format!(
                "{:.1} MiB of {:.1} MiB (of which shared arrays {:.1} MiB)",
                n / 1048576.0,
                mib("budget"),
                mib("peak")
            ),
            None => format!(
                "of the shared arrays {:.1} MiB, budget {:.1} MiB",
                mib("peak"),
                mib("budget")
            ),
        };
        s.push_str(&format!(
            "memory   peak {peak}, {:.1} MiB spilled\n",
            mib("spilled")
        ));
    }
    // The settings that are not the defaults, with where they come from.
    if let Some(Value::Array(l)) = r.get("settings") {
        let set = l.iter().filter(|x| x["source"] != "default");
        for (i, x) in set.enumerate() {
            if i == 0 {
                s.push_str("settings\n");
            }
            s.push_str(&format!(
                "  {:<32} {:<16} from {}\n",
                text(x["key"].clone()),
                text(x["value"].clone()),
                text(x["source"].clone())
            ));
        }
    }
    if let Some(Value::Array(ms)) = r.get("modules") {
        s.push_str("modules\n");
        let rows: Vec<[String; 3]> = ms
            .iter()
            .map(|m| {
                let label = format!("{}@{}", text(m["id"].clone()), text(m["version"].clone()));
                [text(m["slot"].clone()), label, text(m["tier"].clone())]
            })
            .collect();
        let wide = |k: usize| rows.iter().map(|r| r[k].len()).max().unwrap_or(0);
        let (a, b) = (wide(0), wide(1));
        for [slot, label, tier] in &rows {
            s.push_str(&format!("  {slot:<a$}  {label:<b$}  {tier}\n"));
        }
    }
    for (n, (file, hash)) in r["inputs"].as_object().into_iter().flatten().enumerate() {
        let head = if n == 0 { "inputs  " } else { "        " };
        let hash = hash.as_str().unwrap_or_default();
        s.push_str(&format!(
            "{head} {file} {}\n",
            hash.get(..12).unwrap_or(hash)
        ));
    }
    if let Some(Value::Array(calls)) = r.get("calls") {
        // Older records have no totals; the list was whole then.
        let (n, total) = match r.get("module_calls").and_then(Value::as_array) {
            Some(all) => {
                let sum = |k: &str| all.iter().filter_map(|m| m[k].as_f64()).sum::<f64>();
                (sum("calls") + sum("services"), sum("seconds"))
            }
            None => {
                let seconds = calls.iter().filter_map(|c| c["duration_s"].as_f64());
                (calls.len() as f64, seconds.sum())
            }
        };
        s.push_str(&format!("calls    {n} ({total:.3} s in modules)\n"));
    }
    if let Some(Value::Array(o)) = r.get("outputs") {
        let mark = match r.get("modules_tested") {
            Some(Value::Bool(false)) => {
                ", unverified (a module without a passing conformance record took part)"
            }
            _ => "",
        };
        s.push_str(&format!("outputs  {}{mark}\n", o.len()));
    }
    if let Some(Value::Array(l)) = r.get("expect") {
        if !l.is_empty() {
            s.push_str("expect\n");
        }
        for x in l {
            let ok = if x["passed"] == true { "ok" } else { "FAILED" };
            s.push_str(&format!("  {ok:<7}{}\n", expectation(x)));
        }
    }
    // Times per stage are in the run's report.json.
    let stages = read_json(&run.join("report.json")).unwrap_or_default();
    if let Some(l) = stages["stages"].as_array().filter(|l| !l.is_empty()) {
        s.push_str(&stage_times(l));
    }
    for l in time_steps(&stages["stats"]) {
        s.push_str(&match l.strip_prefix("time: ") {
            Some(l) => format!("time     {l}\n"),
            None => format!("         {l}\n"),
        });
    }
    s.push_str(&newton(&stages["stats"]["newton"]));
    s.push_str(&metrics(&stages));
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

/// The residuals of Newton's method, a line for every solve.
fn newton(all: &Value) -> String {
    let all = all.as_array().map_or(&[][..], |l| l);
    let mut s = String::new();
    for (i, one) in all.iter().enumerate() {
        if i == 0 {
            s += "newton   the residual before each iteration and after the last\n";
        }
        let norms = one["residuals"].as_array().into_iter().flatten();
        let norms: Vec<String> = norms
            .map(|n| n.as_f64().map_or("nan".into(), |n| format!("{n:.1e}")))
            .collect();
        let mut at = String::new();
        if let Some(k) = one["level"].as_u64() {
            at += &format!("level {k}: ");
        }
        if let Some(k) = one["step"].as_u64() {
            at += &format!("load step {k}, t = {}: ", one["t"]);
        }
        s += &format!("  {at}{}\n", norms.join(" "));
    }
    s
}

/// What report.json says about the modules and the memory of the run.
fn metrics(r: &Value) -> String {
    let mib = |v: &Value| v.as_f64().unwrap_or(0.0) / 1048576.0;
    let secs = |v: &Value| v.as_f64().unwrap_or(0.0);
    let list = |k: &str| r[k].as_array().cloned().unwrap_or_default();
    let text = |v: &Value| v.as_str().unwrap_or("-").to_string();
    let mut s = String::new();
    let calls = list("module_calls");
    let wide = calls.iter().map(|c| text(&c["module"]).len()).max();
    let wide = wide.unwrap_or(0).max(20);
    if !calls.is_empty() {
        s += &format!(
            "{:<w$}   calls   seconds    around  moved MiB   peak MiB\n",
            "module calls",
            w = wide + 2
        );
    }
    for c in &calls {
        s += &format!(
            "  {:<wide$} {:>7} {:>9.3} {:>9.3} {:>10.1} {:>10.1}\n",
            text(&c["module"]),
            c["calls"],
            secs(&c["seconds"]),
            secs(&c["around_s"]),
            mib(&c["bytes_in"]) + mib(&c["bytes_out"]),
            mib(&c["peak_memory"]),
        );
    }
    for (name, c) in r["service_cache"].as_object().into_iter().flatten() {
        s += &format!(
            "cache    {name}: {} found, {} computed\n",
            c["hits"], c["misses"]
        );
    }
    for m in list("nondeterministic") {
        s += &format!(
            "differs  {} may give other bits in another run (deterministic = false)\n",
            text(&m)
        );
    }
    for m in list("changed_modules") {
        let (old, new) = (&m["old"], &m["new"]);
        let short = |v: &Value| text(v).chars().take(12).collect::<String>();
        s += &format!(
            "changed  {} since the last run: {} ({}), was {} ({})\n",
            text(&m["id"]),
            text(&new["version"]),
            short(&new["hash"]),
            text(&old["version"]),
            short(&old["hash"]),
        );
    }
    for m in list("reloaded") {
        s += &format!("reloaded {}: {}\n", text(&m["slot"]), text(&m["now"]));
    }
    let held = r["leases"]["held"].as_array().map_or(0, Vec::len);
    if held > 0 {
        s += &format!("leases   {held} not given back at the end\n");
    }
    s
}

/// Values printed after a run; the report has them all.
const MOST_VALUES: usize = 8;

/// The key numbers of a run for the console: its size, the last values of
/// the postprocessors, eigenvalues, and the solvers used.
pub fn key_results(run: &Path) -> String {
    let (Ok(rec), Ok(rep)) = (
        read_json(&run.join("run.json")),
        read_json(&run.join("report.json")),
    ) else {
        return String::new();
    };
    let stats = &rep["stats"];
    let mut s = String::new();
    let mut lines = |all: Vec<String>| {
        let more = all.len().saturating_sub(MOST_VALUES);
        for l in all.into_iter().take(MOST_VALUES) {
            s.push_str(&(l + "\n"));
        }
        if more > 0 {
            s.push_str(&format!("{more} more values (fem report)\n"));
        }
    };
    let last = stats["scalars"].as_array().and_then(|l| l.last());
    if let Some(last) = last {
        // A problem in time may have failed at its start.
        let slots = rec["modules"].as_array().into_iter().flatten();
        let in_time = slots.into_iter().any(|m| m["slot"] == "time_integrator")
            || !stats["newton"][0]["step"].is_null();
        let t = last["t"].as_f64().filter(|t| *t != 0.0 || in_time);
        let at = match last["mode"].as_u64() {
            Some(k) => format!(" in mode {k}"),
            None => t.map(|t| format!(" at t = {t}")).unwrap_or_default(),
        };
        let all = last["values"].as_object().into_iter().flatten();
        lines(
            all.filter_map(|(k, v)| {
                let unit = stats["scalar_units"][k].as_str();
                let unit = unit
                    .map(|u| format!(" {}", readable(u)))
                    .unwrap_or_default();
                Some(format!("{k} = {}{unit}{at}", number(v.as_f64()?)))
            })
            .collect(),
        );
    }
    let eigen = stats["eigenvalues"].as_array().into_iter().flatten();
    let unit = match stats["eigenvalue_unit"].as_str() {
        None | Some("1") => String::new(),
        Some(u) => format!(" {}", readable(u)),
    };
    let hz = |k: usize| {
        let f = stats["frequencies_hz"][k].as_f64();
        f.map_or(String::new(), |f| format!(", {} Hz", number(f)))
    };
    lines(
        eigen
            .enumerate()
            .map(|(k, v)| match v.as_f64() {
                Some(v) => format!("eigen[{k}] = {}{unit}{}", number(v), hz(k)),
                None => format!("eigen[{k}] = {v}"),
            })
            .collect(),
    );
    for (slot, l) in rep["linalg"].as_object().into_iter().flatten() {
        let solves = l["solves"].as_u64().unwrap_or(0);
        if solves == 0 {
            continue;
        }
        s.push_str(&format!("solver {slot}: {}", solver(&rec, slot, l)));
        s.push_str(&format!(", {}", plural(solves, "solve")));
        if let Some(n) = l["iterations"].as_u64().filter(|n| *n > 0) {
            s.push_str(&format!(", {}", plural(n, "iteration")));
        }
        s.push('\n');
    }
    if let Some(m) = stats["eigen"]["method"].as_str() {
        s.push_str(&format!(
            "solver eigen: {} ({m})\n",
            solver(&rec, "eigen", &Value::Null)
        ));
    }
    if let Some(n) = stats["linear_solves"].as_u64() {
        s.push_str(&format!("linear: {}\n", plural(n, "solve")));
    } else if let Some(n) = stats["newton_iterations"].as_u64().filter(|n| *n > 0) {
        s.push_str(&format!("newton: at most {}\n", plural(n, "iteration")));
    }
    for l in time_steps(stats) {
        s.push_str(&(l + "\n"));
    }
    if let (Some(c), Some(d)) = (stats["cells"].as_u64(), stats["dofs"].as_u64()) {
        s.push_str(&format!("size: {c} cells, {d} unknowns\n"));
    }
    s
}

/// The method and the steps of a time loop, and what stopped it before its
/// end.
fn time_steps(stats: &Value) -> Vec<String> {
    let t = &stats["time"];
    let mut all = Vec::new();
    let unit = t["unit"].as_str().map(|u| format!(" {u}"));
    let unit = unit.unwrap_or_default();
    if let (Some(least), Some(most)) = (t["dt_min"].as_f64(), t["dt_max"].as_f64()) {
        let method = t["method"].as_str().map(|m| format!("{m}, "));
        let same = most - least <= 1e-6 * most;
        let mut s = format!("time: {}", method.unwrap_or_default());
        s += &match same {
            true => format!("dt = {}{unit}", short(most)),
            false => format!("dt from {} to {}{unit}", short(least), short(most)),
        };
        s += &format!(", {}", plural(t["steps"].as_u64().unwrap_or(0), "step"));
        if let Some(n) = t["rejected"].as_u64().filter(|n| *n > 0) {
            let n = plural(n, "step");
            s += &format!(", {n} rejected, smallest dt {}{unit}", short(least));
        }
        all.push(s);
    }
    let x = &stats["stopped"];
    if let (Some(by), Some(t), Some(end)) = (x["by"].as_str(), x["t"].as_f64(), x["end"].as_f64()) {
        let why = x["reason"].as_str().map(|r| format!(": {r}"));
        all.push(format!(
            "stopped by {by} at t = {} of {}{}",
            short(t),
            short(end),
            why.unwrap_or_default()
        ));
    }
    all
}

/// The text of a unit in a record of a run, for people.
fn readable(unit: &str) -> String {
    let u = fem_units::Unit::parse(unit);
    u.map_or_else(|_| unit.into(), fem_units::Unit::readable)
}

/// Six digits, without zeros at the end.
fn short(v: f64) -> String {
    rounded(format!("{v:.5e}"), v)
}

/// Seven digits, as many as tell two results apart.
fn plain(v: f64) -> String {
    rounded(format!("{v:.6e}"), v)
}

/// Two digits, for an error.
fn few(v: f64) -> String {
    rounded(format!("{v:.1e}"), v)
}

fn rounded(text: String, v: f64) -> String {
    let r: f64 = text.parse().unwrap_or(v);
    match r.abs() {
        0.0 => "0".into(),
        a if (1e-4..1e6).contains(&a) => r.to_string(),
        _ => format!("{r:e}"),
    }
}

/// Six decimals, with a power of ten for the very small and the very large.
fn number(v: f64) -> String {
    match v.abs() {
        0.0 => "0".into(),
        a if (1e-3..1e6).contains(&a) => format!("{v:.6}"),
        _ => format!("{v:.6e}"),
    }
}

fn plural(n: u64, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

/// `fem.ref.direct@1.0.0 (cholesky)`.
fn solver(rec: &Value, slot: &str, report: &Value) -> String {
    let slot = format!("linalg.{slot}");
    let all = rec["modules"].as_array().into_iter().flatten();
    let module = all.into_iter().find(|m| m["slot"] == slot.as_str());
    let text = |v: &Value| v.as_str().unwrap_or("-").to_string();
    let mut s = match module {
        Some(m) => format!("{}@{}", text(&m["id"]), text(&m["version"])),
        None => "-".into(),
    };
    let names = |v: &Value| -> Vec<String> {
        match v {
            Value::Array(l) => l.iter().map(text).collect(),
            Value::Object(m) => m.keys().cloned().collect(),
            _ => vec![],
        }
    };
    let methods = names(&report["methods"]);
    if !methods.is_empty() {
        s += &format!(" ({})", methods.join(", "));
    }
    s
}

/// An entry of `expect` in run.json as one line.
pub(crate) fn expectation(x: &Value) -> String {
    let mut s = x["name"].as_str().unwrap_or("-").to_string();
    let unit = x["unit"].as_str().map(|u| format!(" {}", readable(u)));
    let unit = unit.unwrap_or_default();
    for (key, label) in [
        ("value", ""),
        ("expected", "expected "),
        ("error", "error "),
    ] {
        if let Some(v) = x[key].as_f64() {
            let v = if key == "error" { few(v) } else { plain(v) };
            s += &format!(", {label}{v}{unit}");
        }
    }
    s
}

/// The seconds of each stage, from the nodes of the run's graph. A loop is
/// left out: its time is that of the nodes in it.
fn stage_times(nodes: &[Value]) -> String {
    let id = |n: &Value| n["id"].as_str().unwrap_or_default().to_string();
    let ids: Vec<String> = nodes.iter().map(id).collect();
    let mut stages: Vec<(&str, f64, u64)> = Vec::new();
    for n in nodes {
        let own = id(n) + ".";
        if ids.iter().any(|i| i.starts_with(&own)) {
            continue;
        }
        let stage = n["stage"].as_str().unwrap_or("-");
        let (s, r) = (n["seconds"].as_f64(), n["runs"].as_u64());
        let (s, r) = (s.unwrap_or(0.0), r.unwrap_or(0));
        match stages.iter_mut().find(|x| x.0 == stage) {
            Some(x) => (x.1, x.2) = (x.1 + s, x.2 + r),
            None => stages.push((stage, s, r)),
        }
    }
    let line = |(stage, s, runs): (&str, f64, u64)| match runs {
        1 => format!("  {stage:<24} {s:>10.3} s\n"),
        n => format!("  {stage:<24} {s:>10.3} s in {n} runs\n"),
    };
    let lines: String = stages.into_iter().map(line).collect();
    format!("stages\n{lines}")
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
