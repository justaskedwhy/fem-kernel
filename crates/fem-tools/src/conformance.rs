//! What `fem conform` leaves behind (D-116): the report in
//! `.fem/conformance/` and, after a pass, the record in `modules.lock`.

use std::path::{Path, PathBuf};

use fem_host::registry::CONFORMANCE_SUITE;
use fem_host::{KnownModules, MANIFEST_FILE, ModuleRecord, Origin, Trust};
use fem_ids::codes;
use fem_schema::generated::lock::LockedModuleConformance;
use fem_schema::{ConformanceReport, ErrorObject};
use serde_json::json;

use crate::tools::{ModulesScope, Res};

/// Reports and kept calls, below the project folder.
pub const CONFORMANCE_DIR: &str = ".fem/conformance";

/// The folder of a module given by its path or its id.
pub fn module_folder(scope: &ModulesScope, module: &str) -> Res<PathBuf> {
    let path = Path::new(module);
    if path.join(MANIFEST_FILE).is_file() {
        // The module starts in a folder of its own, not in this one.
        let whole = std::path::absolute(path);
        return Ok(whole.unwrap_or_else(|_| path.to_path_buf()));
    }
    if path.is_dir() {
        let m = format!("{module} has no {MANIFEST_FILE}");
        return Err(ErrorObject::new(codes::HOST_MANIFEST, m));
    }
    let reg = scope.registry().map_err(|mut e| e.swap_remove(0))?;
    // An id alone means the installed one; a file must name a range.
    if let Some(m) = reg.modules().find(|m| m.id.as_str() == module) {
        return Ok(m.root.clone());
    }
    match reg.resolve(module) {
        Ok(m) => Ok(m.root.clone()),
        Err(e) if module.contains('@') => Err(e),
        Err(_) => {
            let m = format!("{module} is neither a folder nor the id of an installed module");
            Err(ErrorObject::new(codes::PLAN_MODULE_MISSING, m)
                .with_hint("`fem modules list` lists the installed modules"))
        }
    }
}

/// Where a report went and what the lock says now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recorded {
    /// The report.
    pub report: PathBuf,
    /// The level written to `modules.lock`; `None` when nothing was.
    pub level: Option<&'static str>,
    /// How many tests passed with a tolerance that the manifest loosened.
    pub loosened: usize,
}

/// The highest level without a failed test, when every test of it ran.
pub(crate) fn reached(r: &ConformanceReport) -> Option<&'static str> {
    if r.complete != Some(true) {
        return None;
    }
    let failed = |level: &str| {
        let mut all = r.tests.iter();
        all.any(|t| t.verdict.to_string() == "fail" && t.level.to_string() == level)
    };
    if failed("basic") {
        return None;
    }
    let strict = r.level.to_string() == "strict" && !failed("strict");
    Some(if strict { "strict" } else { "basic" })
}

/// How many tests had a tolerance that the manifest loosened: a pass is
/// worth less with them, so everything that says "passed" says this too.
pub(crate) fn loosened(r: &ConformanceReport) -> usize {
    r.tests.iter().filter(|t| t.tolerance.is_some()).count()
}

/// "strict, 2 tolerances loosened".
pub fn level_text(level: &str, loosened: u64) -> String {
    match loosened {
        0 => level.to_string(),
        1 => format!("{level}, 1 tolerance loosened"),
        n => format!("{level}, {n} tolerances loosened"),
    }
}

fn installed(scope: &ModulesScope, r: &ConformanceReport) -> Option<ModuleRecord> {
    let reg = scope.registry().ok()?;
    let mut all = reg.modules();
    let same =
        |m: &&ModuleRecord| m.id.as_str() == r.module.id && m.hash.to_hex() == *r.module.tree_hash;
    all.find(same).cloned()
}

/// Writes the report of a run and its result into the lock entry of the
/// module. Only a module that is installed in the project has an entry;
/// built-in ones need none. A run of some tests only (`--only`) is no
/// result.
///
/// A pass also lets the module, whose folder is `folder`, run on this
/// computer (D-169).
pub fn record_conformance(
    scope: &ModulesScope,
    folder: &Path,
    r: &ConformanceReport,
) -> Res<Recorded> {
    let io = |p: &Path, e: std::io::Error| {
        ErrorObject::new(codes::PXF_IO, format!("{}: {e}", p.display()))
    };
    let dir = scope.project.join(CONFORMANCE_DIR);
    std::fs::create_dir_all(&dir).map_err(|e| io(&dir, e))?;
    let report = dir.join(format!("{}@{}.json", r.module.id, r.module.version));
    let text = serde_json::to_string_pretty(r)
        .map_err(|e| ErrorObject::new(codes::SCHEMA_INVALID, format!("report: {e}")))?
        + "\n";
    std::fs::write(&report, &text).map_err(|e| io(&report, e))?;
    let none = Recorded {
        report: report.clone(),
        level: None,
        loosened: loosened(r),
    };
    if r.complete != Some(true) {
        return Ok(none);
    }
    let level = reached(r);
    let tested = fem_host::load_module(folder, Origin::Builtin);
    let tested = tested
        .ok()
        .filter(|m| m.hash.to_hex() == *r.module.tree_hash);
    if let (Some(m), Some(_)) = (tested, level) {
        // The kernel's own need no permission.
        if !m.id.as_str().starts_with("fem.") {
            KnownModules::user().trust(&m, Trust::Tested)?;
        }
    }
    let Some(m) = installed(scope, r).filter(|m| m.origin != Origin::Builtin) else {
        return Ok(none);
    };
    let mut lock = scope.lock()?;
    if level.is_none() && lock.get(&m.id).is_none() {
        return Ok(none);
    }
    lock.pin(&m);
    let old = lock.get(&m.id).and_then(|l| l.conformance.clone());
    // A basic run says nothing against an earlier strict one.
    let stronger = old.is_some_and(|c| {
        c.passed == Some(true)
            && c.level.is_some_and(|l| l.to_string() == "strict")
            && c.suite.as_deref() == Some(CONFORMANCE_SUITE)
            && c.tree_hash.is_some_and(|h| *h == *r.module.tree_hash)
    });
    if !(stronger && r.level.to_string() == "basic" && level.is_some()) {
        let c: LockedModuleConformance = serde_json::from_value(json!({
            "kernel_api": r.kernel.kernel_api,
            "suite": r.suite,
            "level": level.unwrap_or("basic"),
            "passed": level.is_some(),
            "loosened": loosened(r),
            "tree_hash": r.module.tree_hash,
            "report_hash": blake3::hash(text.as_bytes()).to_hex().as_str(),
        }))
        .map_err(|e| ErrorObject::new(codes::SCHEMA_INVALID, format!("lock record: {e}")))?;
        lock.set_conformance(&m.id, c);
    }
    lock.save(&scope.lock_path())?;
    Ok(Recorded { level, ..none })
}
