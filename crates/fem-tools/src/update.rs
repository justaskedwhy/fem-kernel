//! `fem modules update` (D-105): takes the newest version of a module that
//! the level allows. A module that came from git is fetched again at its
//! newest tag; of any other, a newer version that is installed is pinned.

use fem_host::{KnownModules, ModuleRecord, ModulesLock, Origin, UpdatePolicy};
use fem_ids::codes;
use fem_schema::ErrorObject;
use semver::Version;

use crate::tools::{ModulesScope, Res, built, copy_dir, place};

/// What became of one module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Updated {
    /// Its id.
    pub id: String,
    /// The version in the lock before.
    pub from: String,
    /// The version it has now, or would have; `None` = nothing newer.
    pub to: Option<String>,
    /// Newer ones that the level leaves out.
    pub held_back: Option<String>,
    /// The smallest level that lets the held back one in.
    pub needs: Option<&'static str>,
    /// Whether the files in `modules/` changed.
    pub fetched: bool,
}

/// The smallest level that allows the step.
fn smallest(from: &Version, to: &Version) -> &'static str {
    let all = [
        (UpdatePolicy::Patch, "patch"),
        (UpdatePolicy::Minor, "minor"),
    ];
    let first = all.iter().find(|(l, _)| l.allows(from, to));
    first.map_or("major", |(_, name)| name)
}

fn bad(m: String) -> ErrorObject {
    ErrorObject::new(codes::PLAN_PROBLEM, m)
}

/// The modules named, or every one of the lock. `check` only says what there
/// is.
pub fn modules_update(
    scope: &ModulesScope,
    ids: &[String],
    level: UpdatePolicy,
    check: bool,
    say: &dyn Fn(&str),
) -> Result<Vec<Updated>, Vec<ErrorObject>> {
    let lock = scope.lock().map_err(|e| vec![e])?;
    let (reg, _) = scope.registry_with_errors();
    let unknown = ids.iter().filter(|i| !lock.entries.contains_key(*i));
    let errs: Vec<_> = unknown
        .map(|i| {
            let m = format!("{i} is not in modules.lock");
            ErrorObject::new(codes::PLAN_MODULE_MISSING, m)
                .with_hint("`fem modules add` or `fem modules lock` puts a module there")
        })
        .collect();
    if !errs.is_empty() {
        return Err(errs);
    }
    let mut out = Vec::new();
    let mut errs = Vec::new();
    for id in lock.entries.keys() {
        if !ids.is_empty() && !ids.contains(id) {
            continue;
        }
        let rec = reg.modules().find(|m| m.id.as_str() == id);
        // The kernel's own change with the kernel.
        if rec.is_some_and(|r| r.origin == Origin::Builtin) {
            continue;
        }
        match one(scope, &lock, id, rec, level, check, say) {
            Ok(u) => out.push(u),
            Err(e) => errs.push(e),
        }
    }
    if errs.is_empty() { Ok(out) } else { Err(errs) }
}

fn one(
    scope: &ModulesScope,
    lock: &ModulesLock,
    id: &str,
    rec: Option<&ModuleRecord>,
    level: UpdatePolicy,
    check: bool,
    say: &dyn Fn(&str),
) -> Res<Updated> {
    let entry = &lock.entries[id];
    let now = Version::parse(&entry.version).map_err(|e| bad(format!("{id}: {e}")))?;
    let mut out = Updated {
        id: id.into(),
        from: now.to_string(),
        to: None,
        held_back: None,
        needs: None,
        fetched: false,
    };
    let Some(source) = &entry.source else {
        let new = rec.filter(|r| r.version > now || r.hash.to_hex() != *entry.hash);
        let Some(r) = new else { return Ok(out) };
        if !level.allows(&now, &r.version) {
            out.held_back = Some(r.version.to_string());
            out.needs = Some(smallest(&now, &r.version));
            return Ok(out);
        }
        if r.version == now {
            return Err(bad(format!(
                "{}: its files are not those of modules.lock, but the version is the same",
                r.label()
            ))
            .with_hint("give it a new version, or pin it as it is with `fem modules lock`"));
        }
        out.to = Some(r.version.to_string());
        if !check {
            let mut lock = scope.lock()?;
            lock.pin(r);
            lock.save(&scope.lock_path())?;
        }
        return Ok(out);
    };
    let tags = crate::git::versions(&source.git)?;
    let newer = tags.iter().filter(|(v, _)| *v > now && v.pre.is_empty());
    let newer: Vec<_> = newer.collect();
    let Some((v, tag)) = newer.iter().find(|(v, _)| level.allows(&now, v)) else {
        out.held_back = newer.first().map(|(v, _)| v.to_string());
        out.needs = newer.first().map(|(v, _)| smallest(&now, v));
        return Ok(out);
    };
    let first = newer.first().filter(|(n, _)| n > v);
    out.held_back = first.map(|(n, _)| n.to_string());
    out.needs = first.map(|(n, _)| smallest(&now, n));
    out.to = Some(v.to_string());
    if check {
        return Ok(out);
    }
    let dest = scope.project.join("modules").join(id);
    // A folder that is there but is no module that can be read counts too.
    if rec.map_or(dest.exists(), |r| r.hash.to_hex() != *entry.hash) {
        return Err(bad(format!(
            "{id}: the files in {} were changed since they were installed; an update would undo that",
            dest.display()
        ))
        .with_hint("`fem modules diff` shows the changes; pin them with `fem modules lock`, or put the module back"));
    }
    say(&format!("fetching {id} {v}"));
    let got = crate::git::fetch(&format!("{}@{tag}", source.git))?;
    let new = fem_host::load_module(got.dir.path(), Origin::Extra)?;
    if new.id.as_str() != id || new.version != *v {
        return Err(bad(format!(
            "the tag {tag} of {} holds {}, not {id}@{v}",
            source.git,
            new.label()
        )));
    }
    let mut known = KnownModules::user();
    known.check_version(&new)?;
    swap(&dest, got.dir.path(), &new, say)?;
    let installed = fem_host::load_module(&dest, Origin::Project)?;
    known.record_version(&installed)?;
    let mut lock = scope.lock()?;
    lock.pin(&installed);
    lock.set_source(&installed.id, &got.url, &got.commit);
    lock.save(&scope.lock_path())?;
    out.fetched = true;
    Ok(out)
}

/// Puts the new files in place of the old ones: beside them first, so that a
/// build that fails leaves the old ones as they are.
fn swap(
    dest: &std::path::Path,
    from: &std::path::Path,
    new: &ModuleRecord,
    say: &dyn Fn(&str),
) -> Res<()> {
    let made = built(new, say)?;
    let parent = dest.parent().unwrap_or(dest);
    let io = |e: std::io::Error| bad(format!("{}: {e}", dest.display()));
    std::fs::create_dir_all(parent).map_err(io)?;
    // Beside `modules/`, which the kernel searches.
    let near = parent.parent().unwrap_or(parent).join(".fem");
    std::fs::create_dir_all(&near).map_err(io)?;
    let work = tempfile::tempdir_in(&near).map_err(io)?;
    let (fresh, old) = (work.path().join("new"), work.path().join("old"));
    copy_dir(from, &fresh)?;
    if let Some(b) = made {
        place(&b, &fresh)?;
    }
    if dest.exists() {
        std::fs::rename(dest, &old).map_err(io)?;
    }
    std::fs::rename(&fresh, dest).map_err(|e| {
        let _ = std::fs::rename(&old, dest);
        io(e)
    })
}
