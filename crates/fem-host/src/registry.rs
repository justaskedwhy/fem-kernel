//! Finding, checking and pinning modules (D-016, D-087, D-105).
//!
//! - **Search path** (D-087): `[modules] search_path` folders first, then
//!   the project's `modules/`, the user's `~/.fem/modules/`, each folder of
//!   `FEM_MODULE_PATH`, and the kernel's built-in folder. Each folder holds
//!   one module per sub-folder, each with a `fem-module.toml`.
//! - **Ids** (D-105): `<publisher>.<name>`; `fem.*` only from the built-in
//!   folder; two folders with the same id are an error listing both.
//! - **Tree hash** (D-105): one BLAKE3 hash per file, then one hash over the
//!   sorted list of paths and file hashes ([`tree_hash`]).
//! - **modules.lock** pins id, version and hash next to the problem file;
//!   a run refuses a module whose installed hash differs (D-016).
//! - **TOFU index** `~/.fem/modules/index`: the first hash seen for an
//!   id@version; the same id@version with other content is refused
//!   (`registry.version_reused`), like Go's `go.sum`.
//! - **Update policy** (`[modules] update`): locked, patch, minor or major.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use fem_ids::{Hash256, ModuleId, codes};
use fem_schema::generated::lock::{LockedModule, LockedModuleConformance, LockedModuleSource};
use fem_schema::generated::manifest::{Driver, Operator};
use fem_schema::{ErrorObject, Lock, Manifest};
use semver::{Version, VersionReq};

/// A signed conformance result at a module's root (D-116). It holds the tree
/// hash, so it cannot be part of it.
pub const ATTESTATION_FILE: &str = "attestation.json";

/// The manifest file at a module's root.
pub const MANIFEST_FILE: &str = "fem-module.toml";

/// One installed module, after its manifest was checked (D-008, D-016).
#[derive(Clone, Debug)]
pub struct ModuleRecord {
    /// Its id.
    pub id: ModuleId,
    /// Its version.
    pub version: Version,
    /// The manifest.
    pub manifest: Manifest,
    /// The folder.
    pub root: PathBuf,
    /// The tree hash of the folder (D-105).
    pub hash: Hash256,
    /// The same with what was built here, so of everything that runs: what
    /// [`KnownModules`](crate::KnownModules) lets run (D-169). Without a
    /// build it is `hash`.
    pub run_hash: Hash256,
    /// What was built here, which `hash` leaves out.
    pub built: Vec<String>,
    /// The sources changed since that build; see
    /// [`check_build`](Self::check_build).
    pub stale_build: bool,
    /// BLAKE3 of the manifest file alone.
    pub manifest_hash: Hash256,
    /// SPDX id, recorded in the run report (D-018).
    pub license: String,
    /// The search-path entry it was found under.
    pub origin: Origin,
}

impl ModuleRecord {
    /// Refuses a library that is older than the sources beside it: what runs
    /// would not be what the lock says.
    pub fn check_build(&self) -> Result<(), ErrorObject> {
        if !self.stale_build {
            return Ok(());
        }
        let m = format!(
            "{}: the source changed after the build of {}",
            self.label(),
            self.built.join(", ")
        );
        Err(ErrorObject::new(codes::HOST_BUILD_STALE, m)
            .with_module(self.id.as_str())
            .with_hint(format!(
                "build it again with `fem modules build {}`",
                self.id
            )))
    }

    /// The module type (`linalg`, `mesher`, ...).
    pub fn module_type(&self) -> String {
        self.manifest.module.type_.to_string()
    }

    /// The drivers the manifest offers.
    pub fn drivers(&self) -> &[Driver] {
        &self.manifest.entry.driver
    }

    /// `id@version`.
    pub fn label(&self) -> String {
        format!("{}@{}", self.id, self.version)
    }

    /// The operators it provides (D-032, D-139).
    pub fn operators(&self) -> impl Iterator<Item = ProvidedOperator<'_>> {
        let all = self.manifest.provides.iter().flat_map(|p| &p.operator);
        all.map(|o| {
            let own = format!("ext.{}.", self.id.as_str());
            // An older manifest gives the full name.
            let short = o.name.strip_prefix(&own).unwrap_or(&o.name);
            let full = |n: &str| match n.starts_with("ext.") {
                true => n.to_string(),
                false => format!("{own}{n}"),
            };
            ProvidedOperator {
                name: full(&o.name),
                id: format!("{}:{short}", self.id.as_str()),
                class: o.class.as_str(),
                derivative: o.derivative.as_ref().map(|d| full(d)),
                entry: o,
            }
        })
    }

    /// The hook of this name it provides (D-145).
    pub fn hook(&self, name: &str) -> Option<&fem_schema::generated::manifest::Hook> {
        let mut all = self.manifest.provides.iter().flat_map(|p| &p.hook);
        all.find(|h| h.name.as_str() == name)
    }

    /// A capability from the manifest, if set.
    pub fn capability(&self, key: &str) -> Option<&serde_json::Value> {
        self.manifest.capabilities.get(key)
    }
}

/// An operator of a module (`[[provides.operator]]`).
#[derive(Clone, Debug)]
pub struct ProvidedOperator<'a> {
    /// Its full name in a form: `ext.<module id>.<name>`.
    pub name: String,
    /// Its identity: `<module id>:<name>`.
    pub id: String,
    /// `space` or `time`, and the labels of its author after it.
    pub class: &'a str,
    /// Full name of the operator that gives its derivative.
    pub derivative: Option<String>,
    /// The entry in the manifest.
    pub entry: &'a Operator,
}

impl ProvidedOperator<'_> {
    /// True for an operator on the history of a field.
    pub fn in_time(&self) -> bool {
        self.class.split('.').next() == Some("time")
    }
}

/// True when `class` is `want` or below it: `time.memory.tempered` is a
/// `time.memory` and a `time`.
pub fn class_is(class: &str, want: &str) -> bool {
    let rest = class.strip_prefix(want);
    rest.is_some_and(|r| r.is_empty() || r.starts_with('.'))
}

/// Where a module was found (D-087).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Origin {
    /// `[modules] search_path` in the problem file or config.
    Extra,
    /// `./modules/` of the project.
    Project,
    /// `~/.fem/modules/`.
    User,
    /// `FEM_MODULE_PATH`.
    Env,
    /// Shipped with the kernel: the only place `fem.*` ids may come from.
    Builtin,
}

/// The folders to search, in order.
#[derive(Clone, Debug, Default)]
pub struct SearchPath {
    /// `(folder, origin)`, searched in this order.
    pub dirs: Vec<(PathBuf, Origin)>,
}

impl SearchPath {
    /// The default order: `extra`, then `<project>/modules`, `~/.fem/modules`,
    /// `FEM_MODULE_PATH` and the built-in folder (`FEM_BUILTIN_MODULES`, or
    /// `<exe dir>/../share/fem/modules`).
    pub fn standard(project: &Path, extra: &[PathBuf]) -> SearchPath {
        let mut dirs: Vec<(PathBuf, Origin)> = extra
            .iter()
            .map(|p| (resolve(project, p), Origin::Extra))
            .collect();
        dirs.push((project.join("modules"), Origin::Project));
        if let Some(home) = home_dir() {
            dirs.push((home.join(".fem").join("modules"), Origin::User));
        }
        if let Some(p) = std::env::var_os("FEM_MODULE_PATH") {
            for d in std::env::split_paths(&p) {
                dirs.push((d, Origin::Env));
            }
        }
        let builtin = std::env::var_os("FEM_BUILTIN_MODULES")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::current_exe().ok().and_then(|e| {
                    e.parent()
                        .map(|d| d.join("..").join("share").join("fem").join("modules"))
                })
            });
        if let Some(b) = builtin {
            dirs.push((b, Origin::Builtin));
        }
        SearchPath { dirs }
    }

    /// The search path of a project (D-087): [`standard`](Self::standard),
    /// or only `extra` and `<project>/modules` when `isolated` (tests).
    pub fn of_project(project: &Path, extra: &[PathBuf], isolated: bool) -> SearchPath {
        if !isolated {
            return SearchPath::standard(project, extra);
        }
        let mut dirs: Vec<_> = extra
            .iter()
            .map(|p| (resolve(project, p), Origin::Extra))
            .collect();
        dirs.push((project.join("modules"), Origin::Project));
        SearchPath { dirs }
    }

    /// Exactly these folders, each searched as `origin`.
    pub fn only(dirs: &[PathBuf], origin: Origin) -> SearchPath {
        SearchPath {
            dirs: dirs.iter().map(|d| (d.clone(), origin)).collect(),
        }
    }
}

fn resolve(base: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base.join(p)
    }
}

/// `$HOME`, if set.
pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

fn io_err(path: &Path, e: std::io::Error) -> ErrorObject {
    ErrorObject::new(codes::HOST_MANIFEST, format!("{}: {e}", path.display()))
}

/// The tree hash of a module folder (D-105): BLAKE3 of every file (a
/// symbolic link hashes its target path), then BLAKE3 over the sorted
/// `path NUL file-hash` list. `.git` is left out, since what runs is the
/// installed bytes, not the history, and what running a module writes:
/// `__pycache__` by Python and `.fem` by the kernel; so is
/// [`ATTESTATION_FILE`], which names this hash. See [`tree_files`] for
/// what a build made.
pub fn tree_hash(root: &Path) -> Result<Hash256, ErrorObject> {
    Ok(hash_of(&tree_files(root)?))
}

fn hash_of(files: &[(String, Hash256)]) -> Hash256 {
    let mut h = blake3::Hasher::new();
    for (rel, fh) in files {
        h.update(rel.as_bytes());
        h.update(&[0]);
        h.update(&fh.0);
    }
    Hash256(*h.finalize().as_bytes())
}

/// Every file of a module folder with its BLAKE3 hash, sorted by path
/// (`/`-separated, relative to the root). What `fem modules add` built there
/// from the other files is left out (D-144): compilers do not give the same
/// bytes on every machine, and the lock is for all of them. A built file
/// that changed since then counts like any other.
pub fn tree_files(root: &Path) -> Result<Vec<(String, Hash256)>, ErrorObject> {
    let text = std::fs::read_to_string(root.join(MANIFEST_FILE)).unwrap_or_default();
    let manifest = fem_schema::from_toml::<Manifest>(&text).ok();
    Ok(Tree::read(root, manifest.as_ref())?.files)
}

/// The files that a build added to an installed module, with their hashes,
/// and the hash of the sources they were built from.
const BUILT: &str = ".fem/build.json";

/// The files of a module folder.
struct Tree {
    /// What the hash of the module covers.
    files: Vec<(String, Hash256)>,
    /// What was built here and is as it was then.
    built: Vec<(String, Hash256)>,
    /// The files changed since the build.
    stale: bool,
}

impl Tree {
    /// `.fem/build.json` lies in the folder like any other file, so it is
    /// believed only for files that a build can have made: those that the
    /// manifest loads or runs, and the shared libraries beside them.
    fn read(root: &Path, manifest: Option<&Manifest>) -> Result<Tree, ErrorObject> {
        let mut all = Vec::new();
        walk(root, root, &mut all)?;
        all.retain(|(f, _)| f != ATTESTATION_FILE);
        all.sort();
        let text = std::fs::read_to_string(root.join(BUILT)).unwrap_or_default();
        let note: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
        let products = manifest.map(products).unwrap_or_default();
        let hash_then = |f: &str| {
            // Before the source was noted, the files were the whole document.
            let h = note.get("files").unwrap_or(&note).get(f)?;
            can_be_built(&products, f).then(|| h.as_str().unwrap_or_default().to_string())
        };
        let (made, sources): (Vec<_>, Vec<_>) =
            all.into_iter().partition(|(f, _)| hash_then(f).is_some());
        let source = note.get("source").and_then(|s| s.as_str());
        let stale = !made.is_empty() && source.is_some_and(|s| s != hash_of(&sources).to_hex());
        let (built, changed): (Vec<_>, Vec<_>) = made
            .into_iter()
            .partition(|(f, h)| hash_then(f) == Some(h.to_string()));
        let mut files = sources;
        files.extend(changed);
        files.sort();
        Ok(Tree {
            files,
            built,
            stale,
        })
    }
}

/// The files the manifest runs or loads that are in the module's folder: the
/// library of a T2 driver, a program named with a `/`.
pub fn products(manifest: &Manifest) -> Vec<PathBuf> {
    let drivers = manifest.entry.driver.iter();
    let files = drivers.filter_map(|d| match &d.library {
        Some(l) => Some(l.as_str()),
        None => d
            .command
            .first()
            .map(String::as_str)
            .filter(|c| c.contains('/')),
    });
    let own = files.map(|f| PathBuf::from(f.strip_prefix("{root}/").unwrap_or(f)));
    own.filter(|f| stays_inside(f)).collect()
}

/// Whether a file name is one of a shared library.
pub fn is_shared_library(name: &str) -> bool {
    [".so", ".dylib"].iter().any(|e| name.ends_with(e)) || name.contains(".so.")
}

fn can_be_built(products: &[PathBuf], file: &str) -> bool {
    let file = Path::new(file);
    let name = file.file_name().unwrap_or_default().to_string_lossy();
    let mut all = products.iter();
    all.any(|p| p == file || (is_shared_library(&name) && p.parent() == file.parent()))
}

/// A relative path without `..`.
fn stays_inside(p: &Path) -> bool {
    use std::path::Component::{CurDir, Normal};
    p.components().all(|c| matches!(c, Normal(_) | CurDir))
}

/// Notes that `files` (relative to `root`) were built from the module's
/// sources as they are now, so that its hash is that of the sources.
pub fn record_built(root: &Path, files: &[PathBuf]) -> Result<(), ErrorObject> {
    let mut hashes = BTreeMap::new();
    for f in files {
        let bytes = std::fs::read(root.join(f)).map_err(|e| io_err(&root.join(f), e))?;
        let hash = Hash256(*blake3::hash(&bytes).as_bytes());
        hashes.insert(slashed(f), hash.to_string());
    }
    let mut sources = Vec::new();
    walk(root, root, &mut sources)?;
    sources.retain(|(f, _)| f != ATTESTATION_FILE && !hashes.contains_key(f));
    sources.sort();
    let note = serde_json::json!({"files": hashes, "source": hash_of(&sources).to_hex()});
    let path = root.join(BUILT);
    std::fs::create_dir_all(path.parent().unwrap_or(root)).map_err(|e| io_err(&path, e))?;
    let text = serde_json::to_string_pretty(&note).unwrap_or_default() + "\n";
    std::fs::write(&path, text).map_err(|e| io_err(&path, e))
}

/// A relative path with `/` between its parts.
fn slashed(p: &Path) -> String {
    let parts = p.components().map(|c| c.as_os_str().to_string_lossy());
    parts.collect::<Vec<_>>().join("/")
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, Hash256)>) -> Result<(), ErrorObject> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| io_err(dir, e))?
        .collect::<Result<_, _>>()
        .map_err(|e| io_err(dir, e))?;
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let path = e.path();
        if [".git", "__pycache__", ".fem"]
            .iter()
            .any(|n| e.file_name() == *n)
        {
            continue;
        }
        let rel = slashed(path.strip_prefix(root).expect("inside root"));
        let ft = e.file_type().map_err(|e| io_err(&path, e))?;
        if ft.is_symlink() {
            let target = std::fs::read_link(&path).map_err(|e| io_err(&path, e))?;
            let h = blake3::hash(target.to_string_lossy().as_bytes());
            out.push((rel, Hash256(*h.as_bytes())));
        } else if ft.is_dir() {
            walk(root, &path, out)?;
        } else if !ft.is_file() {
            // Reading a named pipe would wait for ever.
            let m = format!(
                "{} is neither a file nor a folder; a module has only those and links",
                path.display()
            );
            return Err(ErrorObject::new(codes::HOST_MANIFEST, m)
                .with_hint("remove it from the folder of the module"));
        } else {
            let bytes = std::fs::read(&path).map_err(|e| io_err(&path, e))?;
            out.push((rel, Hash256(*blake3::hash(&bytes).as_bytes())));
        }
    }
    Ok(())
}

/// Reads and checks one module folder.
pub fn load_module(root: &Path, origin: Origin) -> Result<ModuleRecord, ErrorObject> {
    let mpath = root.join(MANIFEST_FILE);
    let text = std::fs::read_to_string(&mpath).map_err(|e| io_err(&mpath, e))?;
    let manifest: Manifest = fem_schema::from_toml(&text).map_err(|e| {
        let o = ErrorObject::new(codes::HOST_MANIFEST, format!("{}: {e}", mpath.display()))
            .with_detail("path", mpath.display().to_string());
        let first = match &e {
            fem_schema::SchemaError::Invalid { problems, .. } => problems.first(),
            _ => None,
        };
        match first.and_then(|p| p.suggestion.clone().or_else(|| p.help.clone())) {
            Some(h) => o.with_hint(h),
            None => o,
        }
    })?;
    let id = ModuleId::new(manifest.module.id.as_str());
    check_id(&id, origin, root)?;
    let version = Version::parse(manifest.module.version.as_str()).map_err(|e| {
        ErrorObject::new(
            codes::HOST_MANIFEST,
            format!("{}: version: {e}", mpath.display()),
        )
    })?;
    let ty = manifest.module.type_.to_string();
    if !manifest
        .interface
        .implements
        .iter()
        .any(|i| i.as_str().split('/').next() == Some(ty.as_str()))
    {
        return Err(ErrorObject::new(
            codes::HOST_MANIFEST,
            format!(
                "{}: module type {ty} but [interface] implements does not list {ty}/<major>",
                mpath.display()
            ),
        ));
    }
    check_contents(&manifest).map_err(|(code, m)| {
        ErrorObject::new(code, format!("{}: {m}", mpath.display()))
            .with_detail("path", mpath.display().to_string())
    })?;
    let tree = Tree::read(root, Some(&manifest))?;
    let hash = hash_of(&tree.files);
    let run_hash = match tree.built.is_empty() {
        true => hash,
        false => hash_of(&[&tree.files[..], &tree.built].concat()),
    };
    Ok(ModuleRecord {
        license: manifest.module.license.clone().unwrap_or_default(),
        hash,
        run_hash,
        built: tree.built.into_iter().map(|(f, _)| f).collect(),
        stale_build: tree.stale,
        manifest_hash: Hash256(*blake3::hash(text.as_bytes()).as_bytes()),
        id,
        version,
        manifest,
        root: root.to_path_buf(),
        origin,
    })
}

/// What the manifest's schema cannot say: the unit aliases and the units of
/// the ports parse, and `[parameters]` and `[geometry]` are JSON Schemas.
fn check_contents(m: &Manifest) -> Result<(), (fem_ids::ErrorCode, String)> {
    let table =
        crate::negotiate::unit_table(m).map_err(|e| (e.code(), format!("[units] aliases: {e}")))?;
    let sides = m.ports.iter().flat_map(|p| [&p.inputs, &p.outputs]);
    for d in &m.entry.driver {
        let out = d.library.as_deref().filter(|l| !stays_inside(Path::new(l)));
        if let Some(l) = out {
            let m = format!(
                "library {l:?} is outside of the module's folder; the hash in modules.lock would not cover it"
            );
            return Err((codes::HOST_MANIFEST, m));
        }
    }
    for (port, p) in sides.flatten() {
        for (path, u) in &p.units {
            table
                .parse(u)
                .map_err(|e| (e.code(), format!("unit of {port}/{path}, {u:?}: {e}")))?;
        }
    }
    let own = format!("ext.{}.", m.module.id.as_str());
    let operators = m.provides.iter().flat_map(|p| &p.operator);
    for o in operators {
        let no = |why: String| {
            let m = format!("operator {}: {why}", o.name.as_str());
            Err((codes::HOST_MANIFEST, m))
        };
        let short = o.name.strip_prefix(&own).unwrap_or(&o.name);
        if short.starts_with("ext.") || short.contains('.') {
            return no(format!(
                "the name is one word, or {own}<word> with the id of this module"
            ));
        }
        let time = o.class.split('.').next() == Some("time");
        if time && o.eval_service.is_none() {
            return no("an operator of the class time needs an eval_service".into());
        }
        if time && (o.args.is_empty() || o.derivative.is_some() || o.linear == Some(false)) {
            return no("an operator of the class time acts on a field, its first argument, and is linear in it: no `derivative` and no `linear = false`".into());
        }
        if time && o.args[1..].iter().any(|a| a.shape.as_str() != "scalar") {
            return no("the arguments after the field are numbers: shape = \"scalar\"".into());
        }
    }
    let mut hooks: Vec<&str> = Vec::new();
    for h in m.provides.iter().flat_map(|p| &p.hook) {
        let name = h.name.as_str();
        if hooks.contains(&name) {
            let m = format!("[[provides.hook]] {name} is there twice");
            return Err((codes::HOST_MANIFEST, m));
        }
        if fem_schema::hook::descriptor(name).is_none() {
            let all: Vec<&str> = fem_schema::hook::descriptors().map(|(n, _)| n).collect();
            let m = format!(
                "[[provides.hook]] {name}: this kernel has no such hook; it has {}",
                all.join(", ")
            );
            return Err((codes::HOST_MANIFEST, m));
        }
        hooks.push(name);
    }
    if let Some(s) = m.tests.as_ref().and_then(|t| t.conformance.as_ref()) {
        let all = m.interface.implements.iter();
        let all: Vec<&str> = all.map(|i| i.as_str()).collect();
        if !all.contains(&s.as_str()) {
            let m = format!(
                "[tests] conformance = {s:?}: the suite of a module is that of its interface, {}",
                all.join(" or ")
            );
            return Err((codes::HOST_MANIFEST, m));
        }
    }
    if let Some(t) = &m.module.timeout {
        let no = |e| (codes::HOST_MANIFEST, format!("[module] timeout: {e}"));
        crate::negotiate::seconds(t, fem_units::UnitTable::builtin()).map_err(no)?;
    }
    for (name, s) in [("parameters", &m.parameters), ("geometry", &m.geometry)] {
        let s = serde_json::Value::Object(s.clone());
        fem_schema::check_value(&s, &serde_json::json!({}), name).map_err(|e| {
            (
                codes::HOST_MANIFEST,
                format!("[{name}] is not a JSON Schema: {e}"),
            )
        })?;
    }
    Ok(())
}

/// D-105: `fem.*` is reserved for kernel-shipped modules and `ext.*` for
/// service names.
fn check_id(id: &ModuleId, origin: Origin, root: &Path) -> Result<(), ErrorObject> {
    if is_reserved(id, origin) {
        let s = id.as_str();
        return Err(ErrorObject::new(
            codes::REGISTRY_ID_RESERVED,
            format!(
                "module {s} in {}: ids starting with fem. are kept for modules shipped with the kernel, and ext. is the service namespace",
                root.display()
            ),
        )
        .with_hint("choose an id of the form <publisher>.<name>, e.g. mylab.my_mesher"));
    }
    Ok(())
}

fn is_reserved(id: &ModuleId, origin: Origin) -> bool {
    let s = id.as_str();
    s.starts_with("ext.") || (s.starts_with("fem.") && origin != Origin::Builtin)
}

/// The source of a reference module, as `modules/` of the kernel's own
/// repository has them: a Rust crate whose library is not built there. It
/// cannot be meant to run from there, so whoever works in a clone of the
/// repository has no use for an error about its id.
fn is_reference_source(dir: &Path) -> bool {
    let text = std::fs::read_to_string(dir.join(MANIFEST_FILE)).unwrap_or_default();
    let Ok(m) = fem_schema::from_toml::<Manifest>(&text) else {
        return false;
    };
    let mut libraries = m.entry.driver.iter().filter_map(|d| d.library.as_deref());
    m.module.id.as_str().starts_with("fem.")
        && dir.join("Cargo.toml").is_file()
        && !libraries.any(|l| dir.join(l).exists())
}

/// Whether a module that is not shipped with the kernel may have this id
/// (D-105).
pub fn check_module_id(id: &ModuleId) -> Result<(), ErrorObject> {
    if is_reserved(id, Origin::Project) {
        return Err(ErrorObject::new(
            codes::REGISTRY_ID_RESERVED,
            format!(
                "module id {id}: ids starting with fem. are kept for modules shipped with the kernel, and ext. is the service namespace"
            ),
        )
        .with_hint("choose an id of the form <publisher>.<name>, e.g. mylab.my_mesher"));
    }
    Ok(())
}

/// Every module found on a search path.
#[derive(Clone, Debug, Default)]
pub struct Registry {
    modules: BTreeMap<ModuleId, ModuleRecord>,
    /// Modules left aside because `--module-dir` has the same id, with their
    /// folders.
    hidden: Vec<(ModuleId, PathBuf)>,
}

impl Registry {
    /// Scans the search path. A folder that is not there is skipped; a bad
    /// manifest or a duplicate id is an error (all of them are collected).
    pub fn scan(path: &SearchPath) -> Result<Registry, Vec<ErrorObject>> {
        match Registry::scan_all(path) {
            (reg, errors) if errors.is_empty() => Ok(reg),
            (_, errors) => Err(errors),
        }
    }

    /// The same with the good modules next to the errors, so that one bad
    /// module does not hide the others.
    pub fn scan_all(path: &SearchPath) -> (Registry, Vec<ErrorObject>) {
        let mut modules: BTreeMap<ModuleId, ModuleRecord> = BTreeMap::new();
        let mut errors = Vec::new();
        let mut hidden = Vec::new();
        for (dir, origin) in &path.dirs {
            let Ok(rd) = std::fs::read_dir(dir) else {
                continue;
            };
            // A folder of modules, or a module itself (`[dev] modules`).
            let mut subs: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .chain([dir.clone()])
                .filter(|p| p.join(MANIFEST_FILE).is_file())
                .filter(|p| *origin == Origin::Builtin || !is_reference_source(p))
                .collect();
            subs.sort();
            for sub in subs {
                match load_module(&sub, *origin) {
                    Ok(rec) => {
                        if let Some(prev) = modules.get(&rec.id) {
                            // `--module-dir` is searched first and wins, so
                            // that work on an installed module can go on in
                            // its own folder.
                            if prev.origin == Origin::Extra && rec.origin != Origin::Extra {
                                let real = |p: &Path| p.canonicalize().ok();
                                if real(&prev.root) != real(&rec.root) {
                                    hidden.push((rec.id, rec.root));
                                }
                                continue;
                            }
                            errors.push(
                                ErrorObject::new(
                                    codes::REGISTRY_ID_DUPLICATE,
                                    format!(
                                        "module id {} is installed twice: {} and {}",
                                        rec.id,
                                        prev.root.display(),
                                        rec.root.display()
                                    ),
                                )
                                .with_hint("remove one of the folders, or rename one module"),
                            );
                            continue;
                        }
                        modules.insert(rec.id.clone(), rec);
                    }
                    Err(e) => errors.push(e),
                }
            }
        }
        (Registry { modules, hidden }, errors)
    }

    /// Adds a module, or puts it in the place of the one with its id.
    pub fn insert(&mut self, rec: ModuleRecord) {
        self.modules.insert(rec.id.clone(), rec);
    }

    /// A registry from records already loaded (tests, `fem modules add`).
    pub fn from_records(records: impl IntoIterator<Item = ModuleRecord>) -> Registry {
        Registry {
            modules: records.into_iter().map(|r| (r.id.clone(), r)).collect(),
            hidden: Vec::new(),
        }
    }

    /// Every module, by id.
    pub fn modules(&self) -> impl Iterator<Item = &ModuleRecord> {
        self.modules.values()
    }

    /// The folder that is not used because `--module-dir` or
    /// `[modules] search_path` has a module with the same id.
    pub fn hidden(&self, id: &ModuleId) -> Option<&Path> {
        let found = self.hidden.iter().find(|(h, _)| h == id);
        found.map(|(_, other)| other.as_path())
    }

    /// One module.
    pub fn get(&self, id: &ModuleId) -> Option<&ModuleRecord> {
        self.modules.get(id)
    }

    /// Resolves `use = "id@range"` (D-104): the module must be installed in
    /// a version the range accepts.
    pub fn resolve(&self, module_ref: &str) -> Result<&ModuleRecord, ErrorObject> {
        let (id, range) = split_ref(module_ref)?;
        let Some(rec) = self.modules.get(&ModuleId::new(id)) else {
            let mut e = ErrorObject::new(
                codes::PLAN_MODULE_MISSING,
                format!("module {id} is not installed"),
            );
            if let Some(s) = self.suggest(id) {
                e = e.with_hint(format!("did you mean {s}?"));
            }
            return Err(e);
        };
        if !range.matches(&rec.version) {
            return Err(ErrorObject::new(
                codes::PLAN_MODULE_MISSING,
                format!(
                    "{module_ref}: installed version {} is outside the range",
                    rec.version
                ),
            )
            .with_hint(match rec.version.major {
                // Before 1.0 the second number is the one that may break.
                0 => format!("write `{id}@^0.{}`", rec.version.minor),
                n => format!("write `{id}@^{n}`"),
            }));
        }
        Ok(rec)
    }

    /// The installed module whose id is closest to a misspelled one.
    pub fn suggest(&self, id: &str) -> Option<String> {
        let all: Vec<String> = self.modules.keys().map(ModuleId::to_string).collect();
        // The publisher is often left out: `box_mesher`.
        let last = |s: &str| s.rsplit('.').next().unwrap_or_default().to_string();
        fem_schema::suggest(id, &all).or_else(|| {
            let short: Vec<String> = all.iter().map(|k| last(k)).collect();
            let hit = fem_schema::suggest(&last(id), &short)?;
            let k = short.iter().position(|s| *s == hit)?;
            Some(all[k].clone())
        })
    }

    /// The ids of the installed modules of one type.
    pub fn of_type(&self, ty: &str) -> Vec<String> {
        let all = self.modules.values().filter(|m| m.module_type() == ty);
        all.map(|m| m.id.to_string()).collect()
    }
}

/// A module that a program hands to the host itself, next to the installed
/// ones: `fem conform` gives the module under test and the parts around it.
#[derive(Clone)]
pub struct GivenModule {
    /// The module. Its origin decides whether it is admitted without a
    /// conformance record, like that of an installed one.
    pub record: ModuleRecord,
    /// Opens it when it is code of that program; `None` starts one of the
    /// drivers in its folder.
    pub open: Option<OpenModule>,
}

/// Makes the handle of a [`GivenModule`].
pub type OpenModule = std::sync::Arc<dyn Fn() -> Box<dyn crate::ModuleHandle> + Send + Sync>;

impl std::fmt::Debug for GivenModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("GivenModule")
            .field(&self.record.label())
            .finish()
    }
}

/// Splits `"id@range"`. A bare major (`^1`, `1`) is a caret range.
pub fn split_ref(module_ref: &str) -> Result<(&str, VersionReq), ErrorObject> {
    let (id, range) = module_ref.split_once('@').ok_or_else(|| {
        ErrorObject::new(
            codes::PLAN_PROBLEM,
            format!("module reference {module_ref:?} has no @version range"),
        )
    })?;
    let req = VersionReq::parse(range).map_err(|e| {
        ErrorObject::new(
            codes::PLAN_PROBLEM,
            format!("module reference {module_ref:?}: bad version range: {e}"),
        )
    })?;
    Ok((id, req))
}

/// `[modules] update` (D-105).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum UpdatePolicy {
    /// Only the locked version (default).
    #[default]
    Locked,
    /// Same major.minor.
    Patch,
    /// Same major.
    Minor,
    /// Anything the range allows.
    Major,
}

impl UpdatePolicy {
    /// Reads `"locked" | "patch" | "minor" | "major"`.
    pub fn parse(s: &str) -> Option<UpdatePolicy> {
        Some(match s {
            "locked" => UpdatePolicy::Locked,
            "patch" => UpdatePolicy::Patch,
            "minor" => UpdatePolicy::Minor,
            "major" => UpdatePolicy::Major,
            _ => return None,
        })
    }

    /// May a lock pinned at `from` move to `to`?
    pub fn allows(self, from: &Version, to: &Version) -> bool {
        match self {
            UpdatePolicy::Locked => from == to,
            UpdatePolicy::Patch => from.major == to.major && from.minor == to.minor,
            UpdatePolicy::Minor => from.major == to.major,
            UpdatePolicy::Major => true,
        }
    }
}

/// `modules.lock` next to a problem file.
#[derive(Clone, Debug, PartialEq)]
pub struct ModulesLock {
    /// The entries, by id.
    pub entries: BTreeMap<String, LockedModule>,
}

/// File name of the lock.
pub const LOCK_FILE: &str = "modules.lock";

impl ModulesLock {
    /// An empty lock.
    pub fn empty() -> ModulesLock {
        ModulesLock {
            entries: BTreeMap::new(),
        }
    }

    /// Reads a lock file; a missing file is an empty lock.
    pub fn load(path: &Path) -> Result<ModulesLock, ErrorObject> {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(ModulesLock::empty()),
            Err(e) => return Err(io_err(path, e)),
        };
        let lock: Lock = fem_schema::from_toml(&text).map_err(|e| {
            ErrorObject::new(
                codes::HOST_LOCK_MISMATCH,
                format!("{}: {e}", path.display()),
            )
        })?;
        Ok(ModulesLock {
            entries: lock
                .module
                .into_iter()
                .map(|m| (m.id.to_string(), m))
                .collect(),
        })
    }

    /// Writes the lock as TOML.
    pub fn save(&self, path: &Path) -> Result<(), ErrorObject> {
        let mut s = String::from(
            "# modules.lock: exact module versions and content hashes.\n# Written by `fem modules lock` and the first `fem run`; edit by hand only to remove entries.\nlock_version = 1\n",
        );
        for m in self.entries.values() {
            let v = serde_json::to_value(m).expect("serializes");
            let t: toml::Value = serde_json::from_value(v).expect("json to toml");
            let mut table = toml::Table::new();
            table.insert("module".into(), toml::Value::Array(vec![t]));
            let text = toml::to_string(&table).expect("toml");
            s.push('\n');
            s.push_str(&text);
        }
        // Whole or not at all, for a run that reads it at the same time.
        let tmp = path.with_extension(format!("lock.{}", std::process::id()));
        let done = std::fs::write(&tmp, s).and_then(|()| std::fs::rename(&tmp, path));
        done.map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            io_err(path, e)
        })
    }

    /// The entry for a module.
    pub fn get(&self, id: &ModuleId) -> Option<&LockedModule> {
        self.entries.get(id.as_str())
    }

    /// Pins a module as installed now; keeps an existing conformance
    /// record when the hash did not change.
    pub fn pin(&mut self, rec: &ModuleRecord) {
        // The same content keeps its conformance result and its source.
        let keep = self
            .entries
            .get(rec.id.as_str())
            .filter(|m| m.hash.as_str() == rec.hash.to_hex())
            .map(|m| (m.conformance.clone(), m.source.clone()))
            .unwrap_or_default();
        let v = serde_json::json!({
            "id": rec.id.as_str(),
            "version": rec.version.to_string(),
            "path": rec.root.display().to_string(),
            "hash": rec.hash.to_hex(),
            "manifest_hash": rec.manifest_hash.to_hex(),
            "license": rec.license,
            "interfaces": rec.manifest.interface.implements.iter().map(|i| i.to_string()).collect::<Vec<_>>(),
        });
        let mut m: LockedModule = serde_json::from_value(v).expect("lock entry");
        if rec.license.is_empty() {
            m.license = None;
        }
        (m.conformance, m.source) = keep;
        self.entries.insert(rec.id.to_string(), m);
    }

    /// Records where a pinned module was fetched from (D-105).
    pub fn set_source(&mut self, id: &ModuleId, git: &str, commit: &str) {
        if let Some(m) = self.entries.get_mut(id.as_str()) {
            m.source = Some(LockedModuleSource {
                git: git.to_string(),
                commit: commit.to_string(),
            });
        }
    }

    /// Records what `fem conform` found for a pinned module.
    pub fn set_conformance(&mut self, id: &ModuleId, c: LockedModuleConformance) {
        if let Some(m) = self.entries.get_mut(id.as_str()) {
            m.conformance = Some(c);
        }
    }

    /// The conformance record of a module when an older major version of the
    /// suite wrote it, and that version: worth another `fem conform`.
    pub fn outdated_suite(&self, id: &ModuleId) -> Option<&str> {
        let c = self.get(id)?.conformance.as_ref()?;
        let suite = c.suite.as_deref()?;
        let major = |v: &str| Version::parse(v).map_or(0, |v| v.major);
        (major(suite) < major(CONFORMANCE_SUITE)).then_some(suite)
    }
}

/// Version of the conformance suites (semver): a new test is a minor bump.
/// It is here because the host reads the records they leave (D-116).
pub const CONFORMANCE_SUITE: &str = "1.1.0";

/// What checking an installed module against the lock found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LockState {
    /// Pinned, same hash, conformance passed.
    Ok,
    /// Not in the lock.
    Unpinned,
    /// Pinned with no passing conformance record (D-116).
    NotConformant,
}

/// Checks one module against the lock (D-016, D-105, D-116). Errors:
/// `host.lock_mismatch` (same version, other content),
/// `registry.update_blocked` (version moved beyond the policy).
pub fn check_lock(
    lock: &ModulesLock,
    rec: &ModuleRecord,
    policy: UpdatePolicy,
) -> Result<LockState, ErrorObject> {
    let Some(m) = lock.get(&rec.id) else {
        return Ok(LockState::Unpinned);
    };
    let pinned = Version::parse(m.version.as_str()).map_err(|e| {
        ErrorObject::new(
            codes::HOST_LOCK_MISMATCH,
            format!("modules.lock: {}: {e}", rec.id),
        )
    })?;
    if pinned != rec.version {
        if !policy.allows(&pinned, &rec.version) {
            return Err(ErrorObject::new(
                codes::REGISTRY_UPDATE_BLOCKED,
                format!(
                    "{} is locked at {pinned} but {} is installed; [modules] update = {policy:?} does not allow it",
                    rec.id, rec.version
                ),
            )
            .with_hint("run `fem modules lock` to accept the new version"));
        }
        return Ok(LockState::Unpinned);
    }
    if m.hash.as_str() != rec.hash.to_hex() {
        return Err(ErrorObject::new(
            codes::HOST_LOCK_MISMATCH,
            format!(
                "{}: installed files differ from modules.lock (hash {} , locked {})",
                rec.label(),
                &rec.hash.to_hex()[..12],
                &m.hash.as_str()[..12]
            ),
        )
        .with_module(rec.id.as_str())
        .with_hint("if the change is intended, bump the module's version and run `fem modules lock`; `fem modules diff` shows what changed"));
    }
    // A result holds for the files that were tested (D-105).
    let passed = m.conformance.as_ref().is_some_and(|c| {
        let tested = c
            .tree_hash
            .as_ref()
            .is_none_or(|h| h.as_str() == m.hash.as_str());
        c.passed == Some(true) && tested
    });
    Ok(if passed {
        LockState::Ok
    } else {
        LockState::NotConformant
    })
}

/// One line of `fem modules diff`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiffLine {
    /// Only in the second folder.
    Added(String),
    /// Only in the first folder.
    Removed(String),
    /// In both, different content.
    Changed(String),
}

/// What changed between two installed copies of a module: `git diff
/// --no-index --stat` when git is available and both folders are git
/// work trees, else per-file hashes (D-105).
pub fn diff(a: &Path, b: &Path) -> Result<(Vec<DiffLine>, Option<String>), ErrorObject> {
    let fa = tree_files(a)?;
    let fb = tree_files(b)?;
    let ma: BTreeMap<_, _> = fa.into_iter().collect();
    let mb: BTreeMap<_, _> = fb.into_iter().collect();
    let mut lines = Vec::new();
    for (k, h) in &ma {
        match mb.get(k) {
            None => lines.push(DiffLine::Removed(k.clone())),
            Some(h2) if h2 != h => lines.push(DiffLine::Changed(k.clone())),
            _ => {}
        }
    }
    for k in mb.keys() {
        if !ma.contains_key(k) {
            lines.push(DiffLine::Added(k.clone()));
        }
    }
    let git = if a.join(".git").exists() && b.join(".git").exists() {
        std::process::Command::new("git")
            .args(["diff", "--no-index", "--stat", "--"])
            .arg(a)
            .arg(b)
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
    } else {
        None
    };
    Ok((lines, git))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(unix)]
    fn a_pipe_in_a_module_folder_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.py"), "").unwrap();
        let pipe = dir.path().join("pipe");
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        let mut all = vec![];
        let e = walk(dir.path(), dir.path(), &mut all).unwrap_err();
        assert!(e.message.contains("neither a file nor a folder"), "{e:?}");
    }
}
