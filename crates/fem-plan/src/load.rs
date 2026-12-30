//! Phase 1, Load: the problem file, its includes, `--set` overrides, unit
//! aliases, schema validation with compiler-style diagnostics (D-070,
//! D-104), and every setting with the place its value came from.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use fem_ids::{Hash256, codes};
use fem_schema::diag::locate;
use fem_schema::generated::problem::ProblemFile;
use fem_schema::{Diagnostic, Diagnostics, Schema, Severity, check_toml, check_value, suggest};
use serde_json::{Value as Json, json};
use toml::{Table, Value as Toml};

use crate::PlanOptions;
use crate::diag::{Diags, Sources};
use crate::mixed;

/// What a run checks of its own results (D-137).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum Validate {
    /// Only what it needs to go on.
    Off,
    /// The cheap checks of every solution.
    #[default]
    Basic,
    /// Also the residual of every linear solve, and compiled kernels against
    /// the reference evaluator.
    Strict,
}

impl Validate {
    /// As in the problem file, whose schema has checked the word.
    pub fn parse(s: &str) -> Validate {
        match s {
            "off" => Validate::Off,
            "strict" => Validate::Strict,
            _ => Validate::Basic,
        }
    }
}

/// Where a setting's value came from (D-104).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// A command-line flag.
    Flag,
    /// `~/.fem/config.toml`.
    Config,
    /// The problem file.
    Problem,
    /// The built-in default.
    Default,
}

impl Source {
    /// As in run.json.
    pub fn name(self) -> &'static str {
        match self {
            Source::Flag => "flag",
            Source::Config => "config",
            Source::Problem => "problem",
            Source::Default => "default",
        }
    }
}

/// One setting.
#[derive(Clone, Debug)]
pub struct Setting {
    /// Dotted key.
    pub key: String,
    /// Value.
    pub value: Json,
    /// Origin.
    pub source: Source,
}

/// The memory budget (D-065). fem-exec turns a share into bytes: only the
/// store knows the RAM of the machine.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum MemLimit {
    /// Bytes.
    Bytes(u64),
    /// Percent of the RAM, in (0, 100].
    Percent(f64),
}

/// The settings that shape the run, resolved.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Every setting, for run.json.
    pub list: Vec<Setting>,
    /// Cores for kernel tasks; `None` = physical cores minus one (D-072).
    pub threads: Option<usize>,
    /// I/O threads (D-071).
    pub io_threads: usize,
    /// `--deterministic` (D-054).
    pub deterministic: bool,
    /// Items per part with `--deterministic`; `None` = the runtime's default
    /// (D-071).
    pub chunk: Option<usize>,
    /// `off`, `compact`, `spread` or a core list (D-094).
    pub affinity: String,
    /// Cores kept back from kernel tasks (D-094).
    pub module_reserve: usize,
    /// Memory budget (D-065).
    pub budget: MemLimit,
    /// `off`, `transparent` or `reserved` (D-074).
    pub huge_pages: String,
    /// Smallest segment that gets huge pages, in bytes (D-074).
    pub huge_pages_min: usize,
    /// Dev mode (D-023).
    pub dev: bool,
    /// Module update policy (D-105).
    pub update: String,
    /// Largest batch (D-101).
    pub batch_max_entries: usize,
    /// Nesting limit of service calls (D-098).
    pub max_service_depth: u32,
    /// Number the dofs for a small bandwidth (D-083).
    pub renumber: bool,
    /// Build the topology the modules declare up front (D-077), not only
    /// when something asks for it.
    pub topology_declared: bool,
    /// `[diagnostics] validate` (D-137).
    pub validate: Validate,
    /// `[diagnostics] keep_intermediates`.
    pub keep_intermediates: bool,
    /// Go on with half the time step after a numerical failure.
    pub retry_smaller_dt: bool,
    /// Extra module folders from `[modules] search_path` and `[dev]
    /// modules`.
    pub search_path: Vec<PathBuf>,
}

/// A loaded problem.
#[derive(Clone, Debug)]
pub struct Problem {
    /// The path as given.
    pub path: PathBuf,
    /// Its folder (relative paths in it start here).
    pub dir: PathBuf,
    /// problem.toml as run: after includes and --set (D-104).
    pub text: String,
    /// The files it came from, for messages.
    pub sources: Sources,
    /// BLAKE3 of `text`.
    pub hash: Hash256,
    /// --set overrides in order.
    pub overrides: Vec<String>,
    /// The typed document.
    pub doc: ProblemFile,
    /// Resolved settings.
    pub settings: Settings,
    /// `--resume`: the run goes on from a checkpoint.
    pub resume: bool,
}

/// Name shown in diagnostics.
pub fn display_name(p: &Path) -> String {
    p.file_name()
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_else(|| p.display().to_string())
}

/// The folder a problem file is in.
fn folder_of(problem: &Path) -> PathBuf {
    let parent = problem.parent().map(Path::to_path_buf);
    let parent = parent.filter(|p| !p.as_os_str().is_empty());
    parent.unwrap_or_else(|| PathBuf::from("."))
}

/// The text of a problem file as a table; what is wrong with it goes to `d`.
fn parse(file: &str, raw: &str, d: &mut Diags) -> Option<Table> {
    if let Ok(t) = raw.parse() {
        return Some(t);
    }
    // The schema check renders TOML syntax errors with their place.
    if let Err(diags) = check_toml::<ProblemFile>(file, raw) {
        d.extend(diags);
    }
    None
}

/// `[units] system = "SI"` in the case that the schema has. The text keeps
/// its length, so that places in it stay right.
fn system_in_lower_case(text: &str, table: &Table) -> Option<String> {
    let name = table.get("units")?.get("system")?.as_str()?;
    let low = name.to_ascii_lowercase();
    if low == name || !["si", "nondimensional"].contains(&low.as_str()) {
        return None;
    }
    let is_it = |at: usize| {
        let before = text[..at].trim_end_matches(['"', '\'']).trim_end();
        let key = before.strip_suffix('=').map(str::trim_end);
        key.is_some_and(|k| k.ends_with("system"))
    };
    let at = text
        .match_indices(name)
        .map(|(at, _)| at)
        .find(|at| is_it(*at))?;
    Some(format!("{}{low}{}", &text[..at], &text[at + name.len()..]))
}

/// The file `problem` over the files it includes, with the `--set` values
/// in it.
fn merge(problem: &Path, raw: &str, table: &Table, set: &[String], d: &mut Diags) -> Table {
    let dir = folder_of(problem);
    let includes = includes_of(table);
    let mut inc = Includes {
        root: &dir,
        sources: vec![(display_name(problem), raw.to_string())],
        open: std::fs::canonicalize(problem).into_iter().collect(),
    };
    // The file itself wins over its includes.
    let mut merged = inc.merge(&includes, &dir, "include", d).table;
    d.sources = Sources {
        files: inc.sources,
        set: set.to_vec(),
    };
    let mut own = table.clone();
    own.remove("include");
    overlay(&mut merged, own);
    for o in set {
        if let Err(e) = apply_override(&mut merged, o) {
            d.error(
                codes::PROBLEM_OVERRIDE_INVALID,
                "",
                format!("--set {o}: {e}"),
            );
        }
    }
    if !includes.is_empty() {
        let all = includes.into_iter().map(Toml::String);
        merged.insert("include".into(), Toml::Array(all.collect()));
    }
    merged
}

/// What `fem check` would read: the problem file, the files it includes and
/// the `--set` values as one document, not checked against the schema. For
/// `fem keys`, which also helps with files that are not finished.
pub fn merged(problem: &Path, set: &[String]) -> Result<Json, Diags> {
    let file = display_name(problem);
    let mut d = Diags::new(Sources::one(&file, ""));
    let raw = match std::fs::read_to_string(problem) {
        Ok(t) => t,
        Err(e) => {
            let m = format!("cannot read {}: {e}", problem.display());
            d.error(codes::PLAN_FILE, "", m);
            return Err(d);
        }
    };
    d.sources = Sources::one(&file, &raw);
    let Some(table) = parse(&file, &raw, &mut d) else {
        return Err(d);
    };
    let all = merge(problem, &raw, &table, set, &mut d);
    match d.has_errors() {
        true => Err(d),
        false => Ok(json!(all)),
    }
}

/// Keys next to `use` that belong into its `params`: says so, when the
/// module is installed and has such a param (D-154).
fn misplaced(diags: &mut Diagnostics, text: &str, dir: &Path, opts: &PlanOptions) {
    let doc: Json = toml::from_str(text).unwrap_or_default();
    let mut registry = None;
    for x in &mut diags.0 {
        if x.code != codes::SCHEMA_UNKNOWN_KEY {
            continue;
        }
        let Some((at, key)) = x.path.rsplit_once('.') else {
            continue;
        };
        let in_field = at.strip_prefix("fields.").is_some_and(|f| !f.contains('.'));
        if in_field && ["use", "element"].contains(&key) {
            // What the README of an element module looks like it asks for.
            x.suggestion = None;
            x.help = Some("an element is chosen with `space = { element = \"...\" }`".into());
            continue;
        }
        let pointer = at.replace('[', "/").replace(']', "").replace('.', "/");
        let slot = doc.pointer(&format!("/{pointer}"));
        let Some(use_) = slot.and_then(|s| s["use"].as_str()) else {
            continue;
        };
        // Reading the manifests waits until a key asks for it.
        let registry = registry.get_or_insert_with(|| {
            let mut extra = opts.module_dirs.clone();
            for at in ["/modules/search_path", "/dev/modules"] {
                let list = doc.pointer(at).and_then(Json::as_array);
                let list = list.into_iter().flatten().filter_map(Json::as_str);
                extra.extend(list.map(|p| dir.join(p)));
            }
            let path = fem_host::SearchPath::of_project(&opts.project(), &extra, opts.isolated);
            fem_host::Registry::scan_all(&path).0
        });
        let Ok(m) = registry.resolve(use_) else {
            continue;
        };
        let params = m.manifest.parameters.get("properties");
        if params.is_some_and(|p| p.get(key).is_some()) {
            x.suggestion = Some(format!("did you mean `params.{key}`?"));
            x.help = Some(format!("`{key}` is a param of {}", m.id));
        }
    }
}

/// Phase 1. On failure the diagnostics say why.
pub fn load(opts: &PlanOptions) -> Result<Problem, Diags> {
    let file = display_name(&opts.problem);
    let raw = match std::fs::read_to_string(&opts.problem) {
        Ok(t) => t,
        Err(e) => {
            let mut d = Diags::new(Sources::one(&file, ""));
            d.error(
                codes::PLAN_FILE,
                "",
                format!("cannot read {}: {e}", opts.problem.display()),
            );
            return Err(d);
        }
    };
    let dir = folder_of(&opts.problem);
    let mut d = Diags::new(Sources::one(&file, &raw));
    let Some(mut table) = parse(&file, &raw, &mut d) else {
        return Err(d);
    };
    let includes = includes_of(&table);
    let plain = includes.is_empty() && opts.overrides.is_empty();
    let text = if plain {
        let low = system_in_lower_case(&raw, &table);
        if let Some(t) = low.as_ref().and_then(|t| t.parse().ok()) {
            table = t;
        }
        low.unwrap_or_else(|| raw.clone())
    } else {
        let mut merged = merge(&opts.problem, &raw, &table, &opts.overrides, &mut d);
        let sources = d.sources.files.clone();
        let sources = sources.iter().map(|(_, t)| t.as_str());
        let sources: Vec<&str> = sources.filter(|s| !s.is_empty()).collect();
        mixed::expand(&mut merged, &sources, &mut d);
        let text = toml::to_string(&merged).unwrap_or_default();
        system_in_lower_case(&text, &merged).unwrap_or(text)
    };
    if d.has_errors() {
        return Err(d);
    }
    if is_empty(&text) {
        let x = d.error(codes::PROBLEM_EMPTY, "", "this file has no problem tables");
        x.help = Some("start from a template: `fem new problem DIR --kind static`".into());
        x.notes = vec!["or copy an example: `fem new problem DIR --from E03`".into()];
        return Err(d);
    }
    let mut doc = match check_toml::<ProblemFile>(&file, &text) {
        Ok(doc) => doc,
        Err(mut diags) => {
            misplaced(&mut diags, &text, &dir, opts);
            d.extend(diags);
            return Err(d);
        }
    };
    let mut own = table;
    if plain && mixed::expand(&mut own, &[&text], &mut d) {
        match own.try_into() {
            Ok(x) => doc = x,
            Err(e) => {
                d.error(codes::PLAN_PROBLEM, "fields", e.to_string());
            }
        }
    }
    // Files a mesher reads (D-097) and node orderings: absolute, and there.
    let mut find = |f: &str, key: String| match std::fs::canonicalize(dir.join(f)) {
        Ok(p) => p.display().to_string(),
        Err(e) => {
            let m = format!("{}: {e}", dir.join(f).display());
            d.error(codes::PLAN_FILE, &key, m);
            f.to_string()
        }
    };
    if let Some(files) = doc.geometry.get_mut("files").and_then(|f| f.as_array_mut()) {
        for (k, f) in files.iter_mut().enumerate() {
            if let Some(p) = f.as_str() {
                *f = find(p, format!("geometry.files[{k}]")).into();
            }
        }
    }
    for (k, f) in doc
        .mesh
        .iter_mut()
        .flat_map(|m| &mut m.node_orderings)
        .enumerate()
    {
        *f = find(f, format!("mesh.node_orderings[{k}]"));
    }
    let merged: Table = text.parse().unwrap_or_default();
    let settings = settings(opts, &merged, &dir, &mut d);
    allowed(&doc, &mut d);
    if d.has_errors() {
        return Err(d);
    }
    Ok(Problem {
        path: opts.problem.clone(),
        dir,
        hash: Hash256(*blake3::hash(text.as_bytes()).as_bytes()),
        text,
        sources: d.sources,
        overrides: opts.overrides.clone(),
        doc,
        settings,
        resume: opts.resume.is_some(),
    })
}

/// `[diagnostics] allow` takes codes of warnings: an error stays one.
fn allowed(doc: &ProblemFile, d: &mut Diags) {
    let codes = doc.diagnostics.iter().flat_map(|x| &x.allow);
    for (k, code) in codes.enumerate() {
        if fem_ids::WARNINGS.iter().any(|w| w.code.as_str() == code) {
            continue;
        }
        let at = format!("diagnostics.allow[{k}]");
        if fem_ids::ERRORS.iter().any(|e| e.code.as_str() == code) {
            let m = format!("{code} is an error; only warnings can be allowed");
            d.error(codes::PLAN_BAD_VALUE, &at, m);
            continue;
        }
        let known: Vec<String> = fem_ids::WARNINGS
            .iter()
            .map(|w| w.code.to_string())
            .collect();
        let m = format!("there is no warning {code}");
        let x = d.error(codes::PLAN_BAD_VALUE, &at, m);
        x.suggestion = suggest(code, &known).map(|s| format!("did you mean \"{s}\"?"));
        x.help =
            Some("the code is in brackets after `warning`; `fem explain` lists them all".into());
    }
}

/// The `include` list of a file.
fn includes_of(t: &Table) -> Vec<String> {
    let list = t.get("include").and_then(Toml::as_array);
    let list = list.into_iter().flatten();
    list.filter_map(|v| v.as_str().map(String::from)).collect()
}

/// Tables read from included files, and the file each key came from.
#[derive(Default)]
struct Part {
    table: Table,
    /// Every key that is not a table, by its dotted path.
    from: BTreeMap<String, PathBuf>,
}

impl Part {
    fn of(table: Table, file: &Path) -> Part {
        fn leaves(t: &Table, at: &str, out: &mut Vec<String>) {
            for (k, v) in t {
                let key = join(at, k);
                match v {
                    Toml::Table(t) if !t.is_empty() => leaves(t, &key, out),
                    _ => out.push(key),
                }
            }
        }
        let mut keys = Vec::new();
        leaves(&table, "", &mut keys);
        let from = keys.into_iter().map(|k| (k, file.to_path_buf()));
        Part {
            from: from.collect(),
            table,
        }
    }

    /// The file that set `key` or something in it.
    fn file(&self, key: &str) -> Option<&Path> {
        let inside = format!("{key}.");
        let mut all = self.from.iter();
        let hit = all.find(|(k, _)| *k == key || k.starts_with(&inside));
        hit.map(|(_, f)| f.as_path())
    }
}

fn join(at: &str, key: &str) -> String {
    match at {
        "" => key.to_string(),
        at => format!("{at}.{key}"),
    }
}

/// Reads included files, and the ones these include (D-104).
struct Includes<'a> {
    /// The folder of the problem file, for the names in messages.
    root: &'a Path,
    /// The files read so far, with their names in messages.
    sources: Vec<(String, String)>,
    /// The files being read, one included by the other.
    open: Vec<PathBuf>,
}

impl Includes<'_> {
    fn name(&self, p: &Path) -> String {
        p.strip_prefix(self.root).unwrap_or(p).display().to_string()
    }

    /// The files of an `include` list in the folder `dir`, merged. `at` is
    /// where the list is, or what led to it, in the problem file.
    fn merge(&mut self, list: &[String], dir: &Path, at: &str, d: &mut Diags) -> Part {
        let mut all = Part::default();
        for (k, inc) in list.iter().enumerate() {
            let at = match at {
                "include" => format!("include[{k}]"),
                nested => nested.to_string(),
            };
            if let Some(mut p) = self.read(&dir.join(inc), &at, d) {
                let mut same = Vec::new();
                add(&mut all.table, std::mem::take(&mut p.table), "", &mut same);
                for key in same {
                    let files = (all.file(&key), p.file(&key));
                    // The same file by two ways says the same thing.
                    if files.0.is_some() && files.0 == files.1 {
                        continue;
                    }
                    let name = |f: Option<&Path>| f.map_or(inc.clone(), |f| self.name(f));
                    let m = format!(
                        "`{key}` is set by both {} and {}",
                        name(files.0),
                        name(files.1)
                    );
                    d.error(codes::PROBLEM_INCLUDE_CONFLICT, &at, m).help =
                        Some("set it in the problem file itself to choose".into());
                }
                for (k, f) in p.from {
                    all.from.entry(k).or_insert(f);
                }
            }
        }
        all
    }

    /// One file over the files it includes.
    fn read(&mut self, p: &Path, at: &str, d: &mut Diags) -> Option<Part> {
        let text = std::fs::read_to_string(p).map_err(|e| e.to_string());
        let table = text.and_then(|s| {
            let t = s.parse::<Table>().map_err(|e| e.to_string());
            self.sources.push((self.name(p), s));
            t
        });
        let mut table = match table {
            Ok(t) => t,
            Err(e) => {
                let m = format!("cannot read the included file {}: {e}", self.name(p));
                d.error(codes::PROBLEM_INCLUDE_MISSING, at, m);
                return None;
            }
        };
        let full = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        if self.open.contains(&full) {
            let m = format!("{} includes itself, over the files between", self.name(p));
            d.error(codes::PLAN_PROBLEM, at, m).help =
                Some("take one of the `include` lines out".into());
            return None;
        }
        let list = includes_of(&table);
        table.remove("include");
        self.open.push(full.clone());
        let dir = p.parent().unwrap_or(Path::new("."));
        let mut all = self.merge(&list, dir, at, d);
        self.open.pop();
        let own = Part::of(table, &full);
        overlay(&mut all.table, own.table);
        all.from.extend(own.from);
        Some(all)
    }
}

/// Adds `src` to `dst`; the keys that both have go to `same`.
fn add(dst: &mut Table, src: Table, at: &str, same: &mut Vec<String>) {
    for (k, v) in src {
        let key = join(at, &k);
        match (dst.get_mut(&k), v) {
            (Some(Toml::Table(a)), Toml::Table(b)) => add(a, b, &key, same),
            (Some(_), _) => same.push(key),
            (None, v) => {
                dst.insert(k, v);
            }
        }
    }
}

/// It says nothing about a problem: no table but settings of the run. One
/// error then stands for the many about what is missing.
fn is_empty(text: &str) -> bool {
    const SETTINGS: [&str; 14] = [
        "schema",
        "include",
        "meta",
        "units",
        "output",
        "checkpoint",
        "failure",
        "diagnostics",
        "runtime",
        "memory",
        "modules",
        "dev",
        "macros",
        "nonlinear",
    ];
    let t: Table = text.parse().unwrap_or_default();
    t.keys().all(|k| SETTINGS.contains(&k.as_str()))
}

/// `src` over `dst`: tables merge, anything else replaces.
fn overlay(dst: &mut Table, src: Table) {
    for (k, v) in src {
        match (dst.get_mut(&k), v) {
            (Some(Toml::Table(a)), Toml::Table(b)) => overlay(a, b),
            (_, v) => {
                dst.insert(k, v);
            }
        }
    }
}

/// `--set a.b.c=VALUE` (D-104): VALUE is TOML (`2`, `"x"`, `[1, 2]`,
/// `{ a = 1 }`); anything that does not parse is taken as a string.
pub fn apply_override(t: &mut Table, o: &str) -> Result<(), String> {
    let (path, val) = o
        .split_once('=')
        .ok_or("expected KEY=VALUE, e.g. time.dt0=\"0.5 s\"")?;
    let path = path.trim();
    if path.is_empty() || path.split('.').any(str::is_empty) {
        return Err(format!("bad key '{path}'"));
    }
    let val = val.trim();
    let v: Toml = match format!("v = {val}").parse::<Table>() {
        Ok(mut t) => t.remove("v").unwrap_or(Toml::String(val.into())),
        Err(_) => Toml::String(val.into()),
    };
    let segs: Vec<&str> = path.split('.').collect();
    let mut cur = t;
    for s in &segs[..segs.len() - 1] {
        let next = cur
            .entry(s.to_string())
            .or_insert_with(|| Toml::Table(Table::new()));
        cur = match next {
            Toml::Table(t) => t,
            _ => return Err(format!("`{s}` is not a table")),
        };
    }
    cur.insert(segs[segs.len() - 1].to_string(), v);
    Ok(())
}

fn get<'a>(t: &'a Table, path: &str) -> Option<&'a Toml> {
    let mut segs = path.split('.');
    let mut cur = t.get(segs.next()?)?;
    for s in segs {
        cur = cur.as_table()?.get(s)?;
    }
    Some(cur)
}

fn to_json(v: &Toml) -> Json {
    serde_json::to_value(v).unwrap_or(Json::Null)
}

/// `"60%"`, `"32G"`, `"512MiB"` or a number of bytes.
pub fn parse_limit(v: &Json) -> Result<MemLimit, String> {
    let text = v.as_str().unwrap_or_default().trim();
    if let Some(p) = text.strip_suffix('%') {
        let p: f64 = p
            .trim()
            .parse()
            .map_err(|_| format!("bad percentage '{text}'"))?;
        if !(0.0..=100.0).contains(&p) || p == 0.0 {
            return Err(format!("percentage '{text}' must be in (0, 100]"));
        }
        return Ok(MemLimit::Percent(p));
    }
    parse_bytes(v)
        .map(MemLimit::Bytes)
        .map_err(|e| format!("{e} or a share of the RAM, e.g. \"60%\""))
}

/// `"32G"`, `"512 MiB"` or a number of bytes.
pub fn parse_bytes(v: &Json) -> Result<u64, String> {
    if let Some(n) = v.as_u64() {
        return Ok(n);
    }
    let bad = || format!("bad size {v}: expected bytes, e.g. \"32G\", \"512 MiB\"");
    let s = v.as_str().ok_or_else(bad)?.trim();
    let t = s.trim_end_matches("iB").trim_end_matches('B');
    let (num, mul) = match t.chars().last() {
        Some('K') | Some('k') => (&t[..t.len() - 1], 1u64 << 10),
        Some('M') => (&t[..t.len() - 1], 1 << 20),
        Some('G') => (&t[..t.len() - 1], 1 << 30),
        Some('T') => (&t[..t.len() - 1], 1 << 40),
        _ => (t, 1),
    };
    let n: f64 = num
        .trim()
        .parse()
        .ok()
        .filter(|n: &f64| *n >= 0.0)
        .ok_or_else(bad)?;
    Ok((n * mul as f64) as u64)
}

fn folders(list: &Json, base: &Path) -> Vec<PathBuf> {
    let names = list.as_array().into_iter().flatten();
    names
        .filter_map(Json::as_str)
        .map(|s| base.join(s))
        .collect()
}

fn settings(opts: &PlanOptions, doc: &Table, dir: &Path, d: &mut Diags) -> Settings {
    let mut config = Table::new();
    if let Some(p) = &opts.config {
        let text = std::fs::read_to_string(p).map_err(|e| e.to_string());
        match text.and_then(|s| s.parse().map_err(|e| format!("{e}"))) {
            Ok(t) => {
                check_config(p, &t, d);
                config = t;
            }
            Err(e) => {
                let e = format!("cannot read {}: {e}", p.display());
                d.error(codes::PLAN_PROBLEM, "", e);
            }
        }
    }
    let mut list = Vec::new();
    let in_file = |key: &str| get(&config, key).or_else(|| get(doc, key)).is_some();
    // The LLD's name for `runtime.chunk`.
    let chunk_key = match in_file("runtime.deterministic_chunk") {
        true => "runtime.deterministic_chunk",
        false => "runtime.chunk",
    };
    // Machine settings: flag > config > problem > default; problem
    // content: flag > problem > default (D-104).
    let mut pick = |key: &str, flag: Option<Json>, machine: bool, default: Json| -> Json {
        let (value, source) = if let Some(v) = flag {
            (v, Source::Flag)
        } else if let Some(v) = machine.then(|| get(&config, key)).flatten() {
            (to_json(v), Source::Config)
        } else if let Some(v) = get(doc, key) {
            (to_json(v), Source::Problem)
        } else {
            (default, Source::Default)
        };
        list.push(Setting {
            key: key.into(),
            value: value.clone(),
            source,
        });
        value
    };
    let threads = pick(
        "runtime.threads",
        opts.threads.map(|n| json!(n)),
        true,
        json!("auto"),
    );
    let io = pick("runtime.io_threads", None, true, json!(2));
    let det = pick(
        "runtime.deterministic",
        opts.deterministic.then_some(json!(true)),
        true,
        json!(false),
    );
    let chunk = pick(chunk_key, None, true, Json::Null);
    let affinity = pick("runtime.affinity", None, true, json!("off"));
    let reserve = pick("runtime.module_reserve", None, true, json!(0));
    let huge = pick("memory.huge_pages", None, true, json!("off"));
    let huge_min = pick("memory.huge_pages_min", None, true, json!("32 MiB"));
    let budget = pick(
        "memory.budget",
        opts.mem.map(|b| json!(b)),
        true,
        json!("60%"),
    );
    let search = pick("modules.search_path", None, true, json!([]));
    let update = pick("modules.update", None, true, json!("locked"));
    let batch = pick(
        "runtime.batch_max_entries",
        None,
        true,
        json!(fem_host::batch::DEFAULT_MAX_ENTRIES),
    );
    let dev = pick(
        "dev.enabled",
        opts.dev.then_some(json!(true)),
        false,
        json!(false),
    );
    let _ = pick("units.check", None, false, json!("error"));
    let depth = pick(
        "runtime.max_service_depth",
        None,
        true,
        json!(fem_host::host::DEFAULT_MAX_DEPTH),
    );
    let renumber = pick("space.renumber", None, false, json!(true));
    let topology = pick("mesh.topology", None, false, json!("declared"));
    let on_numerical = pick("failure.on_numerical", None, false, json!("stop"));
    let validate = opts.validate.as_ref().map(|v| json!(v));
    let validate = pick("diagnostics.validate", validate, false, json!("basic"));
    let keep = pick(
        "diagnostics.keep_intermediates",
        opts.keep_intermediates.then_some(json!(true)),
        false,
        json!(false),
    );
    let threads = match &threads {
        Json::String(s) if s == "auto" => None,
        v => v.as_u64().map(|n| n.max(1) as usize),
    };
    let mut bad = |key: &str, e: String| {
        d.error(codes::PLAN_BAD_VALUE, key, e);
    };
    let budget = parse_limit(&budget).unwrap_or_else(|e| {
        bad("memory.budget", e);
        MemLimit::Percent(60.0)
    });
    let huge_pages_min = parse_bytes(&huge_min).unwrap_or_else(|e| {
        bad("memory.huge_pages_min", e);
        0
    });
    let huge_pages = huge.as_str().unwrap_or_default().to_string();
    if !["off", "transparent", "reserved"].contains(&huge_pages.as_str()) {
        let e = format!("{huge}: expected \"off\", \"transparent\" or \"reserved\"");
        bad("memory.huge_pages", e);
    }
    let count = |v: &Json, key: &str, min: u64, bad: &mut dyn FnMut(&str, String)| {
        let n = v.as_u64().filter(|n| *n >= min);
        if n.is_none() {
            bad(key, format!("{v}: expected a whole number, at least {min}"));
        }
        n.map(|n| n as usize)
    };
    let chunk = match &chunk {
        Json::Null => None,
        v => count(v, chunk_key, 1, &mut bad),
    };
    let module_reserve = count(&reserve, "runtime.module_reserve", 0, &mut bad).unwrap_or(0);
    let affinity = match &affinity {
        Json::String(s) => s.clone(),
        v => {
            bad("runtime.affinity", format!("{v}: expected a string"));
            "off".into()
        }
    };
    // Relative folders start at the file that names them.
    let from_config = get(&config, "modules.search_path").is_some();
    let config_dir = opts.config.as_deref().and_then(Path::parent);
    let base = config_dir.filter(|_| from_config).unwrap_or(dir);
    let mut search_path = folders(&search, base);
    let dev_modules = get(doc, "dev.modules").map(to_json);
    search_path.extend(folders(&dev_modules.unwrap_or_default(), dir));
    Settings {
        list,
        threads,
        io_threads: io.as_u64().unwrap_or(2).max(1) as usize,
        deterministic: det.as_bool().unwrap_or(false),
        chunk,
        affinity,
        module_reserve,
        budget,
        huge_pages,
        huge_pages_min: huge_pages_min as usize,
        dev: dev.as_bool().unwrap_or(false),
        update: update.as_str().unwrap_or("locked").to_string(),
        batch_max_entries: batch
            .as_u64()
            .map_or(fem_host::batch::DEFAULT_MAX_ENTRIES, |n| n.max(1) as usize),
        max_service_depth: depth
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(u32::MAX),
        validate: Validate::parse(validate.as_str().unwrap_or_default()),
        keep_intermediates: keep.as_bool().unwrap_or(false),
        renumber: renumber.as_bool().unwrap_or(true),
        topology_declared: topology != "on_demand",
        retry_smaller_dt: on_numerical == "retry_smaller_dt",
        search_path,
    }
}

/// The tables of `~/.fem/config.toml`: settings of the machine (D-104).
const CONFIG: [&str; 3] = ["runtime", "memory", "modules"];

/// Checks the config file against the schema these tables have in a problem
/// file. The place is in the message: the diagnostics point into the
/// problem file.
fn check_config(path: &Path, config: &Table, d: &mut Diags) {
    let mut schema = ProblemFile::schema_value().clone();
    schema["properties"]
        .as_object_mut()
        .expect("the problem schema has properties")
        .retain(|k, _| CONFIG.contains(&k.as_str()));
    schema["required"] = json!([]);
    let value = to_json(&Toml::Table(config.clone()));
    // The schema is the kernel's own, so it compiles.
    let list = check_value(&schema, &value, "").unwrap_or_default();
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let file = path.display().to_string();
    for p in list {
        let span = locate(&file, &text, &p.path, p.key.is_some());
        let place = span.map_or(file.clone(), |s| format!("{file}:{}:{}", s.line, s.column));
        let m = format!("{place}: {}", p.message);
        let x = d.error(p.code, "", m);
        x.suggestion = p.suggestion;
        x.help = p.help;
    }
}

/// Turns plain diagnostics into a list (helper for tests and the CLI).
pub fn only_errors(d: &Diagnostics) -> Vec<&Diagnostic> {
    d.0.iter()
        .filter(|x| x.severity == Severity::Error)
        .collect()
}
