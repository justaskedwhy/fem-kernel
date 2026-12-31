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
use crate::diag::{Diags, Origin, Sources};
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

    /// The word for it.
    pub fn name(self) -> &'static str {
        match self {
            Validate::Off => "off",
            Validate::Basic => "basic",
            Validate::Strict => "strict",
        }
    }
}

/// Where a setting's value came from (D-104).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// The command line: a flag or `--set`.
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
/// in it: one document without `include` (D-166).
fn merge(problem: &Path, raw: &str, table: &Table, set: &[String], d: &mut Diags) -> Table {
    let dir = folder_of(problem);
    let includes = includes_of(table);
    let full = std::fs::canonicalize(problem).unwrap_or_else(|_| problem.to_path_buf());
    let mut inc = Includes {
        root: &dir,
        sources: vec![(display_name(problem), raw.to_string())],
        paths: vec![full.clone()],
        by: vec![None],
        open: vec![full],
        replaced: vec![],
    };
    // The file itself wins over its includes.
    let mut all = inc.merge(&includes, 0, &dir, "include", d);
    let mut own = table.clone();
    own.remove("include");
    inc.over(&mut all, Part::of(own, 0));
    let said = inc.replaced.iter().map(|b| {
        let (wins, other) = (inc.place(&b.wins), inc.place(&b.other));
        format!("{}: {wins} replaces {other}", b.key)
    });
    let said: Vec<String> = said.collect();
    let by = inc.by.iter().map(|o| o.as_ref().map(|o| inc.place(o)));
    d.sources = Sources {
        by: by.collect(),
        files: inc.sources,
        origins: all.from,
        set: set.to_vec(),
        replaced: said,
        overruled: vec![],
    };
    let mut merged = all.table;
    for o in set {
        if let Err(e) = apply_override(&mut merged, o) {
            d.error(
                codes::PROBLEM_OVERRIDE_INVALID,
                "",
                format!("--set {o}: {e}"),
            );
        }
    }
    merged
}

/// What `fem check` would read: the problem file, the files it includes and
/// the `--set` values as one document, not checked against the schema. For
/// `fem keys`, which also helps with files that are not finished.
pub fn merged(problem: &Path, set: &[String]) -> Result<Json, Diags> {
    document(problem, set).map(|(all, _)| json!(all))
}

/// The same document as text, for `fem check --expanded`: a comment says
/// where each value of an included file or the command line is from.
pub fn expanded(problem: &Path, set: &[String]) -> Result<String, Diags> {
    let (all, sources) = document(problem, set)?;
    let text = toml::to_string(&all).unwrap_or_default();
    let mut out = String::with_capacity(text.len());
    // The table that a line is in, and the entries seen of each list.
    let mut at = String::new();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut open = String::new();
    for line in text.lines() {
        open.push_str(line);
        out.push_str(line);
        // A text over several lines is one value.
        let Ok(t) = open.parse::<Table>() else {
            open.push('\n');
            out.push('\n');
            continue;
        };
        let whole = !open.contains('\n');
        open.clear();
        let mut path = None;
        if let Some(name) = line.strip_prefix("[[").and_then(|l| l.strip_suffix("]]")) {
            let name = inside(name, &seen);
            let n = seen.entry(name.clone()).or_default();
            at = format!("{name}[{n}]");
            *n += 1;
            path = Some(at.clone());
        } else if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            at = inside(name, &seen);
        } else if let Some(k) = t.keys().next() {
            path = Some(join(&at, k)).filter(|p| sources.origins.contains_key(p));
        }
        let from = path.and_then(|p| sources.from(&p));
        if let Some(from) = from.filter(|_| whole) {
            out.push_str(&format!("  # {from}"));
        }
        out.push('\n');
    }
    Ok(out)
}

/// The path of the table with this header; lists of tables on the way get
/// the number of their last entry.
fn inside(header: &str, seen: &BTreeMap<String, usize>) -> String {
    let mut at = String::new();
    let mut parts = header.split('.').peekable();
    while let Some(part) = parts.next() {
        if !at.is_empty() {
            at.push('.');
        }
        at.push_str(part);
        if let Some(n) = seen.get(&at).filter(|_| parts.peek().is_some()) {
            at = format!("{at}[{}]", n - 1);
        }
    }
    at
}

fn document(problem: &Path, set: &[String]) -> Result<(Table, Sources), Diags> {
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
        false => Ok((all, d.sources)),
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
    // A direction by its letter is one by its number.
    for bc in doc.bc.iter_mut().filter(|bc| bc.use_.is_none()) {
        if let Some(c) = bc.params.get_mut("component") {
            let n = c
                .as_str()
                .and_then(|c| ["x", "y", "z"].iter().position(|x| *x == c));
            if let Some(n) = n {
                *c = json!(n);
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

/// Tables read from one or more files, and where each value came from.
#[derive(Default)]
struct Part {
    table: Table,
    /// The place of every key that is not a table, and of every entry of a
    /// list of tables, by its path in `table`.
    from: BTreeMap<String, Origin>,
}

/// A list of tables, such as `[[bc]]`: these add up.
fn tables(v: &Toml) -> Option<&Vec<Toml>> {
    let l = v.as_array()?;
    (!l.is_empty() && l.iter().all(Toml::is_table)).then_some(l)
}

/// A key that two files set to different values: the place of the value that
/// counts and that of the other one.
struct Both {
    key: String,
    wins: Origin,
    other: Origin,
}

impl Part {
    /// The table of the file with this number.
    fn of(table: Table, file: usize) -> Part {
        fn leaves(t: &Table, at: &str, out: &mut Vec<String>) {
            for (k, v) in t {
                let key = join(at, k);
                match v {
                    Toml::Table(t) if !t.is_empty() => leaves(t, &key, out),
                    v => match tables(v) {
                        Some(l) => out.extend((0..l.len()).map(|i| format!("{key}[{i}]"))),
                        None => out.push(key),
                    },
                }
            }
        }
        let mut keys = Vec::new();
        leaves(&table, "", &mut keys);
        let from = keys.into_iter().map(|path| {
            let at = path.clone();
            (path, Origin { file, path: at })
        });
        Part {
            from: from.collect(),
            table,
        }
    }

    /// Puts `src` over this one: tables merge, lists of tables add up, and
    /// for any other key `src` wins. The keys where that changes a value go
    /// to `both`.
    fn put(&mut self, src: Part, both: &mut Vec<Both>) {
        let Part { table, from } = src;
        put(&mut self.table, table, "", &mut self.from, &from, both);
    }
}

/// `p` is `key` or something in it.
fn is_in(p: &str, key: &str) -> bool {
    let rest = p.strip_prefix(key);
    rest.is_some_and(|r| r.is_empty() || r.starts_with(['.', '[']))
}

fn put(
    dst: &mut Table,
    src: Table,
    at: &str,
    have: &mut BTreeMap<String, Origin>,
    from: &BTreeMap<String, Origin>,
    both: &mut Vec<Both>,
) {
    for (k, v) in src {
        let key = join(at, &k);
        let first = |all: &BTreeMap<String, Origin>| {
            let hit = all.iter().find(|(p, _)| is_in(p, &key));
            hit.map(|(_, o)| o.clone())
        };
        match (dst.get_mut(&k), v) {
            (Some(Toml::Table(a)), Toml::Table(b)) => put(a, b, &key, have, from, both),
            (Some(a), b) if tables(a).is_some() && tables(&b).is_some() => {
                let (Toml::Array(a), Toml::Array(b)) = (a, b) else {
                    continue;
                };
                for (i, v) in b.into_iter().enumerate() {
                    let own = from.get(&format!("{key}[{i}]"));
                    // The same file by two ways says a thing once.
                    let there = (0..a.len()).any(|i| {
                        let o = have.get(&format!("{key}[{i}]"));
                        o.is_some() && o == own
                    });
                    if there {
                        continue;
                    }
                    if let Some(o) = own {
                        have.insert(format!("{key}[{}]", a.len()), o.clone());
                    }
                    a.push(v);
                }
            }
            (old, v) => {
                if let Some((wins, other)) = first(from).zip(first(have)) {
                    if old.is_some_and(|o| *o != v) && wins != other {
                        let key = key.clone();
                        both.push(Both { key, wins, other });
                    }
                }
                have.retain(|p, _| !is_in(p, &key));
                let own = from.iter().filter(|(p, _)| is_in(p, &key));
                have.extend(own.map(|(p, o)| (p.clone(), o.clone())));
                dst.insert(k, v);
            }
        }
    }
}

/// `src` over `dst`, as `include` does it: tables merge, lists of tables add
/// up, anything else replaces.
pub fn overlay(dst: &mut Table, src: Table) {
    let mut all = Part::of(std::mem::take(dst), 0);
    all.put(Part::of(src, 1), &mut Vec::new());
    *dst = all.table;
}

fn join(at: &str, key: &str) -> String {
    let key = match key.contains(['.', '[', ' ']) {
        true => format!("\"{key}\""),
        false => key.to_string(),
    };
    match at {
        "" => key,
        at => format!("{at}.{key}"),
    }
}

/// Reads included files, and the ones these include (D-104, D-166).
struct Includes<'a> {
    /// The folder of the problem file, for the names in messages.
    root: &'a Path,
    /// The files read so far, with their names in messages.
    sources: Vec<(String, String)>,
    /// Their paths.
    paths: Vec<PathBuf>,
    /// Which file has the `include` line of each, and which entry it is.
    by: Vec<Option<Origin>>,
    /// The files being read, one included by the other.
    open: Vec<PathBuf>,
    /// The keys for which a file wins over one it includes.
    replaced: Vec<Both>,
}

impl Includes<'_> {
    fn name(&self, p: &Path) -> String {
        p.strip_prefix(self.root).unwrap_or(p).display().to_string()
    }

    /// `file:line` of a value.
    fn place(&self, o: &Origin) -> String {
        let (name, text) = &self.sources[o.file];
        match locate(name, text, &o.path, false) {
            Some(s) => format!("{name}:{}", s.line),
            None => name.clone(),
        }
    }

    /// The files of an `include` list in the folder `dir`, merged. `by` is
    /// the file with the list; `at` is where the list is, or what led to it,
    /// in the problem file.
    fn merge(&mut self, list: &[String], by: usize, dir: &Path, at: &str, d: &mut Diags) -> Part {
        let mut all = Part::default();
        for (k, inc) in list.iter().enumerate() {
            let at = match at {
                "include" => format!("include[{k}]"),
                nested => nested.to_string(),
            };
            let line = Origin {
                file: by,
                path: format!("include[{k}]"),
            };
            if let Some(p) = self.read(&dir.join(inc), line, &at, d) {
                let mut both = Vec::new();
                all.put(p, &mut both);
                for b in both {
                    let m = format!(
                        "`{}` is set by both {} and {}",
                        b.key,
                        self.place(&b.other),
                        self.place(&b.wins)
                    );
                    d.error(codes::PROBLEM_INCLUDE_CONFLICT, &at, m).help =
                        Some("set it in the problem file itself to choose".into());
                }
            }
        }
        all
    }

    /// One file over the files it includes.
    fn read(&mut self, p: &Path, by: Origin, at: &str, d: &mut Diags) -> Option<Part> {
        let full = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        let text = std::fs::read_to_string(p).map_err(|e| e.to_string());
        let mut number = self.paths.iter().position(|q| *q == full);
        let table = text.and_then(|s| {
            let t = s.parse::<Table>().map_err(|e| e.to_string());
            if number.is_none() {
                number = Some(self.paths.len());
                self.sources.push((self.name(p), s));
                self.paths.push(full.clone());
                self.by.push(Some(by));
            }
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
        if self.open.contains(&full) {
            let m = format!("{} includes itself, over the files between", self.name(p));
            d.error(codes::PLAN_PROBLEM, at, m).help =
                Some("take one of the `include` lines out".into());
            return None;
        }
        let number = number.unwrap_or_default();
        let list = includes_of(&table);
        table.remove("include");
        self.open.push(full);
        let dir = p.parent().unwrap_or(Path::new("."));
        let mut all = self.merge(&list, number, dir, at, d);
        self.open.pop();
        self.over(&mut all, Part::of(table, number));
        Some(all)
    }

    /// Puts a file's own tables over those of the files it includes.
    fn over(&mut self, all: &mut Part, own: Part) {
        let mut both = Vec::new();
        all.put(own, &mut both);
        self.replaced.extend(both);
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
    let sources = d.sources.clone();
    let set = |key: &str| sources.set(key).and_then(|_| get(doc, key));
    let in_file = |key: &str| get(&config, key).or_else(|| get(doc, key)).is_some();
    // The LLD's name for `runtime.chunk`.
    const CHUNK: [&str; 2] = ["runtime.deterministic_chunk", "runtime.chunk"];
    let named = CHUNK.iter().find(|k| set(k).is_some());
    let named = named.or(CHUNK.iter().find(|k| in_file(k)));
    let chunk_key = *named.unwrap_or(&CHUNK[1]);
    let mut overruled = Vec::new();
    // The command line wins, then as `who` says (D-104, D-168).
    let mut pick = |key: &str, flag: Option<Json>, who: Who, default: Json| -> Json {
        let at_home = get(&config, key).filter(|_| who != Who::Problem);
        let here = get(doc, key);
        let (value, source) = match (flag, set(key), at_home, here) {
            (Some(v), ..) => (v, Source::Flag),
            (_, Some(v), ..) => (to_json(v), Source::Flag),
            (_, _, Some(_), Some(v)) if who == Who::Results => (to_json(v), Source::Problem),
            (_, _, Some(v), here) => {
                if let Some(o) = here.filter(|o| *o != v) {
                    let home = opts.config.as_deref().unwrap_or(Path::new(""));
                    let home = short(home);
                    let file = display_name(&opts.problem);
                    let file = sources.place_of(key).unwrap_or(file);
                    overruled.push(format!("{key} = {v} from {home}, not {o} from {file}"));
                }
                (to_json(v), Source::Config)
            }
            (_, _, None, Some(v)) => (to_json(v), Source::Problem),
            (_, _, None, None) => (default, Source::Default),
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
        Who::Machine,
        json!("auto"),
    );
    let io = pick("runtime.io_threads", None, Who::Machine, json!(2));
    let det = pick(
        "runtime.deterministic",
        opts.deterministic.then_some(json!(true)),
        Who::Results,
        json!(false),
    );
    let chunk = pick(chunk_key, None, Who::Machine, Json::Null);
    let affinity = pick("runtime.affinity", None, Who::Machine, json!("off"));
    let reserve = pick("runtime.module_reserve", None, Who::Machine, json!(0));
    let huge = pick("memory.huge_pages", None, Who::Machine, json!("off"));
    let huge_min = pick("memory.huge_pages_min", None, Who::Machine, json!("32 MiB"));
    let budget = pick(
        "memory.budget",
        opts.mem.map(|b| json!(b)),
        Who::Machine,
        json!("60%"),
    );
    let search = pick("modules.search_path", None, Who::Results, json!([]));
    let update = pick("modules.update", None, Who::Results, json!("locked"));
    let batch = pick(
        "runtime.batch_max_entries",
        None,
        Who::Machine,
        json!(fem_host::batch::DEFAULT_MAX_ENTRIES),
    );
    let dev = pick(
        "dev.enabled",
        opts.dev.then_some(json!(true)),
        Who::Problem,
        json!(false),
    );
    let _ = pick("units.check", None, Who::Problem, json!("error"));
    let depth = pick(
        "runtime.max_service_depth",
        None,
        Who::Machine,
        json!(fem_host::host::DEFAULT_MAX_DEPTH),
    );
    let renumber = pick("space.renumber", None, Who::Problem, json!(true));
    let topology = pick("mesh.topology", None, Who::Problem, json!("declared"));
    let on_numerical = pick("failure.on_numerical", None, Who::Problem, json!("stop"));
    let validate = opts.validate.as_ref().map(|v| json!(v));
    let validate = pick(
        "diagnostics.validate",
        validate,
        Who::Problem,
        json!("basic"),
    );
    let keep = pick(
        "diagnostics.keep_intermediates",
        opts.keep_intermediates.then_some(json!(true)),
        Who::Problem,
        json!(false),
    );
    d.sources.overruled = overruled;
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
    let of_home = |s: &Setting| s.key == "modules.search_path" && s.source == Source::Config;
    let from_config = list.iter().any(of_home);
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

/// Who has the say in a setting that the command line leaves open.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Who {
    /// `~/.fem/config.toml` before the problem file: threads, memory.
    Machine,
    /// The problem file before `~/.fem/config.toml`: what may change the
    /// results, so that a problem runs alike on every machine (D-168).
    Results,
    /// Only the problem file.
    Problem,
}

/// `~/.fem/config.toml` for a file in the home folder.
fn short(p: &Path) -> String {
    let home = fem_host::registry::home_dir();
    match home.and_then(|h| p.strip_prefix(h).ok().map(Path::to_path_buf)) {
        Some(rest) => format!("~/{}", rest.display()),
        None => p.display().to_string(),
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
