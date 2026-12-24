//! Phase 1, Load: the problem file, its includes, `--set` overrides, unit
//! aliases, schema validation with compiler-style diagnostics (D-070,
//! D-104), and every setting with the place its value came from.

use std::path::{Path, PathBuf};

use fem_ids::{Hash256, codes};
use fem_schema::generated::problem::ProblemFile;
use fem_schema::diag::locate;
use fem_schema::{Diagnostic, Diagnostics, Schema, Severity, check_toml, check_value};
use serde_json::{Value as Json, json};
use toml::{Table, Value as Toml};

use crate::PlanOptions;
use crate::diag::Diags;
use crate::mixed;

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

/// Phase 1. On failure the diagnostics say why.
pub fn load(opts: &PlanOptions) -> Result<Problem, Diags> {
    let file = display_name(&opts.problem);
    let raw = match std::fs::read_to_string(&opts.problem) {
        Ok(t) => t,
        Err(e) => {
            let mut d = Diags::new(&file, "");
            d.error(
                codes::PLAN_PROBLEM,
                "",
                format!("cannot read {}: {e}", opts.problem.display()),
            );
            return Err(d);
        }
    };
    let dir = opts
        .problem
        .parent()
        .map(Path::to_path_buf)
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| PathBuf::from("."));
    let mut d = Diags::new(&file, &raw);
    let table: Table = match raw.parse() {
        Ok(t) => t,
        Err(_) => {
            // The schema check renders TOML syntax errors with their place.
            if let Err(diags) = check_toml::<ProblemFile>(&file, &raw) {
                d.extend(diags);
            }
            return Err(d);
        }
    };
    let includes: Vec<String> = table
        .get("include")
        .and_then(Toml::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let text = if includes.is_empty() && opts.overrides.is_empty() {
        raw.clone()
    } else {
        let mut merged = Table::new();
        let mut sources = vec![raw.clone()];
        let mut origin: Vec<(String, String)> = Vec::new();
        for (k, inc) in includes.iter().enumerate() {
            let p = dir.join(inc);
            let t = std::fs::read_to_string(&p)
                .map_err(|e| e.to_string())
                .and_then(|s| {
                    let t = s.parse::<Table>().map_err(|e| e.to_string());
                    sources.push(s);
                    t
                });
            match t {
                Ok(t) => merge_include(&mut merged, t, inc, "", &mut origin, &mut d),
                Err(e) => {
                    d.error(
                        codes::PROBLEM_INCLUDE_MISSING,
                        &format!("include[{k}]"),
                        format!("cannot read include {inc} ({}): {e}", p.display()),
                    );
                }
            }
        }
        // The file itself wins over its includes.
        let mut own = table.clone();
        own.remove("include");
        overlay(&mut merged, own);
        for o in &opts.overrides {
            if let Err(e) = apply_override(&mut merged, o) {
                d.error(
                    codes::PROBLEM_OVERRIDE_INVALID,
                    "",
                    format!("--set {o}: {e}"),
                );
            }
        }
        if !includes.is_empty() {
            merged.insert(
                "include".into(),
                Toml::Array(includes.iter().map(|s| Toml::String(s.clone())).collect()),
            );
        }
        let sources: Vec<&str> = sources.iter().map(String::as_str).collect();
        mixed::expand(&mut merged, &sources, &mut d);
        let s = toml::to_string(&merged).unwrap_or_default();
        d = Diags {
            text: s.clone(),
            ..d
        };
        s
    };
    if d.has_errors() {
        return Err(d);
    }
    let mut doc = match check_toml::<ProblemFile>(&file, &text) {
        Ok(doc) => doc,
        Err(diags) => {
            d.extend(diags);
            return Err(d);
        }
    };
    let mut own = table;
    if includes.is_empty() && opts.overrides.is_empty() && mixed::expand(&mut own, &[&text], &mut d)
    {
        match own.try_into() {
            Ok(x) => doc = x,
            Err(e) => {
                d.error(codes::PLAN_PROBLEM, "fields", e.to_string());
            }
        }
    }
    // Files a mesher reads: absolute, and there (D-097).
    if let Some(files) = doc.geometry.get_mut("files").and_then(|f| f.as_array_mut()) {
        for (k, f) in files.iter_mut().enumerate() {
            let Some(p) = f.as_str().map(|p| dir.join(p)) else {
                continue;
            };
            match std::fs::canonicalize(&p) {
                Ok(p) => *f = p.display().to_string().into(),
                Err(e) => {
                    let key = format!("geometry.files[{k}]");
                    d.error(codes::PLAN_PROBLEM, &key, format!("{}: {e}", p.display()));
                }
            }
        }
    }
    let merged: Table = text.parse().unwrap_or_default();
    let settings = settings(opts, &merged, &dir, &mut d);
    if d.has_errors() {
        return Err(d);
    }
    Ok(Problem {
        path: opts.problem.clone(),
        dir,
        hash: Hash256(*blake3::hash(text.as_bytes()).as_bytes()),
        text,
        overrides: opts.overrides.clone(),
        doc,
        settings,
        resume: opts.resume.is_some(),
    })
}

/// Adds an include under the merged tables; the same key set by two
/// includes is a conflict (problem.include_conflict).
fn merge_include(
    dst: &mut Table,
    src: Table,
    inc: &str,
    prefix: &str,
    origin: &mut Vec<(String, String)>,
    d: &mut Diags,
) {
    for (k, v) in src {
        let key = if prefix.is_empty() {
            k.clone()
        } else {
            format!("{prefix}.{k}")
        };
        match (dst.get_mut(&k), v) {
            (Some(Toml::Table(a)), Toml::Table(b)) => merge_include(a, b, inc, &key, origin, d),
            (Some(_), _) => {
                let first = origin
                    .iter()
                    .find(|(p, _)| *p == key)
                    .map(|(_, f)| f.clone())
                    .unwrap_or_default();
                d.error(
                    codes::PROBLEM_INCLUDE_CONFLICT,
                    "include",
                    format!("`{key}` is set by both {first} and {inc}; set it in the problem file itself to choose"),
                );
            }
            (None, v) => {
                origin.push((key, inc.to_string()));
                dst.insert(k, v);
            }
        }
    }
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
    let threads = match &threads {
        Json::String(s) if s == "auto" => None,
        v => v.as_u64().map(|n| n.max(1) as usize),
    };
    let mut bad = |key: &str, e: String| {
        d.error(codes::PLAN_PROBLEM, key, e);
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
