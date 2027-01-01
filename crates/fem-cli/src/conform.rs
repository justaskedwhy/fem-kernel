//! `fem conform`: the command line of fem-conform.

use std::path::{Path, PathBuf};
use std::time::Duration;

use clap::{Args, ValueEnum};
use fem_conform::examples::{self, Example, Verdict};
use fem_conform::{Level, Options, TestResult, suites};
use fem_ids::codes;
use fem_schema::ErrorObject;
use fem_tools as tools;
use serde_json::json;

use crate::console::Console;
use crate::{ScopeArgs, fail, scope};

#[derive(Args, Debug)]
pub struct ConformArgs {
    /// The module: its folder, or the id of an installed one. Needed unless
    /// --list or --explain is given.
    #[arg(required_unless_present_any = ["list", "explain", "worker"])]
    module: Option<String>,
    /// basic: protocol, shapes, units; strict: the mathematical properties
    /// too.
    #[arg(long, value_enum, default_value_t = LevelArg::Basic)]
    level: LevelArg,
    /// Timings too; they never fail.
    #[arg(long)]
    perf: bool,
    /// Only this test, such as conform.element.004; may be given more than
    /// once.
    #[arg(long, value_name = "ID")]
    only: Vec<String>,
    /// Keep the inputs and outputs of failed tests in
    /// .fem/conformance/failures/.
    #[arg(long)]
    keep: bool,
    /// Seconds a test may take.
    #[arg(long, value_name = "SECONDS", default_value_t = fem_conform::TEST_TIMEOUT.as_secs())]
    timeout: u64,
    /// Say what a test does and why it usually fails.
    #[arg(long, value_name = "ID")]
    explain: Option<String>,
    /// List every test.
    #[arg(long)]
    list: bool,
    #[command(flatten)]
    pub scope: ScopeArgs,
    /// Runs the tests of a job file: how `fem conform` starts itself.
    #[arg(long, hide = true, value_name = "FILE")]
    worker: Option<PathBuf>,
}

#[derive(Args, Debug)]
#[command(group = clap::ArgGroup::new("what").required(true).multiple(true))]
pub struct TestArgs {
    /// The conformance tests of the module in this folder, as `fem conform`,
    /// then the programs in `[tests] extra` of its manifest.
    #[arg(long, group = "what", value_name = "FOLDER")]
    conformance: Option<PathBuf>,
    /// Every standard example with a slot that the module in this folder
    /// fills; each checks its own answer.
    #[arg(long, group = "what", value_name = "FOLDER")]
    examples: Option<PathBuf>,
    /// How far the conformance tests go.
    #[arg(long, value_enum, default_value_t = LevelArg::Basic)]
    level: LevelArg,
    #[command(flatten)]
    pub scope: ScopeArgs,
}

#[derive(Args, Debug)]
pub struct BenchArgs {
    /// Modules to compare with the reference modules: their folders or ids.
    modules: Vec<String>,
    /// The example, e.g. E06 or E06_heat/bdf2 (default: the first one that a
    /// module has a place in).
    #[arg(long, value_name = "EXAMPLE")]
    from: Option<String>,
    /// How often the mesh is refined, one size each.
    #[arg(long, value_delimiter = ',', num_args = 1.., default_values_t = [2, 4])]
    refine: Vec<u32>,
    /// Runs of each; the fastest counts.
    #[arg(long, default_value_t = 3)]
    repeat: u32,
    #[command(flatten)]
    pub scope: ScopeArgs,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum LevelArg {
    Basic,
    Strict,
}

impl From<LevelArg> for Level {
    fn from(l: LevelArg) -> Level {
        match l {
            LevelArg::Basic => Level::Basic,
            LevelArg::Strict => Level::Strict,
        }
    }
}

/// `last` is the message of the last failed test: the usual calls fail in many
/// tests alike, and once is enough to read.
fn show(con: &Console, t: &TestResult, last: &mut String) {
    if con.json {
        println!("{}", json!(t));
        return;
    }
    if con.level <= -2 {
        return;
    }
    let verdict = t.verdict.to_string();
    let purpose = t.purpose.as_deref().unwrap_or_default();
    println!("{verdict:<5}{:<32}{purpose}", t.id.as_str());
    let indent = |s: &str| {
        for l in s.lines() {
            println!("     {l}");
        }
    };
    let text = t.message.as_deref().unwrap_or_default();
    match (verdict.as_str(), &t.code) {
        ("fail", _) if text == last && !text.is_empty() => indent("the same error"),
        ("fail", Some(c)) => {
            indent(&format!("{c}: {text}"));
            *last = text.to_string();
        }
        (_, _) if con.level > 0 || verdict != "skip" => indent(text),
        _ => {}
    }
    for w in &t.warnings {
        indent(&format!("warning: {w}"));
    }
    if let Some(l) = &t.tolerance {
        indent(&format!(
            "tolerance {:e} instead of {:e}",
            l.used, l.default
        ));
    }
    if con.level >= 0 {
        for (k, v) in &t.metrics {
            indent(&format!("{k} = {v:.3e}"));
        }
    }
    if let Some(k) = &t.kept {
        indent(&format!("kept in {k}"));
    }
}

/// How the tests run: each round in a process of its own.
fn worker() -> Option<(PathBuf, Vec<String>)> {
    let fem = std::env::current_exe().ok()?;
    Some((fem, vec!["conform".into(), "--worker".into()]))
}

/// Tests the module in `folder`, records the result and prints both.
fn test(con: &Console, s: &ScopeArgs, o: &Options) -> i32 {
    let mut last = String::new();
    let report = match fem_conform::run(o, &mut |t| show(con, t, &mut last)) {
        Ok(r) => r,
        Err(e) => return fail(con, &[e]),
    };
    let recorded = match tools::record_conformance(&scope(s), &o.module, &report) {
        Ok(r) => r,
        Err(e) => return fail(con, &[e]),
    };
    let count = |v: &str| {
        let all = report.tests.iter();
        all.filter(|t| t.verdict.to_string() == v).count()
    };
    let (label, file) = (
        format!("{}@{}", report.module.id, report.module.version),
        recorded.report.display(),
    );
    if con.json {
        println!(
            "{}",
            json!({"module": label, "level": report.level, "passed": report.passed, "report": recorded.report, "recorded": recorded.level, "loosened": recorded.loosened})
        );
    } else {
        let verdict = if report.passed { "passed" } else { "failed" };
        println!(
            "{label} {verdict} {}: {} passed, {} failed, {} skipped: {file}",
            tools::level_text(&report.level.to_string(), recorded.loosened as u64),
            count("pass"),
            count("fail"),
            count("skip"),
        );
        if let Some(l) = recorded.level {
            let l = tools::level_text(l, recorded.loosened as u64);
            println!("modules.lock: {l}");
        }
    }
    // A failed test is a failure of the module.
    if report.passed { 0 } else { 3 }
}

fn list(con: &Console) {
    for t in suites::all() {
        let level = t.level.as_str();
        if con.json {
            println!(
                "{}",
                json!({"id": t.id, "level": level, "purpose": t.purpose, "code": t.expects.0})
            );
        } else {
            println!("{:<32}{level:<8}{}", t.id, t.purpose);
        }
    }
}

pub fn conform(con: &Console, a: &ConformArgs) -> i32 {
    if let Some(job) = &a.worker {
        return match fem_conform::worker(job) {
            Ok(()) => 0,
            Err(e) => fail(con, &[e]),
        };
    }
    if a.list {
        list(con);
        return 0;
    }
    if let Some(id) = &a.explain {
        return match fem_conform::explain(id) {
            Some(t) => {
                print!("{t}");
                0
            }
            None => {
                let m = format!("no test {id}; `fem conform --list` lists them");
                fail(con, &[ErrorObject::new(codes::PLAN_PROBLEM, m)])
            }
        };
    }
    let module = a.module.as_deref().unwrap_or_default();
    let folder = match tools::module_folder(&scope(&a.scope), module) {
        Ok(f) => f,
        Err(e) => return fail(con, &[e]),
    };
    let mut o = Options::new(folder, a.level.into());
    o.perf = a.perf;
    o.only = a.only.clone();
    o.timeout = Duration::from_secs(a.timeout.max(1));
    o.program = worker();
    if a.keep {
        o.keep = Some(failures(&a.scope.project));
    }
    test(con, &a.scope, &o)
}

fn show_example(con: &Console, e: &Example) {
    let (Verdict::Fail(why) | Verdict::Skip(why)) = &e.verdict else {
        let notes = e.notes.join("; ");
        return match con.json {
            true => println!(
                "{}",
                json!({"example": e.name, "verdict": "pass", "notes": e.notes})
            ),
            false if con.level > -2 && !notes.is_empty() => println!("pass {} ({notes})", e.name),
            false if con.level > -2 => println!("pass {}", e.name),
            false => {}
        };
    };
    let v = e.verdict.name();
    if con.json {
        println!(
            "{}",
            json!({"example": e.name, "verdict": v, "message": why})
        );
    } else if con.level > -2 {
        let why = why.replace('\n', "\n     ");
        println!("{v} {}: {why}", e.name);
    }
}

fn run_examples(con: &Console, folder: &Path) -> i32 {
    let fem = match std::env::current_exe() {
        Ok(f) => f,
        Err(e) => {
            let m = format!("where this program is: {e}");
            return fail(con, &[ErrorObject::new(codes::PXF_IO, m)]);
        }
    };
    let all = match examples::run(folder, &fem, &mut |e| show_example(con, e)) {
        Ok(a) => a,
        Err(e) => return fail(con, &[e]),
    };
    let count = |v: &str| all.iter().filter(|e| e.verdict.name() == v).count();
    let missing = examples::missing(&all);
    let (pass, failed, skip) = (count("pass"), count("fail"), count("skip"));
    if con.json {
        println!(
            "{}",
            json!({"passed": failed == 0 && missing.is_none(), "pass": pass, "fail": failed, "skip": skip, "missing": missing})
        );
    } else {
        println!("standard examples: {pass} passed, {failed} failed, {skip} skipped");
        if let Some(m) = &missing {
            println!("not enough to pass: {m}");
        }
    }
    if failed == 0 && missing.is_none() {
        0
    } else {
        3
    }
}

/// `fem bench`.
#[allow(clippy::result_large_err)] // the usual error object
pub fn bench(con: &Console, a: &BenchArgs) -> i32 {
    use fem_conform::bench;
    let s = scope(&a.scope);
    let folders = a.modules.iter().map(|m| tools::module_folder(&s, m));
    let folders: Result<Vec<_>, _> = folders.collect();
    let fem = std::env::current_exe()
        .map_err(|e| ErrorObject::new(codes::PXF_IO, format!("where this program is: {e}")));
    let (modules, fem) = match (folders, fem) {
        (Ok(m), Ok(f)) => (m, f),
        (Err(e), _) | (_, Err(e)) => return fail(con, &[e]),
    };
    let o = bench::BenchOptions {
        modules,
        example: a.from.clone(),
        refine: a.refine.clone(),
        repeat: a.repeat,
    };
    let mut on = |m: &bench::Measured| match con.json {
        true => println!("{}", m.json()),
        false => con.say(&format!("{} refined {}: {}", m.example, m.refine, m.module)),
    };
    match bench::bench(&o, &fem, &mut on) {
        Ok(all) if !con.json => {
            print!("{}", bench::table(&all));
            0
        }
        Ok(_) => 0,
        Err(e) => fail(con, &[e]),
    }
}

/// The programs that `[tests] extra` of the manifest names, each in the
/// module's folder; one that ends with an exit code has failed.
fn own_tests(con: &Console, folder: &Path) -> i32 {
    let m = match fem_host::load_module(folder, fem_host::Origin::Extra) {
        Ok(m) => m,
        Err(e) => return fail(con, &[e]),
    };
    let mut worst = 0;
    for file in m.manifest.tests.iter().flat_map(|t| &t.extra) {
        let mut c = std::process::Command::new(folder.join(file));
        c.current_dir(folder);
        if let Ok(fem) = std::env::current_exe() {
            c.env("FEM", fem);
        }
        // The last line of stdout is for scripts.
        let done = c.stdout(std::io::stderr()).status();
        let why = match &done {
            Ok(s) if s.success() => None,
            Ok(s) => Some(s.to_string()),
            Err(e) => Some(format!("{e}; it must be a program in the module's folder")),
        };
        let verdict = if why.is_none() { "pass" } else { "fail" };
        match con.json {
            true => println!(
                "{}",
                json!({"test": file, "verdict": verdict, "message": why})
            ),
            false => {
                let why = why.map(|w| format!(": {w}")).unwrap_or_default();
                println!("{verdict:<5}{file}{why}");
            }
        }
        if verdict == "fail" {
            worst = 3;
        }
    }
    worst
}

/// `fem test`.
pub fn test_module(con: &Console, a: &TestArgs) -> i32 {
    #[allow(clippy::result_large_err)] // the usual error object
    let folder = |f: &Path| {
        let f = f.to_string_lossy();
        tools::module_folder(&scope(&a.scope), &f)
    };
    let mut worst = 0;
    if let Some(f) = &a.conformance {
        let f = match folder(f) {
            Ok(f) => f,
            Err(e) => return fail(con, &[e]),
        };
        let mut o = Options::new(f, a.level.into());
        o.program = worker();
        worst = worst.max(test(con, &a.scope, &o));
        worst = worst.max(own_tests(con, &o.module));
    }
    if let Some(f) = &a.examples {
        worst = worst.max(match folder(f) {
            Ok(f) => run_examples(con, &f),
            Err(e) => fail(con, &[e]),
        });
    }
    worst
}

fn failures(project: &Path) -> PathBuf {
    let dir = project.join(tools::CONFORMANCE_DIR).join("failures");
    std::path::absolute(&dir).unwrap_or(dir)
}

/// After `fem modules add`: the basic tests, so that the module can run.
/// Not if a signer the user trusts has done so already.
pub fn installed(con: &Console, s: &ScopeArgs, label: &str) -> i32 {
    let id = label.split('@').next().unwrap_or(label);
    match tools::accept_attestation(&scope(s), id) {
        Ok(tools::Attested::Trusted(name, level, loosened)) => {
            let level = tools::level_text(&level, loosened);
            println!("modules.lock: {level}, as {name} attests; the tests did not run here");
            return 0;
        }
        Ok(tools::Attested::Wrong(why)) => {
            con.say(&format!("{id}: its attestation does not count: {why}"));
        }
        Ok(tools::Attested::Unknown(name, key)) => con.say(&format!(
            "{id}: attested by {name}, whom you do not trust yet, so the tests run here. To trust \
             them, compare the key with one they gave you and add it to ~/{}, below [signers]: \
             \"{name}\" = \"{key}\"",
            tools::TRUSTED
        )),
        Ok(tools::Attested::None) => {}
        Err(e) => return fail(con, &[e]),
    }
    basic(con, s, s.project.join("modules").join(id))
}

/// The basic tests of a module in the project.
pub fn basic(con: &Console, s: &ScopeArgs, folder: PathBuf) -> i32 {
    let mut o = Options::new(folder, Level::Basic);
    o.program = worker();
    test(con, s, &o)
}
