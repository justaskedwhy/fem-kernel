//! `fem conform`: the command line of fem-conform.

use std::path::{Path, PathBuf};
use std::time::Duration;

use clap::{Args, ValueEnum};
use fem_conform::{Level, Options, TestResult, suites};
use fem_ids::codes;
use fem_schema::ErrorObject;
use fem_tools as tools;
use serde_json::json;

use crate::{Console, ScopeArgs, fail, scope};

#[derive(Args, Debug)]
pub struct ConformArgs {
    /// The module: its folder, or the id of an installed one.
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
    scope: ScopeArgs,
    /// Runs the tests of a job file: how `fem conform` starts itself.
    #[arg(long, hide = true, value_name = "FILE")]
    worker: Option<PathBuf>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum LevelArg {
    Basic,
    Strict,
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
    let recorded = match tools::record_conformance(&scope(s), &report) {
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
            json!({"module": label, "level": report.level, "passed": report.passed, "report": recorded.report, "recorded": recorded.level})
        );
    } else {
        let verdict = if report.passed { "passed" } else { "failed" };
        println!(
            "{label} {verdict} {}: {} passed, {} failed, {} skipped: {file}",
            report.level,
            count("pass"),
            count("fail"),
            count("skip"),
        );
        if let Some(l) = recorded.level {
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
    let level = match a.level {
        LevelArg::Basic => Level::Basic,
        LevelArg::Strict => Level::Strict,
    };
    let mut o = Options::new(folder, level);
    o.perf = a.perf;
    o.only = a.only.clone();
    o.timeout = Duration::from_secs(a.timeout.max(1));
    o.program = worker();
    if a.keep {
        o.keep = Some(failures(&a.scope.project));
    }
    test(con, &a.scope, &o)
}

fn failures(project: &Path) -> PathBuf {
    let dir = project.join(tools::CONFORMANCE_DIR).join("failures");
    std::path::absolute(&dir).unwrap_or(dir)
}

/// After `fem modules add`: the basic tests, so that the module can run.
pub fn installed(con: &Console, s: &ScopeArgs, label: &str) -> i32 {
    let id = label.split('@').next().unwrap_or(label);
    let folder = s.project.join("modules").join(id);
    let mut o = Options::new(folder, Level::Basic);
    o.program = worker();
    test(con, s, &o)
}
