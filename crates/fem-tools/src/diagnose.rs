//! `fem diagnose <run>`: what became of a run and what to do next, from the
//! files in its folder alone (D-141).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use fem_host::record::{self, CALLS};
use fem_ids::{CatalogEntry, Category, codes};
use fem_schema::ErrorObject;
use serde_json::{Value, json};

use crate::tools::{Res, read_json};

/// How many lines of the log to show.
const LOG_LINES: usize = 8;
/// The share of its budget from which the memory is the likely cause when a
/// run was killed.
const NEAR: f64 = 0.7;
/// How many failures to show in full.
const ERRORS: usize = 5;

/// What the folder of a run says about it.
#[derive(Debug, Default)]
pub struct Diagnosis {
    /// As in run.json; `unfinished` without one.
    pub status: String,
    /// One line on how far it came.
    pub summary: String,
    /// Each failure: the lines of its text.
    pub failures: Vec<Vec<String>>,
    /// What usually leads to the first of them.
    pub causes: Vec<String>,
    /// Warnings by code: how many, and the first.
    pub warnings: BTreeMap<String, (usize, String)>,
    /// The last lines of the log that matter.
    pub log: Vec<String>,
    /// What to do, the most useful first.
    pub next: Vec<String>,
    /// It was `fem check`: nothing was to run.
    pub check: bool,
}

fn text<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or_default()
}

fn entry(code: &str) -> Option<&'static CatalogEntry> {
    fem_ids::catalog_entry(code)
}

/// Reads the folder of a run.
pub fn diagnose(run: &Path) -> Res<Diagnosis> {
    if !run.is_dir() {
        let m = format!("there is no run folder {}", run.display());
        let e = ErrorObject::new(codes::PLAN_NO_RUN, m);
        return Err(e.with_hint("give a run folder (runs/<name>)"));
    }
    let mut d = Diagnosis {
        log: log_lines(run, |level| matches!(level, "ERROR" | "WARN")),
        ..Diagnosis::default()
    };
    let file = run.join("run.json");
    if !file.exists() {
        unfinished(run, &mut d)?;
        return Ok(d);
    }
    let r = read_json(&file)?;
    d.status = text(&r, "status").to_string();
    let none = vec![];
    let list = |k: &str| r[k].as_array().unwrap_or(&none);
    let steps = r["steps"].as_u64().unwrap_or(0);
    d.check = r["dry_run"] == true;
    let of = match text(&r["problem"], "path") {
        "" => String::new(),
        p => format!(" file {p}"),
    };
    d.summary = match (d.status.as_str(), d.check) {
        ("plan_failed", true) => {
            format!(
                "plan_failed (exit code {}): this is the last `fem check`{of}, which found mistakes",
                r["exit_code"]
            )
        }
        ("plan_failed", false) => {
            format!(
                "plan_failed (exit code {}): the problem{of} has a mistake",
                r["exit_code"]
            )
        }
        _ => String::new(),
    };
    let ran = format!(
        "{} (exit code {}), {steps} steps, {} outputs",
        d.status,
        r["exit_code"],
        list("outputs").len()
    );
    if d.summary.is_empty() {
        d.summary = ran;
    }
    for w in list("warnings") {
        let new = || (0, text(w, "message").to_string());
        let at = d.warnings.entry(text(w, "code").into()).or_insert_with(new);
        at.0 += 1;
    }
    let errors = list("errors");
    d.failures = errors.iter().take(ERRORS).map(failure).collect();
    if errors.len() > ERRORS {
        let more = format!("and {} more in run.json", errors.len() - ERRORS);
        d.failures.push(vec![more]);
    }
    if let Some(e) = errors.first() {
        after_error(run, e, &mut d);
        if let Some((first, last)) = at_round_off(e) {
            round_off(run, first, last, &mut d);
        }
    }
    // What was said above needs no second time.
    d.log.retain(|l| {
        let said = errors.iter().flat_map(|e| {
            let causes = e["causes"].as_array().into_iter().flatten();
            causes.chain([e]).map(|e| text(e, "message"))
        });
        let said = said.filter(|m| !m.is_empty());
        let first = |m: &str| m.lines().next().unwrap_or_default().to_string();
        !said.into_iter().any(|m| l.contains(&first(m)))
    });
    expectations(run, list("expect"), &mut d);
    if d.status == "interrupted" {
        go_on(run, &mut d);
    }
    if d.failures.is_empty() && !d.warnings.is_empty() {
        d.next.push("read the warnings: fem explain <code> says more on each; [diagnostics] allow = [\"<code>\"] is for those that are fine".into());
    }
    Ok(d)
}

/// A run without run.json: it still goes on, or something ended it.
fn unfinished(run: &Path, d: &mut Diagnosis) -> Res<()> {
    let last = log_lines(run, |_| true);
    if last.is_empty() {
        let m = format!("{} is not the folder of a run", run.display());
        let e = ErrorObject::new(codes::PLAN_NO_RUN, m);
        return Err(e.with_hint("give a run folder (runs/<name>)"));
    }
    d.status = "unfinished".into();
    d.log = last;
    // What the run left behind for the case that it is killed.
    let left = read_json(&run.join("running.json")).unwrap_or_default();
    let mib = |k: &str| left[k].as_f64().unwrap_or(0.0) / 1048576.0;
    let at = match text(&left, "node") {
        "" => "at its start".to_string(),
        node => format!("in \"{node}\""),
    };
    let held = format!(
        "{at}, with {:.0} MiB of its memory budget of {:.0} MiB",
        mib("held"),
        mib("budget")
    );
    match left["pid"].as_u64().map(alive) {
        Some(true) => {
            d.summary = format!("the run still goes on: it is {held}");
            return Ok(());
        }
        // Far from the limit it was something else.
        Some(false) if mib("held") < NEAR * mib("budget") => {
            d.summary = "the run was killed, or crashed, before it could write its report".into();
            let who = match text(&left, "library") {
                "" => "no module ran inside the kernel then".to_string(),
                m => format!("{m} was at work, whose library runs inside the kernel: a crash in it takes the run down"),
            };
            d.failures = vec![vec![format!("the run was last seen {held}"), who]];
            d.causes = vec![
                "A module of tier T2, which runs inside the kernel, crashed and took it down".into(),
                "It was killed by hand or by a batch system".into(),
                "Another program needed the memory of this machine (`dmesg | grep -i oom` shows this on Linux)".into(),
            ];
            d.next = vec!["the last lines of the log above say in which stage it was".into()];
            if let m @ [_, ..] = text(&left, "library").as_bytes() {
                let id = String::from_utf8_lossy(m);
                let id = id.split('@').next().unwrap_or_default();
                d.next.push(format!("test the module on its own: fem conform {id}"));
            }
            go_on(run, d);
            return Ok(());
        }
        Some(false) => {
            d.summary = "the run was killed before it could write its report: probably out of memory".into();
            d.failures = vec![vec![
                format!("probably out of memory: the run was last seen {held}"),
                "a program that the system ends for want of memory gets no chance to say so".into(),
            ]];
        }
        None => d.summary = "there is no run.json: the run still goes on, or something from outside ended it before it could write one".into(),
    }
    d.causes = vec![
        "The system ended it because the memory was full (`dmesg | grep -i oom` shows this on Linux)".into(),
        "A module of tier T2, which runs inside the kernel, crashed and took it down".into(),
        "It was killed by hand or by a batch system".into(),
    ];
    d.next = vec![
        "if the memory was full: a smaller --mem, so that the kernel moves objects to disk earlier and stops the run in time; `fem check` says how much a run needs"
            .into(),
        "the last lines of the log above say in which stage it was".into(),
    ];
    go_on(run, d);
    Ok(())
}

/// The command to go on, where there is something to go on from.
fn go_on(run: &Path, d: &mut Diagnosis) {
    if let Some(c) = fem_host::checkpoints::resume_command(run) {
        d.next.push(format!("go on from the last checkpoint: {c}"));
    }
}

/// Whether the process still runs.
fn alive(pid: u64) -> bool {
    let proc = Path::new("/proc");
    if proc.join("self").exists() {
        return proc.join(pid.to_string()).exists();
    }
    let ps = std::process::Command::new("ps")
        .args(["-p", &pid.to_string()])
        .output();
    ps.is_ok_and(|o| o.status.success())
}

/// The residuals of a Newton iteration that came down to round-off in its
/// first step and then stayed there (D-152): it was done, whatever the
/// tolerance says.
fn at_round_off(e: &Value) -> Option<(f64, f64)> {
    let mut all = std::iter::once(e).chain(e["causes"].as_array().into_iter().flatten());
    let l = all.find_map(|e| e["details"]["residuals"].as_array())?;
    let l: Vec<f64> = l.iter().filter_map(Value::as_f64).collect();
    let (first, rest) = l.split_first()?;
    let least = rest.iter().copied().fold(f64::INFINITY, f64::min);
    let flat = rest.len() > 1 && rest[0] < 1e3 * least;
    (flat && rest[0] < 1e-6 * first).then_some((*first, *rest.last()?))
}

/// The text of one error and of what led to it.
fn failure(e: &Value) -> Vec<String> {
    let mut out = vec![format!("[{}] {}", text(e, "code"), text(e, "message"))];
    let place = [
        ("at", "in the problem file at"),
        ("stage", "stage"),
        ("module", "module"),
    ];
    let place: Vec<String> = place
        .iter()
        .filter(|(k, _)| !text(e, k).is_empty())
        .map(|(k, say)| format!("{say} {}", text(e, k)))
        .collect();
    if !place.is_empty() {
        out.push(place.join(", "));
    }
    let mark = &e["place"];
    if let (Some(line), Some(column)) = (mark["line"].as_u64(), mark["column"].as_u64()) {
        let number = line.to_string();
        let gap = " ".repeat(number.len());
        let long = mark["length"].as_u64().unwrap_or(1) as usize;
        out.push(format!("{gap} --> {}:{line}:{column}", text(mark, "file")));
        out.push(format!("{number} | {}", text(mark, "text")));
        let before = " ".repeat(column as usize - 1);
        out.push(format!("{gap} | {before}{}", "^".repeat(long)));
    }
    let mut above = text(e, "message");
    for c in e["causes"].as_array().into_iter().flatten() {
        // A message often quotes its cause already.
        if !above.contains(text(c, "message")) {
            out.push(format!(
                "caused by [{}] {}",
                text(c, "code"),
                text(c, "message")
            ));
        }
        above = text(c, "message");
    }
    if let Some(m) = e["details"].as_object() {
        let short = |v: &Value| v.is_number() || v.as_str().is_some_and(|s| s.len() < 60);
        let l: Vec<String> = m
            .iter()
            .filter(|(k, v)| short(v) && *k != "saved")
            .map(|(k, v)| format!("{k} = {}", v.to_string().trim_matches('"')))
            .collect();
        if !l.is_empty() {
            out.push(l.join(", "));
        }
    }
    out
}

/// What to do about the first error.
fn after_error(run: &Path, e: &Value, d: &mut Diagnosis) {
    let none = vec![];
    let causes = e["causes"].as_array().unwrap_or(&none);
    // The hint next to the cause says most.
    let hint = causes.iter().rev().chain([e]).map(|c| text(c, "hint"));
    let mut next: Vec<String> = Vec::new();
    // A snippet to paste stays in one piece.
    for h in hint {
        next.extend(h.split("\n\n").map(String::from).filter(|l| !l.is_empty()));
    }
    let first = causes.last().unwrap_or(e);
    let known = [first, e].into_iter().find_map(|e| entry(text(e, "code")));
    if let Some(x) = known {
        d.causes = x.explain.causes.iter().map(|c| c.to_string()).collect();
        // The module's own error, whose code only it knows.
        let own = matches!(x.code.as_str(), "host.module_error" | "host.service_failed");
        if next.is_empty() && own {
            let who = [first, e].into_iter().map(|e| text(e, "module"));
            let who = who.into_iter().find(|m| !m.is_empty()).unwrap_or("<id>");
            let who = who.split('@').next().unwrap_or(who);
            next.push(format!(
                "change what the message names: it is the module's own; fem modules show {who} says what the module takes"
            ));
        } else if next.is_empty() {
            next.push(x.explain.fix.replace('\n', " "));
        }
    }
    let code = known.map_or(text(first, "code"), |x| x.code.as_str());
    next.push(format!("read more on it: fem explain {code}"));
    let bad = run.join("bad");
    let died = record::read_calls(&bad)
        .ok()
        .and_then(|l| l.last().map(|k| k.call));
    if let Some(call) = died {
        let again = format!(
            "make the call again: fem replay {} --call {call}",
            run.display()
        );
        if !next.iter().any(|n| n.contains("fem replay")) {
            next.push(again);
        }
    } else if bad.is_dir() {
        next.push(format!(
            "the object that was refused is in {}",
            bad.display()
        ));
    }
    // A plan error is not in any call.
    let ran = d.status != "plan_failed" && d.status != "interrupted";
    // The calls tell something where a module may be at fault, not where the
    // problem asks for what cannot be.
    let asked = [first, e].iter().any(|e| {
        let c = entry(text(e, "code")).and_then(|x| x.category);
        matches!(c, Some(Category::InvalidParams | Category::InvalidInput))
    });
    let by_module = [first, e].iter().any(|e| !text(e, "module").is_empty());
    let memory = d.status == "out_of_memory";
    if ran
        && by_module
        && !asked
        && !memory
        && !run.join("objects").join(CALLS).exists()
        && died.is_none()
    {
        next.push("to look at every call on the way: run it again with --keep-intermediates, then fem replay".into());
    }
    let mut seen = Vec::new();
    next.retain(|n| {
        !seen.contains(n) && {
            seen.push(n.clone());
            true
        }
    });
    d.next = next;
}

/// The first thing to say about a Newton iteration that was done.
fn round_off(run: &Path, first: f64, last: f64, d: &mut Diagnosis) {
    let plan = read_json(&run.join("plan.json")).unwrap_or_default();
    let mut why = format!(
        "It converged to round-off: the residual fell from {first:.1e} to {last:.1e} and stayed there, which is all that 16 digits can give"
    );
    if plan["forms"]["linear"] == true {
        why += "; this problem is linear, so one step solves it";
    }
    d.causes.insert(0, why);
    let ratio = last / first;
    d.next.insert(
        0,
        format!(
            "ask for less: [nonlinear] rtol above {ratio:.0e}, such as {:.0e}",
            10.0_f64.powf(ratio.log10().ceil() + 1.0)
        ),
    );
}

/// The checks of `[expect]` that failed.
fn expectations(run: &Path, all: &[Value], d: &mut Diagnosis) {
    let failed: Vec<&Value> = all.iter().filter(|x| x["passed"] == false).collect();
    if failed.is_empty() {
        return;
    }
    for x in &failed {
        d.failures
            .push(vec![format!("[expect] {}", crate::tools::expectation(x))]);
    }
    d.next.push("the run itself went through: the numbers are not those of [expect]; refine the mesh or dt0 to see whether they come closer".into());
    d.next.push(format!(
        "compare the solution with what you expect: fem view {}",
        run.display()
    ));
}

/// The last lines of log.jsonl with a level that is asked for.
fn log_lines(run: &Path, want: impl Fn(&str) -> bool) -> Vec<String> {
    let all = std::fs::read_to_string(run.join("log.jsonl")).unwrap_or_default();
    let mut out = Vec::new();
    for l in all.lines().rev() {
        let Ok(v) = serde_json::from_str::<Value>(l) else {
            continue;
        };
        if !want(text(&v, "level")) {
            continue;
        }
        let f = &v["fields"];
        let who = match text(f, "module") {
            "" => text(&v, "target").to_string(),
            m => m.to_string(),
        };
        let time = text(&v, "timestamp").get(11..19).unwrap_or_default();
        out.push(format!("{time} {who}: {}", text(f, "message")));
        if out.len() == LOG_LINES {
            break;
        }
    }
    out.reverse();
    out
}

impl Diagnosis {
    /// For people.
    pub fn text(&self, run: &Path) -> String {
        let mut o = format!(
            "{}{}\nstatus   {}\n",
            if self.check { "check    " } else { "run      " },
            run.display(),
            self.summary
        );
        let mut part = |title: &str, lines: Vec<String>| {
            if !lines.is_empty() {
                let _ = write!(o, "\n{title}\n");
                for l in lines {
                    let _ = writeln!(o, "  {}", l.replace('\n', "\n  "));
                }
            }
        };
        let failures = self.failures.iter().flat_map(|f| {
            let more = f[1..].iter().map(|l| format!("  {l}"));
            std::iter::once(f[0].clone()).chain(more)
        });
        part("what went wrong", failures.collect());
        part(
            "usual causes",
            self.causes.iter().map(|c| format!("- {c}")).collect(),
        );
        let warnings = self.warnings.iter().map(|(code, (n, first))| match n {
            1 => format!("[{code}] {first}"),
            n => format!("[{code}] {n} times, first: {first}"),
        });
        part("warnings", warnings.collect());
        part("from the log", self.log.clone());
        let next = self.next.iter().enumerate();
        part(
            "what to do next",
            next.map(|(i, n)| format!("{}. {}", i + 1, n.replace('\n', "\n   ")))
                .collect(),
        );
        if self.failures.is_empty() && self.warnings.is_empty() && self.status == "ok" {
            o += "\nnothing went wrong and there are no warnings\n";
        }
        o
    }

    /// For `--log json`.
    pub fn json(&self) -> Value {
        let warnings = self.warnings.iter();
        let warnings = warnings.map(|(c, (n, m))| json!({"code": c, "count": n, "message": m}));
        json!({
            "status": self.status, "summary": self.summary, "failures": self.failures,
            "causes": self.causes, "warnings": warnings.collect::<Vec<_>>(),
            "log": self.log, "next": self.next,
        })
    }
}
