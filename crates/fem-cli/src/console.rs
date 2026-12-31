//! What `fem` shows: errors with what led to them and how to fix them,
//! warnings once with their number, and how a run ended.

use std::collections::BTreeMap;
use std::io::IsTerminal;

use fem_exec::{Diags, Outcome, Status};
use fem_ids::Level;
use fem_schema::paint::{paint, paint_counts};
use fem_schema::{ErrorObject, Severity};
use serde_json::{Value, json};

use crate::{ColorWhen, CommonArgs, LogFormat, tools};

/// Errors of a problem file shown without `--all`: later ones often follow
/// from the first.
const MOST_ERRORS: usize = 20;

/// What the console shows.
#[derive(Clone)]
pub struct Console {
    pub json: bool,
    pub level: i8,
    /// Colours on stderr, where errors and warnings go.
    pub color: bool,
    /// Colours on stdout.
    pub color_out: bool,
}

impl Console {
    pub fn new(c: &CommonArgs) -> Console {
        // Set and not empty, as no-color.org has it.
        let off = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty())
            || std::env::var_os("TERM").is_some_and(|v| v == "dumb");
        let color = |terminal: bool| match c.color {
            ColorWhen::Always => true,
            ColorWhen::Never => false,
            ColorWhen::Auto => terminal && !off,
        };
        Console {
            json: c.log == LogFormat::Json,
            level: c.verbose as i8 - c.quiet as i8,
            color: color(std::io::stderr().is_terminal()),
            color_out: color(std::io::stdout().is_terminal()),
        }
    }

    /// Prints a JSON line (json mode) or text to stderr.
    fn diag(&self, text: &str, line: Value) {
        if self.level <= -2 {
            return;
        }
        if self.json {
            eprintln!("{line}");
        } else if !text.is_empty() {
            match self.color {
                true => eprint!("{}", paint(text)),
                false => eprint!("{text}"),
            }
            if !text.ends_with('\n') {
                eprintln!();
            }
        }
    }

    /// A word on what takes a while.
    pub fn say(&self, m: &str) {
        self.diag(m, json!({"severity": "note", "message": m}));
    }

    pub fn error(&self, e: &ErrorObject) {
        let causes: Vec<Value> = e
            .chain()
            .skip(1)
            .map(|c| json!({"code": c.code.as_str(), "message": c.message}))
            .collect();
        // The code of the first of the errors that led to this one.
        let first = causes.last().map(|c| c["code"].clone());
        let line = json!({
            "severity": "error", "code": e.code.as_str(), "message": e.message,
            "help": e.chain().find_map(|c| c.hint.as_deref()),
            "module": e.chain().find_map(|c| c.module.as_deref()),
            "cause": first, "causes": causes,
        });
        self.diag(&e.text(Severity::Error, 1, None), line);
    }

    /// The warnings of a run, once per code and module with their number.
    fn warnings(&self, all: &[ErrorObject]) {
        if self.level < 0 {
            return;
        }
        let severity = |w: &ErrorObject| match fem_ids::catalog_entry(w.code.as_str()) {
            Some(c) if c.level == Level::Info => Severity::Note,
            _ => Severity::Warning,
        };
        if self.json {
            for w in all {
                let line = json!({
                    "severity": severity(w).name(), "code": w.code.as_str(), "message": w.message,
                    "help": w.chain().find_map(|c| c.hint.as_deref()), "module": w.module,
                });
                self.diag("", line);
            }
            return;
        }
        let same = |a: &ErrorObject, b: &ErrorObject| (&a.code, &a.module) == (&b.code, &b.module);
        for (k, w) in all.iter().enumerate() {
            if all[..k].iter().any(|e| same(e, w)) {
                continue;
            }
            let alike: Vec<_> = all[k..].iter().filter(|e| same(e, w)).collect();
            let differ = alike.iter().any(|e| e.message != w.message);
            let more = differ.then_some("the first of them; run.json has them all");
            let text = w.text(severity(w), alike.len(), more);
            self.diag(&text, Value::Null);
        }
    }
}

/// Codes of the warnings with how often each was given.
fn warning_counts(out: &Outcome) -> BTreeMap<&str, usize> {
    let plan = out.diags.list.0.iter();
    let plan = plan.filter(|d| d.severity == Severity::Warning);
    let codes = plan.map(|d| d.code.as_str());
    let mut n = BTreeMap::new();
    for c in codes.chain(out.warnings.iter().map(|w| w.code.as_str())) {
        *n.entry(c).or_default() += 1;
    }
    n
}

fn plural(n: usize, what: &str) -> String {
    let s = if n == 1 { "" } else { "s" };
    format!("{n} {what}{s}")
}

/// `errors 0, warnings 3 (output.snapped x2, linalg.fallback)`.
fn counts_line(errors: usize, warnings: &BTreeMap<&str, usize>) -> String {
    let codes = warnings.iter().map(|(c, n)| match n {
        1 => c.to_string(),
        n => format!("{c} x{n}"),
    });
    let codes = codes.collect::<Vec<_>>().join(", ");
    let codes = match codes.as_str() {
        "" => codes,
        _ => format!(" ({codes})"),
    };
    format!(
        "errors {errors}, warnings {}{codes}",
        warnings.values().sum::<usize>()
    )
}

impl Console {
    /// What is wrong with a problem file.
    pub fn findings(&self, d: &Diags) {
        match self.json {
            true => d.json_lines().into_iter().for_each(|l| self.diag("", l)),
            false => self.diag(&d.render_first(MOST_ERRORS), Value::Null),
        }
    }
}

/// How a run or a check ended. `all`: every error of the problem file.
pub fn outcome(con: &Console, out: &Outcome, all: bool) {
    let mut diags = out.diags.clone();
    if con.level < 0 {
        diags.list.0.retain(|d| d.severity == Severity::Error);
    }
    // `errors` are those after the plan: a mistake in the problem file may
    // show only while it runs.
    let ran = match out.status {
        Status::Planned => false,
        Status::PlanFailed => !out.errors.is_empty(),
        _ => true,
    };
    if con.json {
        for l in diags.json_lines() {
            con.diag("", l);
        }
    } else if !diags.list.0.is_empty() {
        let most = if all { usize::MAX } else { MOST_ERRORS };
        let mut text = diags.render_first(most);
        if ran {
            // The end of a run counts them, with those of the run; after "0
            // errors" there must not come an error.
            let (e, w) = diags.list.counts();
            let (e, w) = (plural(e, "error"), plural(w, "warning"));
            if let Some(rest) = text.trim_end().strip_suffix(&format!("{e}, {w}.")) {
                text = format!("{}\n", rest.trim_end());
            }
        }
        con.diag(&text, Value::Null);
    }
    con.warnings(&out.warnings);
    for e in &out.errors {
        con.error(e);
    }
    let dir = out.run_dir.as_ref().map(|d| d.display().to_string());
    // A file that did not get as far as a run folder: the findings above
    // have said it all.
    let nothing = dir.is_none() && out.status == Status::PlanFailed;
    let dir = dir.unwrap_or_default();
    let summary = match out.status {
        Status::Planned => format!("plan ok: {dir}"),
        Status::Ok => format!(
            "run ok: {} steps, {} outputs: {dir}",
            out.steps,
            out.outputs.len()
        ),
        s => format!("{}: {dir}", s.name()),
    };
    let memory = out.plan.as_ref().map(|p| &p["memory"]);
    let memory = memory.filter(|_| out.status == Status::Planned);
    let errors = out.diags.list.counts().0 + out.errors.len();
    let warnings = warning_counts(out);
    let replaced = &out.diags.sources.replaced;
    let overruled = &out.diags.sources.overruled;
    if con.json {
        println!(
            "{}",
            json!({"status": out.status.name(), "replaced": replaced, "overruled": overruled, "tags": out.diags.tags, "quadrature": out.diags.degrees, "exit_code": out.status.exit_code(), "run_dir": dir, "steps": out.steps, "outputs": out.outputs.len(), "modules_tested": out.unverified.is_empty(), "result_checks": out.record.as_ref().map(|r| &r["result_checks"]), "expect": out.expect.iter().map(|r| r.to_json()).collect::<Vec<_>>(), "errors": errors, "warnings": warnings, "memory": memory})
        );
    } else if con.level > -2 {
        if out.status == Status::Planned {
            replaced.iter().for_each(|l| println!("{l}"));
        }
        if con.level >= 0 {
            overruled.iter().for_each(|l| println!("{l}"));
            out.diags.tags.iter().for_each(|l| println!("{l}"));
            if out.status == Status::Planned {
                out.diags.degrees.iter().for_each(|l| println!("{l}"));
            }
        }
        if let Some(m) = memory {
            println!("{}", fem_exec::memory_line(m));
        }
        for r in &out.expect {
            println!("expect {r}");
        }
        if con.level >= 0 && ran {
            if let Some(d) = &out.run_dir {
                print!("{}", tools::key_results(d));
            }
        }
        if !out.unverified.is_empty() {
            println!(
                "unverified results (dev mode), from: {}",
                out.unverified.join(", ")
            );
        }
        if ran {
            let line = counts_line(errors, &warnings);
            match con.color_out {
                true => println!("{}", paint_counts(&line, errors, warnings.values().sum())),
                false => println!("{line}"),
            }
        }
        let stopped = out.run_dir.as_ref();
        let stopped = stopped.filter(|_| out.status == Status::Interrupted);
        if let Some(c) = stopped.and_then(|d| fem_exec::resume_command(d)) {
            println!("to go on from here: {c}");
        }
        // Last, for scripts: the run folder ends it.
        if !nothing || errors == 0 {
            println!("{summary}");
        }
    }
}
