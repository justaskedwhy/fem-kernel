//! What `fem` shows: errors with what led to them and how to fix them,
//! warnings once with their number, and how a run ended.

use std::collections::BTreeMap;
use std::io::IsTerminal;

use fem_exec::{Outcome, Status};
use fem_ids::Level;
use fem_schema::{ErrorObject, Severity};
use serde_json::{Value, json};

use crate::{ColorWhen, CommonArgs, LogFormat, tools};

/// Errors of a problem file shown without `--all`: later ones often follow
/// from the first.
const MOST_ERRORS: usize = 20;

/// What the console shows.
pub struct Console {
    pub json: bool,
    pub level: i8,
    pub color: bool,
}

/// An error and everything that led to it, the outermost first.
fn chain(e: &ErrorObject) -> impl Iterator<Item = &ErrorObject> {
    std::iter::successors(Some(e), |e| e.cause.as_deref())
}

/// The error as text, with its causes, the fix and where to read more.
fn error_text(e: &ErrorObject) -> String {
    let mut text = format!("error[{}]: {}\n", e.code.as_str(), e.message);
    let module = chain(e).find_map(|c| c.module.as_deref());
    if let Some(m) = module.filter(|m| !e.message.contains(*m)) {
        text += &format!("  module: {m}\n");
    }
    let mut above = e;
    for c in chain(e).skip(1) {
        // A message often quotes its cause already.
        if above.code != c.code || !above.message.contains(&c.message) {
            text += &format!("  caused by [{}]: {}\n", c.code.as_str(), c.message);
        }
        above = c;
    }
    if let Some(h) = chain(e).find_map(|c| c.hint.as_deref()) {
        text += &format!("  help: {}\n", h.replace('\n', "\n        "));
    }
    // The first cause says most.
    text + &format!("  see: fem explain {}\n", above.code.as_str())
}

impl Console {
    pub fn new(c: &CommonArgs) -> Console {
        let color = match c.color {
            ColorWhen::Always => true,
            ColorWhen::Never => false,
            ColorWhen::Auto => {
                std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none()
            }
        };
        Console {
            json: c.log == LogFormat::Json,
            level: c.verbose as i8 - c.quiet as i8,
            color,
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
            eprint!("{text}");
            if !text.ends_with('\n') {
                eprintln!();
            }
        }
    }

    pub fn error(&self, e: &ErrorObject) {
        let causes: Vec<Value> = chain(e)
            .skip(1)
            .map(|c| json!({"code": c.code.as_str(), "message": c.message}))
            .collect();
        // The code of the first of the errors that led to this one.
        let first = causes.last().map(|c| c["code"].clone());
        let line = json!({
            "severity": "error", "code": e.code.as_str(), "message": e.message,
            "help": chain(e).find_map(|c| c.hint.as_deref()),
            "module": chain(e).find_map(|c| c.module.as_deref()),
            "cause": first, "causes": causes,
        });
        self.diag(&error_text(e), line);
    }

    /// The warnings of a run, once per code and module with their number.
    fn warnings(&self, all: &[ErrorObject]) {
        if self.level < 0 {
            return;
        }
        let severity = |w: &ErrorObject| match fem_ids::catalog_entry(w.code.as_str()) {
            Some(c) if c.level == Level::Info => "note",
            _ => "warning",
        };
        if self.json {
            for w in all {
                let line = json!({
                    "severity": severity(w), "code": w.code.as_str(), "message": w.message,
                    "help": w.hint, "module": w.module,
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
            let code = w.code.as_str();
            let times = match alike.len() {
                1 => String::new(),
                n => format!(" x{n}"),
            };
            let mut text = format!("{}[{code}]{times}: {}\n", severity(w), w.message);
            if alike.iter().any(|e| e.message != w.message) {
                text += "  the first of them; run.json has them all\n";
            }
            if let Some(h) = &w.hint {
                text += &format!("  help: {h}\n");
            }
            text += &format!("  see: fem explain {code}\n");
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

/// How a run or a check ended. `all`: every error of the problem file.
pub fn outcome(con: &Console, out: &Outcome, all: bool) {
    let mut diags = out.diags.clone();
    if con.level < 0 {
        diags.list.0.retain(|d| d.severity == Severity::Error);
    }
    if con.json {
        for l in diags.json_lines() {
            con.diag("", l);
        }
    } else if !diags.list.0.is_empty() {
        let most = if all { usize::MAX } else { MOST_ERRORS };
        con.diag(&diags.render_first(most), Value::Null);
    }
    con.warnings(&out.warnings);
    for e in &out.errors {
        con.error(e);
    }
    let dir = out
        .run_dir
        .as_ref()
        .map(|d| d.display().to_string())
        .unwrap_or_default();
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
    if con.json {
        println!(
            "{}",
            json!({"status": out.status.name(), "exit_code": out.status.exit_code(), "run_dir": dir, "steps": out.steps, "outputs": out.outputs.len(), "validated": out.unverified.is_empty(), "expect": out.expect.iter().map(|r| r.to_json()).collect::<Vec<_>>(), "errors": errors, "warnings": warnings, "memory": memory})
        );
    } else if con.level > -2 {
        if let Some(m) = memory {
            println!("{}", fem_exec::memory_line(m));
        }
        for r in &out.expect {
            println!("expect {r}");
        }
        let ran = !matches!(out.status, Status::Planned | Status::PlanFailed);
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
            println!("{}", counts_line(errors, &warnings));
        }
        // Last, for scripts: the run folder ends it.
        println!("{summary}");
    }
}
