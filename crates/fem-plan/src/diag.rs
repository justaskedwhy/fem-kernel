//! Plan-time diagnostics: every check reports here, with the place in the
//! problem file, and the run stops only after all checks ran (D-091, L-48).

use std::collections::BTreeMap;

use fem_form::FormError;
use fem_ids::{ErrorCode, codes};
use fem_schema::diag::{Span, locate, locate_in, span};
use fem_schema::{Diagnostic, Diagnostics, ErrorObject, Severity, closest, is_cut, suggest};
use fem_units::UnitTable;

/// What the user wrote: the files that make up a problem, and the values
/// given on the command line.
#[derive(Debug, Default, Clone)]
pub struct Sources {
    /// Name and text: the problem file, then the ones it includes, each
    /// before those it includes itself.
    pub files: Vec<(String, String)>,
    /// Where the `include` line of each is, as `file:line`; none for the
    /// problem file.
    pub by: Vec<Option<String>>,
    /// Where the values of the merged problem came from, by their path in
    /// it: every key that is not a table and every entry of a list of
    /// tables. Empty for a problem of one file.
    pub origins: BTreeMap<String, Origin>,
    /// `--set key=value`, in order.
    pub set: Vec<String>,
    /// One line for every key that a file sets in place of one it includes.
    pub replaced: Vec<String>,
    /// One line for every key where `~/.fem/config.toml` wins over the
    /// problem file.
    pub overruled: Vec<String>,
}

/// The place of a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Origin {
    /// Which of the files.
    pub file: usize,
    /// Its path there.
    pub path: String,
}

impl Sources {
    /// One file.
    pub fn one(file: &str, text: &str) -> Sources {
        Sources {
            files: vec![(file.into(), text.into())],
            ..Sources::default()
        }
    }

    /// Where the value at `path` of the merged problem was written.
    pub fn origin(&self, path: &str) -> Option<Origin> {
        let mut known = path;
        loop {
            if let Some(o) = self.origins.get(known) {
                let rest = &path[known.len()..];
                return Some(Origin {
                    file: o.file,
                    path: format!("{}{rest}", o.path),
                });
            }
            known = &known[..known.rfind(['.', '['])?];
        }
    }

    /// Where the value at `path` is from: `--set`, or the place in one of the
    /// files when there are several.
    pub fn from(&self, path: &str) -> Option<String> {
        if self.set(path).is_some() {
            return Some("--set".into());
        }
        let o = self.origin(path).filter(|_| self.files.len() > 1)?;
        let (name, text) = &self.files[o.file];
        let line = locate(name, text, &o.path, false).map(|s| format!(":{}", s.line));
        Some(format!("{name}{}", line.unwrap_or_default()))
    }

    /// `file:line` of the value at `path`.
    pub fn place_of(&self, path: &str) -> Option<String> {
        let s = self.locate(path, false)?;
        Some(format!("{}:{}", s.file, s.line))
    }

    /// The place of `path`: of its key when `key` is set, else of its value.
    /// A path that is in no file gets the closest place around it.
    fn locate(&self, path: &str, key: bool) -> Option<Span> {
        if let Some(o) = self.origin(path) {
            let (name, text) = &self.files[o.file];
            return locate(name, text, &o.path, key);
        }
        locate_in(&self.files, path, key)
    }

    /// `base.toml is included by problem.toml:2`, for a place in an included
    /// file.
    fn included(&self, s: &Span) -> Option<String> {
        let k = self.files.iter().position(|(name, _)| *name == s.file)?;
        let by = self.by.get(k)?.as_ref()?;
        Some(format!("{} is included by {by}", s.file))
    }

    /// The `--set` that gave the value at `path`.
    pub(crate) fn set(&self, path: &str) -> Option<&String> {
        self.set.iter().rfind(|o| {
            let key = o.split('=').next().unwrap_or_default().trim();
            let rest = path.strip_prefix(key);
            rest.is_some_and(|r| r.is_empty() || r.starts_with(['.', '[']))
        })
    }
}

/// The diagnostics of one plan, with the text they point into.
#[derive(Debug, Default, Clone)]
pub struct Diags {
    /// The list.
    pub list: Diagnostics,
    /// What they point into.
    pub sources: Sources,
    /// Codes of warnings nobody wants to see (`[diagnostics] allow`).
    pub allow: Vec<String>,
    /// The aliases messages about units use (D-067).
    pub units: UnitTable,
    /// What the tags that the problem uses are in the mesh, a line each.
    pub tags: Vec<String>,
    /// The quadrature degree of each integral, a line each.
    pub degrees: Vec<String>,
}

impl Diags {
    /// For a problem from these files.
    pub fn new(sources: Sources) -> Diags {
        Diags {
            list: Diagnostics::default(),
            tags: Vec::new(),
            degrees: Vec::new(),
            sources,
            allow: vec![],
            units: UnitTable::default(),
        }
    }

    /// Where `path` is, and the note on a value that is in no file.
    fn place(&self, code: ErrorCode, path: &str) -> (Option<Span>, Vec<String>) {
        if path.is_empty() {
            return (None, vec![]);
        }
        if let Some(o) = self.sources.set(path) {
            return (None, vec![format!("from the command line: --set {o}")]);
        }
        let key = code == codes::SCHEMA_UNKNOWN_KEY;
        let span = self.sources.locate(path, key);
        let by = span.as_ref().and_then(|s| self.sources.included(s));
        (span, by.into_iter().collect())
    }

    fn push(
        &mut self,
        severity: Severity,
        code: ErrorCode,
        path: &str,
        msg: String,
    ) -> &mut Diagnostic {
        let (span, notes) = self.place(code, path);
        // The lines after the first show the text of a form as written.
        let msg = match (code.as_str().contains("units"), msg.split_once('\n')) {
            (false, _) => msg,
            (true, None) => self.units.name_in(&msg),
            (true, Some((m, shown))) => {
                let mut all = self.units.name_in(m);
                for l in shown.lines() {
                    let help = l.starts_with("  = help: ");
                    all.push('\n');
                    all += &if help {
                        self.units.name_in(l)
                    } else {
                        l.into()
                    };
                }
                all
            }
        };
        self.list.push(Diagnostic {
            severity,
            code,
            path: path.into(),
            span,
            message: msg,
            suggestion: None,
            help: None,
            notes,
        });
        self.list.0.last_mut().expect("just pushed")
    }

    /// An error at `path`.
    pub fn error(
        &mut self,
        code: ErrorCode,
        path: &str,
        msg: impl Into<String>,
    ) -> &mut Diagnostic {
        self.push(Severity::Error, code, path, msg.into())
    }

    /// A warning at `path`.
    pub fn warn(&mut self, code: ErrorCode, path: &str, msg: impl Into<String>) -> &mut Diagnostic {
        self.push(Severity::Warning, code, path, msg.into())
    }

    /// A note at `path` (shown, never stops a run).
    pub fn note(&mut self, code: ErrorCode, path: &str, msg: impl Into<String>) -> &mut Diagnostic {
        self.push(Severity::Note, code, path, msg.into())
    }

    /// An error about a field that is not there, with the ones that are.
    pub fn no_field(&mut self, path: &str, name: &str, known: &[String]) {
        let code = codes::PLAN_UNKNOWN_FIELD;
        let d = self.error(code, path, format!("{name} is not an unknown field"));
        d.suggestion = suggest(name, known).map(|s| format!("did you mean `{s}`?"));
        d.help = Some(format!("the unknowns are {}", closest(name, known)));
    }

    /// An error object from another crate, at `path`.
    pub fn object(&mut self, e: &ErrorObject, path: &str) {
        let d = self.error(static_code(&e.code), path, e.message.clone());
        d.help = e.hint.clone();
    }

    /// A warning a module or the host gave while planning.
    pub fn warned(&mut self, w: &ErrorObject) {
        let d = self.warn(static_code(&w.code), "", w.message.clone());
        d.help = w.chain().find_map(|c| c.hint.clone());
    }

    /// An error of the form at `path`: fem-form names a place in the text of
    /// the form, which becomes the place in the file.
    pub fn form(&mut self, e: &FormError, path: &str) {
        self.error(e.code(), path, e.message());
        self.point_into_form();
    }

    /// Moves the last finding from a whole value to the `part` of it, when it
    /// is there once; false if it is not.
    pub fn point_at(&mut self, part: &str) -> bool {
        let Some(d) = self.list.0.last_mut() else {
            return false;
        };
        let found = d.span.as_ref().and_then(|s| {
            let (_, text) = self.sources.files.iter().find(|(n, _)| *n == s.file)?;
            let mut all = text.get(s.bytes.clone())?.match_indices(part);
            let (at, _) = all.next().filter(|_| all.next().is_none())?;
            let at = s.bytes.start + at;
            Some(span(&s.file, text, at..at + part.len()))
        });
        let there = found.is_some();
        d.span = found.or(d.span.take());
        there
    }

    /// Moves the last finding from a whole form to the part its message marks.
    pub fn point_into_form(&mut self) {
        let Some(d) = self.list.0.last_mut() else {
            return;
        };
        let text = |s: &Span| {
            let mut files = self.sources.files.iter();
            files.find(|(name, _)| *name == s.file).map(|(_, t)| t)
        };
        let found = d.span.as_ref().and_then(|s| Some((s, text(s)?)));
        let Some((at, m)) = found
            .and_then(|(s, t)| Some((s, Marked::read(&d.message)?, t)))
            .and_then(|(s, m, t)| {
                let value = t.get(s.bytes.clone())?;
                let mut lines = value.match_indices(m.line);
                let (start, _) = lines.next().filter(|_| lines.next().is_none())?;
                let start = s.bytes.start + start + m.start;
                Some((span(&s.file, t, start..start + m.len), m))
            })
        else {
            return;
        };
        let (what, better) = match m.what.split_once("; did you mean ") {
            Some((w, b)) => (w, Some(format!("did you mean {b}"))),
            None => (m.what, None),
        };
        let mut rest = m.rest.split("\n  = ");
        let what = format!("{what}{}", rest.next().unwrap_or_default());
        for note in rest {
            match note.strip_prefix("help: ") {
                Some(h) => d.help = Some(h.replace("\n        ", "\n")),
                None => d.notes.push(note.to_string()),
            }
        }
        d.suggestion = better;
        d.span = Some(at);
        d.message = what;
    }

    /// Adds schema diagnostics of the document that the sources make.
    pub fn extend(&mut self, d: Diagnostics) {
        for mut x in d.0 {
            if !x.path.is_empty() {
                let (span, notes) = self.place(x.code, &x.path);
                x.span = span;
                x.notes.extend(notes);
            }
            if let Some(h) = x.help.as_mut().filter(|h| is_cut(h)) {
                h.push_str(" (`fem keys` lists them)");
            }
            self.list.0.push(x);
        }
    }

    /// Takes out the warnings with these codes, and later ones.
    pub fn allow(&mut self, codes: &[String]) {
        self.allow = codes.to_vec();
        self.sift();
    }

    /// Takes out the warnings that are allowed; the log keeps them.
    pub fn sift(&mut self) {
        let allow = &self.allow;
        self.list.0.retain(|x| {
            let keep = x.severity == Severity::Error || !allow.iter().any(|c| c == x.code.as_str());
            if !keep {
                tracing::info!(target: "plan", code = x.code.as_str(), "allowed: {}", x.message);
            }
            keep
        });
    }

    /// True if any is an error.
    pub fn has_errors(&self) -> bool {
        self.list.has_errors()
    }

    /// Compiler-style text (D-070).
    pub fn render(&self) -> String {
        self.render_first(usize::MAX)
    }

    /// The same with at most `max` errors.
    pub fn render_first(&self, max: usize) -> String {
        let files = self.sources.files.iter();
        let files: Vec<_> = files.map(|(n, t)| (n.as_str(), t.as_str())).collect();
        self.list.render_first(&files, max)
    }

    /// One JSON object per diagnostic, for `--log json` (LLD 14).
    pub fn json_lines(&self) -> Vec<serde_json::Value> {
        let main = self.sources.files.first().map(|(name, _)| name);
        self.list
            .0
            .iter()
            .map(|d| {
                serde_json::json!({
                    "severity": d.severity.name(),
                    "code": d.code.as_str(),
                    "path": d.path,
                    "file": d.span.as_ref().map(|s| &s.file).or(main),
                    "line": d.span.as_ref().map(|s| s.line),
                    "column": d.span.as_ref().map(|s| s.column),
                    "message": d.message,
                    "suggestion": d.suggestion,
                    "help": d.help,
                    "notes": d.notes,
                })
            })
            .collect()
    }

    /// The line of the file that a finding marks, the name of the file and
    /// the number of the line.
    pub fn marked(&self, x: &Diagnostic) -> Option<serde_json::Value> {
        let s = x.span.as_ref()?;
        let mut files = self.sources.files.iter();
        let (_, text) = files.find(|(name, _)| *name == s.file)?;
        let line = text.lines().nth(s.line.checked_sub(1)?)?;
        let left = line.chars().count().saturating_sub(s.column - 1);
        let long = text.get(s.bytes.clone()).map_or(1, |t| t.chars().count());
        Some(serde_json::json!({
            "file": s.file, "line": s.line, "column": s.column,
            "length": long.min(left).max(1), "text": line,
        }))
    }

    /// The findings of one severity.
    pub fn of(&self, severity: Severity) -> impl Iterator<Item = &Diagnostic> {
        self.list.0.iter().filter(move |d| d.severity == severity)
    }
}

/// A message of fem-form that marks a place:
///
/// ```text
/// 1:16: unknown operator 'gard'
///   inner(grad(u), gard(v))*dx = v*dx
///                  ^^^^
/// ```
struct Marked<'a> {
    what: &'a str,
    /// The line of the form, and the bytes of it that are marked.
    line: &'a str,
    start: usize,
    len: usize,
    /// What follows the mark.
    rest: &'a str,
}

impl Marked<'_> {
    fn read(message: &str) -> Option<Marked<'_>> {
        let (first, more) = message.split_once("\n  ")?;
        let (line, marks) = more.split_once("\n  ")?;
        let mut parts = first.splitn(3, ':');
        let mut number = || parts.next()?.parse::<usize>().ok();
        number()?;
        number()?;
        let what = parts.next()?.trim_start();
        let (marks, rest) = marks.split_at(marks.find('\n').unwrap_or(marks.len()));
        let before = marks.find('^')?;
        let bytes = |n: usize| line.chars().take(n).map(char::len_utf8).sum::<usize>();
        let start = bytes(before);
        let len = bytes(marks.len()) - start;
        Some(Marked {
            what,
            line,
            start,
            len,
            rest,
        })
    }
}

/// The catalog's `'static` code for a code read back as text (modules'
/// codes that are not in the catalog become `plan.problem`).
pub fn static_code(code: &str) -> ErrorCode {
    fem_ids::ERRORS
        .iter()
        .chain(fem_ids::WARNINGS.iter())
        .find(|c| c.code.as_str() == code)
        .map(|c| c.code)
        .unwrap_or(fem_ids::codes::PLAN_PROBLEM)
}
