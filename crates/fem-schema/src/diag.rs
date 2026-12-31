//! Compiler-style diagnostics for files people write (D-070).
//!
//! Every problem is reported at once, each with its place in the file, a
//! short explanation and, where possible, a fix:
//!
//! ```text
//! error[schema.unknown_key]: unknown key `unit_check` in [linalg.default]
//!   ┌─ problem.toml:14:1
//!   │
//! 14 │ unit_check = "warn"
//!   │ ^^^^^^^^^^ did you mean `units_check`?
//! ```
//!
//! fem-schema provides the types and the rendering; fem-plan and fem-host
//! add their own checks (ports, units, services) into the same list, so the
//! user sees one report.

use std::ops::Range;

use codespan_reporting::diagnostic::{Diagnostic as CsDiagnostic, Label};
use codespan_reporting::files::SimpleFiles;
use codespan_reporting::term;
use fem_ids::{ErrorCode, codes};

use crate::load::{line_col, toml_to_json};
use crate::validate::Problem;
use crate::{Schema, SchemaError, from_value};

/// How serious a diagnostic is.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub enum Severity {
    /// Stops the run.
    Error,
    /// Reported, never stops a run (unless `--deny-warnings`).
    Warning,
    /// Extra information.
    Note,
}

impl Severity {
    /// `error`, `warning` or `note`.
    pub fn name(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "note",
        }
    }
}

/// A place in a file: name, 1-based line and column, length, and the byte
/// range used for rendering.
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub struct Span {
    /// File name as the user gave it.
    pub file: String,
    /// 1-based line.
    pub line: usize,
    /// 1-based column, in characters.
    pub column: usize,
    /// Length in bytes.
    pub length: usize,
    /// Byte range in the file.
    pub bytes: Range<usize>,
}

/// One diagnostic: severity, code, where, what, and how to fix it.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct Diagnostic {
    /// Error, warning or note.
    pub severity: Severity,
    /// Catalog code, e.g. `schema.unknown_key`.
    pub code: ErrorCode,
    /// Dotted path in the document, e.g. `linalg.default.unit_check`.
    pub path: String,
    /// Where in the file, when known.
    pub span: Option<Span>,
    /// What is wrong.
    pub message: String,
    /// A concrete fix: "did you mean `units_check`?".
    pub suggestion: Option<String>,
    /// How to fix it.
    pub help: Option<String>,
    /// More lines, such as what is installed for this slot.
    pub notes: Vec<String>,
}

/// What is wrong and, when the message goes on, why (D-143). A message says
/// first what is wrong; the rest follows after `; ` or on the next lines.
pub fn what_and_why(message: &str) -> (&str, Option<&str>) {
    let line = message.find('\n').unwrap_or(message.len());
    match message[..line].find("; ") {
        Some(at) => (&message[..at], Some(&message[at + 2..])),
        None => match message[line..].trim_start_matches('\n') {
            "" => (&message[..line], None),
            why => (&message[..line], Some(why)),
        },
    }
}

/// The `note:` line for the why of a message. Text that is set in, such as a
/// line of a form with a mark under it, starts below.
pub(crate) fn note_line(why: &str) -> String {
    let gap = if why.starts_with(' ') { "\n" } else { " " };
    format!("note:{gap}{why}")
}

/// Whether a `"` that was meant to be in a text ended it: something follows
/// the text at this place, and a later `"` on the line was to be its end.
fn closed_early(text: &str, line: usize, col: usize) -> bool {
    let Some(l) = text.lines().nth(line.saturating_sub(1)) else {
        return false;
    };
    let at = l.char_indices().nth(col.saturating_sub(1));
    let (before, after) = l.split_at(at.map_or(l.len(), |(i, _)| i));
    let ended = before.trim_end();
    // The number of quotes that count: all but the ones after a backslash.
    let quotes = ended.replace("\\\\", "").replace("\\\"", "");
    let quotes = quotes.matches('"').count();
    ended.ends_with('"')
        && !ended.ends_with("\"\"\"")
        && quotes > 0
        && quotes % 2 == 0
        && after.contains('"')
        && !after.trim_start().starts_with([',', ']', '}', '#'])
}

/// The value at this place, when it is text without quotes: `square`, or
/// `210 GPa`. Its place and what is there.
fn unquoted(text: &str, line: usize, col: usize) -> Option<(Range<usize>, String)> {
    let start: usize = text
        .split_inclusive('\n')
        .take(line.checked_sub(1)?)
        .map(str::len)
        .sum();
    let l = text.get(start..)?.lines().next()?;
    if l.trim_start().starts_with('[') {
        return None;
    }
    let col = l.char_indices().nth(col.saturating_sub(1));
    let col = col.map_or(l.len(), |(i, _)| i);
    // The value begins after the last sign before the place and ends before
    // the next one.
    let head = l.get(..=col).unwrap_or(l).trim_end();
    let from = head.rfind(['=', ',', '['])? + 1;
    let rest = &l[from..];
    let rest = &rest[..rest.find([',', ']', '}', '#']).unwrap_or(rest.len())];
    let word = rest.trim();
    let from = from + rest.find(word)?;
    let first = word.chars().next()?;
    let plain = first.is_alphanumeric() || matches!(first, '-' | '/' | '.');
    let letters = word.chars().any(char::is_alphabetic);
    let right = format!("x = {word}").parse::<toml::Table>().is_ok();
    let odd = |c: char| matches!(c, '"' | '\'' | '=' | '{' | '\\');
    if !plain || !letters || right || word.contains(odd) || l[..from].matches('"').count() % 2 == 1
    {
        return None;
    }
    let at = start + from;
    Some((at..at + word.len(), word.to_string()))
}

/// How to fix a finding that does not say so itself: every warning has a way
/// out, so the catalog's stands in for it.
pub fn general_help(code: &str) -> Option<&'static str> {
    let entry = fem_ids::catalog_entry(code)?;
    let fix = entry.explain.fix;
    (entry.level != fem_ids::Level::Error && !fix.is_empty()).then_some(fix)
}

/// A list of diagnostics, errors and warnings together, returned whole.
#[derive(Clone, Eq, PartialEq, Debug, Default)]
pub struct Diagnostics(pub Vec<Diagnostic>);

impl Diagnostics {
    /// True if any diagnostic is an error.
    pub fn has_errors(&self) -> bool {
        self.0.iter().any(|d| d.severity == Severity::Error)
    }

    /// Number of errors and of warnings.
    pub fn counts(&self) -> (usize, usize) {
        let errors = self
            .0
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .count();
        let warnings = self
            .0
            .iter()
            .filter(|d| d.severity == Severity::Warning)
            .count();
        (errors, warnings)
    }

    /// Adds a diagnostic (fem-plan and fem-host add their own checks here).
    pub fn push(&mut self, d: Diagnostic) {
        self.0.push(d);
    }

    /// Turns a [`SchemaError`] into diagnostics, locating each problem in
    /// the TOML `text` of `file`.
    pub fn from_toml_error(err: &SchemaError, file: &str, text: &str) -> Diagnostics {
        let located = |path: &str, key: Option<&str>| locate(file, text, path, key.is_some());
        let diags = match err {
            SchemaError::Syntax { line, col, .. } if unquoted(text, *line, *col).is_some() => {
                let (at, word) = unquoted(text, *line, *col).unwrap_or_default();
                vec![Diagnostic {
                    severity: Severity::Error,
                    code: codes::SCHEMA_SYNTAX,
                    path: String::new(),
                    span: Some(span(file, text, at)),
                    message: "text needs quotes".into(),
                    suggestion: Some(format!("write \"{word}\"")),
                    help: None,
                    notes: vec![],
                }]
            }
            SchemaError::Syntax { line, col, message } => vec![Diagnostic {
                severity: Severity::Error,
                code: codes::SCHEMA_SYNTAX,
                path: String::new(),
                span: offset_of(text, *line, *col).map(|o| span(file, text, o..o + 1)),
                message: message.clone(),
                suggestion: None,
                help: closed_early(text, *line, *col).then(|| {
                    "the `\"` before this ends the text; inside a text write `\\\"`, or put the whole text in single quotes: '...'".into()
                }),
                notes: vec![],
            }],
            SchemaError::UnsupportedVersion { .. } => vec![Diagnostic {
                severity: Severity::Error,
                code: err.code(),
                path: String::new(),
                span: None,
                message: err.to_string(),
                suggestion: None,
                help: Some("upgrade the kernel, or write the file for a supported version".into()),
                notes: vec![],
            }],
            SchemaError::Invalid { problems, .. } => problems
                .iter()
                .map(|p: &Problem| Diagnostic {
                    severity: Severity::Error,
                    code: p.code,
                    path: p.path.clone(),
                    span: located(&p.path, p.key.as_deref()),
                    message: p.message.clone(),
                    suggestion: p.suggestion.clone(),
                    help: p.help.clone(),
                    notes: vec![],
                })
                .collect(),
        };
        let mut diags = diags;
        // Report in file order; problems without a place go last.
        diags.sort_by_key(|d| d.span.as_ref().map_or(usize::MAX, |s| s.bytes.start));
        Diagnostics(diags)
    }

    /// Renders every diagnostic compiler style, plus a summary line. Plain
    /// text; [`crate::paint::paint`] adds the colours of a terminal.
    pub fn render(&self, file: &str, text: &str) -> String {
        self.render_first(&[(file, text)], usize::MAX)
    }

    /// The same for places in several files (name and text), with at most
    /// `max` errors: the first ones, since the later ones often follow from
    /// them.
    pub fn render_first(&self, texts: &[(&str, &str)], max: usize) -> String {
        let mut files = SimpleFiles::new();
        for (name, text) in texts {
            files.add(*name, *text);
        }
        let config = term::Config::default();
        let mut out = String::new();
        let mut errors = 0;
        // Warnings that say the same are shown once, with their number.
        let same = |a: &Diagnostic, b: &Diagnostic| {
            a.severity == Severity::Warning && (a.code, &a.message) == (b.code, &b.message)
        };
        for (k, d) in self.0.iter().enumerate() {
            errors += usize::from(d.severity == Severity::Error);
            let shown = d.severity != Severity::Error || errors <= max;
            if !shown || self.0[..k].iter().any(|e| same(d, e)) {
                continue;
            }
            let n = self.0[k..].iter().filter(|e| same(d, e)).count();
            let (what, why) = what_and_why(&d.message);
            let message = match n {
                0 | 1 => what.to_string(),
                n => format!("{what} (x{n})"),
            };
            let mut cs = match d.severity {
                Severity::Error => CsDiagnostic::error(),
                Severity::Warning => CsDiagnostic::warning(),
                Severity::Note => CsDiagnostic::note(),
            }
            .with_code(d.code.as_str())
            .with_message(&message);
            let file = |s: &Span| texts.iter().position(|(name, _)| *name == s.file);
            if let Some((s, id)) = d.span.as_ref().and_then(|s| Some((s, file(s)?))) {
                let label = Label::primary(id, s.bytes.clone());
                cs = cs.with_labels(vec![match &d.suggestion {
                    Some(sug) => label.with_message(sug),
                    None => label,
                }]);
            } else if let Some(sug) = &d.suggestion {
                cs = cs.with_notes(vec![sug.clone()]);
            }
            cs.notes.extend(why.map(note_line));
            let help = d.help.as_deref();
            let help = help.or_else(|| general_help(d.code.as_str()));
            cs.notes.extend(help.map(|h| format!("help: {h}")));
            cs.notes.extend(d.notes.iter().cloned());
            cs.notes.push(format!("see: fem explain {}", d.code));
            match term::emit_into_string(&config, &files, &cs) {
                Ok(s) => out.push_str(&s),
                Err(_) => out.push_str(&format!(
                    "{}[{}]: {}\n",
                    d.severity.name(),
                    d.code,
                    d.message
                )),
            }
        }
        if errors > max {
            out.push_str(&format!("{} more (fem check --all)\n", errors - max));
        }
        let (e, w) = self.counts();
        out.push_str(&format!(
            "{e} error{}, {w} warning{}.\n",
            if e == 1 { "" } else { "s" },
            if w == 1 { "" } else { "s" }
        ));
        out
    }
}

/// Reads a TOML file people write and returns either the typed value or
/// every problem as diagnostics with places in the file.
pub fn check_toml<T: Schema>(file: &str, text: &str) -> Result<T, Diagnostics> {
    toml_to_json(text)
        .and_then(from_value::<T>)
        .map_err(|e| Diagnostics::from_toml_error(&e, file, text))
}

/// The warnings about a TOML document that [`check_toml`] takes: old keys and
/// a newer minor version (D-070).
pub fn usage_toml<T: Schema>(file: &str, text: &str) -> Diagnostics {
    let value = toml_to_json(text).unwrap_or_default();
    let one = |p: Problem| Diagnostic {
        severity: Severity::Warning,
        code: p.code,
        span: locate(file, text, &p.path, p.key.is_some()),
        path: p.path,
        message: p.message,
        suggestion: p.suggestion,
        help: p.help,
        notes: vec![],
    };
    Diagnostics(crate::usage::<T>(&value).into_iter().map(one).collect())
}

/// Where the dotted `path` (`a.b[2].c`) is in TOML `text`: its value, or
/// its key when `key` is set, falling back to the closest parent. For
/// checks outside fem-schema (fem-plan's plan-time checks) that report
/// into the same diagnostics.
pub fn locate(file: &str, text: &str, path: &str, key: bool) -> Option<Span> {
    locate_toml(text, path, key).map(|(r, _)| span(file, text, r))
}

/// The same over several files (name and text) that make one document: the
/// file that has the most of the path, the first of those that have as much.
pub fn locate_in(files: &[(String, String)], path: &str, key: bool) -> Option<Span> {
    let all = files.iter().filter_map(|(file, text)| {
        let (r, deep) = locate_toml(text, path, key)?;
        Some((deep, span(file, text, r)))
    });
    let mut best: Option<(usize, Span)> = None;
    for (deep, s) in all {
        if best.as_ref().is_none_or(|b| deep > b.0) {
            best = Some((deep, s));
        }
    }
    best.map(|b| b.1)
}

/// The place of these bytes of `text`.
pub fn span(file: &str, text: &str, bytes: Range<usize>) -> Span {
    let (line, column) = line_col(text, bytes.start);
    Span {
        file: file.to_string(),
        line,
        column,
        length: bytes.len(),
        bytes,
    }
}

fn offset_of(text: &str, line: usize, col: usize) -> Option<usize> {
    if line == 0 {
        return None;
    }
    let start: usize = text
        .split_inclusive('\n')
        .take(line - 1)
        .map(str::len)
        .sum();
    let line_text = text.get(start..)?.split('\n').next()?;
    let col_off: usize = line_text
        .chars()
        .take(col.saturating_sub(1))
        .map(char::len_utf8)
        .sum();
    Some((start + col_off).min(text.len().saturating_sub(1)))
}

/// Finds the byte range of a dotted path (`a.b[2].c`) in TOML text: the key
/// itself when `want_key`, else the value. Falls back to the closest parent
/// that exists. Also gives how many parts of the path were there.
fn locate_toml(text: &str, path: &str, want_key: bool) -> Option<(Range<usize>, usize)> {
    use toml::de::{DeTable, DeValue};
    let root = DeTable::parse(text).ok()?;
    let segs = split_path(path);
    let mut best: Option<(Range<usize>, usize)> = None;
    let mut cur_table: Option<&DeTable<'_>> = Some(root.get_ref());
    let mut cur_value: Option<&DeValue<'_>> = None;
    for (i, seg) in segs.iter().enumerate() {
        let last = i + 1 == segs.len();
        match seg {
            Seg::Key(k) => {
                let table = match (cur_table, cur_value) {
                    (Some(t), _) => t,
                    (None, Some(DeValue::Table(t))) => t,
                    _ => break,
                };
                let Some((key, val)) = table
                    .iter()
                    .find(|(key, _)| key.get_ref().as_ref() == k.as_str())
                else {
                    break;
                };
                let place = if last && want_key {
                    key.span()
                } else {
                    val.span()
                };
                best = Some((place, i + 1));
                cur_table = None;
                cur_value = Some(val.get_ref());
            }
            Seg::Index(n) => {
                let Some(DeValue::Array(items)) = cur_value else {
                    break;
                };
                let Some(item) = items.get(*n) else { break };
                best = Some((item.span(), i + 1));
                cur_table = None;
                cur_value = Some(item.get_ref());
            }
        }
    }
    best.filter(|(r, _)| r.end <= text.len())
}

enum Seg {
    Key(String),
    Index(usize),
}

fn split_path(path: &str) -> Vec<Seg> {
    let mut out = Vec::new();
    for part in path.split('.').filter(|p| !p.is_empty()) {
        let mut rest = part;
        if let Some(i) = rest.find('[') {
            if i > 0 {
                out.push(Seg::Key(rest[..i].to_string()));
            }
            rest = &rest[i..];
            while let Some(stripped) = rest.strip_prefix('[') {
                let Some(close) = stripped.find(']') else {
                    break;
                };
                if let Ok(n) = stripped[..close].parse() {
                    out.push(Seg::Index(n));
                }
                rest = &stripped[close + 1..];
            }
        } else {
            out.push(Seg::Key(rest.to_string()));
        }
    }
    out
}
