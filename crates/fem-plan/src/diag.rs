//! Plan-time diagnostics: every check reports here, with the place in the
//! problem file, and the run stops only after all checks ran (D-091, L-48).

use fem_ids::ErrorCode;
use fem_schema::diag::locate;
use fem_schema::{Diagnostic, Diagnostics, ErrorObject, Severity};

/// The diagnostics of one plan, with the text they point into.
#[derive(Debug, Default, Clone)]
pub struct Diags {
    /// The list.
    pub list: Diagnostics,
    /// File name as shown.
    pub file: String,
    /// problem.toml as run.
    pub text: String,
}

impl Diags {
    /// For `file` with `text`.
    pub fn new(file: &str, text: &str) -> Diags {
        Diags {
            list: Diagnostics::default(),
            file: file.into(),
            text: text.into(),
        }
    }

    fn push(
        &mut self,
        severity: Severity,
        code: ErrorCode,
        path: &str,
        msg: String,
    ) -> &mut Diagnostic {
        let span = if path.is_empty() {
            None
        } else {
            locate(&self.file, &self.text, path, false)
        };
        self.list.push(Diagnostic {
            severity,
            code,
            path: path.into(),
            span,
            message: msg,
            suggestion: None,
            help: None,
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

    /// An error object from another crate, at `path`.
    pub fn object(&mut self, e: &ErrorObject, path: &str) {
        let d = self.error(static_code(&e.code), path, e.message.clone());
        if let Some(h) = &e.hint {
            d.help = Some(h.clone());
        }
    }

    /// Adds schema diagnostics.
    pub fn extend(&mut self, d: Diagnostics) {
        self.list.0.extend(d.0);
    }

    /// True if any is an error.
    pub fn has_errors(&self) -> bool {
        self.list.has_errors()
    }

    /// Compiler-style text (D-070).
    pub fn render(&self) -> String {
        self.list.render(&self.file, &self.text)
    }

    /// One JSON object per diagnostic, for `--log json` (LLD 14).
    pub fn json_lines(&self) -> Vec<serde_json::Value> {
        self.list
            .0
            .iter()
            .map(|d| {
                serde_json::json!({
                    "severity": match d.severity {
                        Severity::Error => "error",
                        Severity::Warning => "warning",
                        Severity::Note => "note",
                    },
                    "code": d.code.as_str(),
                    "path": d.path,
                    "file": d.span.as_ref().map(|s| s.file.clone()).unwrap_or_else(|| self.file.clone()),
                    "line": d.span.as_ref().map(|s| s.line),
                    "column": d.span.as_ref().map(|s| s.column),
                    "message": d.message,
                    "suggestion": d.suggestion,
                    "help": d.help,
                })
            })
            .collect()
    }

    /// As error objects, for run.json.
    pub fn notes(&self, severity: Severity) -> Vec<(String, String)> {
        self.list
            .0
            .iter()
            .filter(|d| d.severity == severity)
            .map(|d| {
                let at = if d.path.is_empty() {
                    String::new()
                } else {
                    format!(" (at {})", d.path)
                };
                (d.code.as_str().to_string(), format!("{}{at}", d.message))
            })
            .collect()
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
