//! Helpers on the generated [`ErrorObject`] (D-049, D-096, D-106).

use fem_ids::{Category, ErrorCode};

use crate::diag::{general_help, note_line, what_and_why};
use crate::generated::error as g;
use crate::{ErrorObject, Severity};

impl From<Category> for g::Category {
    fn from(c: Category) -> Self {
        match c {
            Category::InvalidParams => g::Category::InvalidParams,
            Category::Unsupported => g::Category::Unsupported,
            Category::InvalidInput => g::Category::InvalidInput,
            Category::InvalidOutput => g::Category::InvalidOutput,
            Category::Numerical => g::Category::Numerical,
            Category::TimeoutCancelled => g::Category::TimeoutCancelled,
            Category::Crash => g::Category::Crash,
            Category::Internal => g::Category::Internal,
        }
    }
}

impl From<g::Category> for Category {
    fn from(c: g::Category) -> Self {
        match c {
            g::Category::InvalidParams => Category::InvalidParams,
            g::Category::Unsupported => Category::Unsupported,
            g::Category::InvalidInput => Category::InvalidInput,
            g::Category::InvalidOutput => Category::InvalidOutput,
            g::Category::Numerical => Category::Numerical,
            g::Category::TimeoutCancelled => Category::TimeoutCancelled,
            g::Category::Crash => Category::Crash,
            g::Category::Internal => Category::Internal,
        }
    }
}

impl ErrorObject {
    /// A kernel error object for a catalog code. The category comes from the
    /// catalog; a wrapper code (which has none) gets `internal` until
    /// [`ErrorObject::with_cause`] sets the inner error's category.
    pub fn new(code: ErrorCode, message: impl Into<String>) -> ErrorObject {
        let category = code.category().unwrap_or(Category::Internal);
        ErrorObject {
            code: code
                .as_str()
                .try_into()
                .expect("catalog codes match the error schema's pattern"),
            category: category.into(),
            module: None,
            stage: None,
            message: message.into(),
            hint: None,
            recoverable: None,
            details: Default::default(),
            cause: None,
            location: None,
        }
    }

    /// The error and everything that led to it, the outermost first.
    pub fn chain(&self) -> impl Iterator<Item = &ErrorObject> {
        std::iter::successors(Some(self), |e| e.cause.as_deref())
    }

    /// The error for people, in the form of the compiler-style diagnostics:
    /// what is wrong, why, its causes, the way out and where to read more.
    /// `times`: how often it came; `extra`: a line of the caller.
    pub fn text(&self, severity: Severity, times: usize, extra: Option<&str>) -> String {
        let code = self.code.as_str();
        let times = match times {
            0 | 1 => String::new(),
            n => format!(" x{n}"),
        };
        let (what, why) = what_and_why(&self.message);
        let mut text = format!("{}[{code}]{times}: {what}\n", severity.name());
        let mut line = |l: &str| text += &format!(" = {}\n", l.replace('\n', "\n   "));
        let module = self.chain().find_map(|c| c.module.as_deref());
        if let Some(m) = module.filter(|m| !self.message.contains(*m)) {
            line(&format!("module: {m}"));
        }
        if let Some(w) = why {
            line(&note_line(w));
        }
        let mut above = self;
        for c in self.chain().skip(1) {
            // A message often quotes its cause already: then the code is all
            // there is to add.
            match (above.message.contains(&c.message), above.code == c.code) {
                (true, true) => {}
                (true, false) => line(&format!("caused by [{}]", c.code.as_str())),
                _ => line(&format!("caused by [{}]: {}", c.code.as_str(), c.message)),
            }
            above = c;
        }
        if let Some(l) = extra {
            line(l);
        }
        let hint = self.chain().find_map(|c| c.hint.as_deref());
        if let Some(h) = hint.or_else(|| general_help(code)) {
            line(&format!("help: {h}"));
        }
        // The first cause of an error says most.
        let read = match severity {
            Severity::Error => above.code.as_str(),
            _ => code,
        };
        line(&format!("see: fem explain {read}"));
        text
    }

    /// Adds a hint.
    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    /// Says whether a smaller time step may help.
    pub fn with_recoverable(mut self, yes: bool) -> Self {
        self.recoverable = Some(yes);
        self
    }

    /// Names the module that raised it.
    pub fn with_module(mut self, module: impl Into<String>) -> Self {
        self.module = Some(module.into());
        self
    }

    /// Names the pipeline stage.
    pub fn with_stage(mut self, stage: impl Into<String>) -> Self {
        self.stage = Some(stage.into());
        self
    }

    /// Adds one detail field (numbers a script may want).
    pub fn with_detail(mut self, key: &str, value: impl Into<serde_json::Value>) -> Self {
        self.details.insert(key.to_string(), value.into());
        self
    }

    /// Chains the inner error (D-098). A wrapper code
    /// (`host.service_failed`, `host.module_error`) takes the inner
    /// error's category.
    pub fn with_cause(mut self, cause: ErrorObject) -> Self {
        if fem_ids::category_of(&self.code).is_none() {
            self.category = cause.category;
        }
        self.cause = Some(Box::new(cause));
        self
    }

    /// The category as the fem-ids type.
    pub fn category(&self) -> Category {
        self.category.into()
    }

    /// The JSON-RPC error number for this error (D-096).
    pub fn jsonrpc_code(&self) -> i32 {
        self.category().jsonrpc_code()
    }
}
