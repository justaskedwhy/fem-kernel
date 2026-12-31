//! Errors of fem-form, each with its catalog code ("Forms").
//!
//! Messages that point into the user's text carry the line, the column and
//! a caret under the place, like a compiler (D-070):
//!
//! ```text
//! 1:14: expected ')' but found '*'
//!   k*inner(u, v*dx
//!                ^
//! ```

use fem_ids::{Category, ErrorCode, codes};

/// Shorthand for results of this crate.
pub type Result<T> = std::result::Result<T, FormError>;

/// A byte range in the source text.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Span {
    /// First byte.
    pub start: usize,
    /// One past the last byte.
    pub end: usize,
}

impl Span {
    /// A span from `start` to `end`.
    pub fn new(start: usize, end: usize) -> Span {
        Span { start, end }
    }

    /// The smallest span covering both.
    pub fn to(self, other: Span) -> Span {
        Span::new(self.start.min(other.start), self.end.max(other.end))
    }

    /// Renders `msg` with the line, column and a caret line under the span.
    pub fn render(self, src: &str, msg: &str) -> String {
        let start = self.start.min(src.len());
        let line_start = src[..start].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let line_end = src[start..]
            .find('\n')
            .map(|i| start + i)
            .unwrap_or(src.len());
        let line_no = src[..start].matches('\n').count() + 1;
        let col = src[line_start..start].chars().count();
        let width = src[start..self.end.clamp(start, line_end)]
            .chars()
            .count()
            .max(1);
        // Of a very long line only what is around the place.
        const AROUND: usize = 100;
        let line = src[line_start..line_end].chars();
        let (from, more) = match line.clone().count() > 4 * AROUND {
            true => (col.saturating_sub(AROUND), 2 * AROUND),
            false => (0, usize::MAX),
        };
        let line: String = line.skip(from).take(more).collect();
        format!(
            "{}:{}: {}\n  {}\n  {}{}",
            line_no,
            col + 1,
            msg,
            line,
            " ".repeat(col - from),
            "^".repeat(width.min(more))
        )
    }
}

/// Everything fem-form can refuse.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FormError {
    /// The text does not parse (rendered with location).
    #[error("{0}")]
    Parse(String),
    /// An undefined name (rendered with location and did-you-mean).
    #[error("{0}")]
    UnknownSymbol(String),
    /// An undefined operator (rendered with location and did-you-mean).
    #[error("{0}")]
    UnknownOp(String),
    /// A short operator name that two modules provide (D-139).
    #[error("{0}")]
    AmbiguousOp(String),
    /// Units disagree (both sides named).
    #[error("{0}")]
    Units(String),
    /// Shapes disagree.
    #[error("{0}")]
    Shape(String),
    /// A term is not linear in the test function.
    #[error("{0}")]
    NotLinearInTest(String),
    /// A time term outside the v1 limit (D-031).
    #[error("{0}")]
    TimeTerm(String),
    /// An operator without a derivative rule (D-086).
    #[error("{0}")]
    NoDerivative(String),
    /// A compiled kernel disagrees with the reference evaluator.
    #[error("{0}")]
    KernelMismatch(String),
    /// Something the reference evaluator cannot do.
    #[error("{0}")]
    Unsupported(String),
    /// Part of the design that this kernel refuses to run
    /// (docs/deferred.md).
    #[error("{0}")]
    NotSupported(String),
}

impl FormError {
    /// The catalog code.
    pub fn code(&self) -> ErrorCode {
        match self {
            FormError::Parse(_) => codes::FORM_PARSE,
            FormError::UnknownSymbol(_) => codes::FORM_UNKNOWN_SYMBOL,
            FormError::UnknownOp(_) => codes::FORM_UNKNOWN_OP,
            FormError::AmbiguousOp(_) => codes::PLAN_OPERATOR_AMBIGUOUS,
            FormError::Units(_) => codes::FORM_UNITS,
            FormError::Shape(_) => codes::FORM_SHAPE,
            FormError::NotLinearInTest(_) => codes::FORM_NOT_LINEAR_IN_TEST,
            FormError::TimeTerm(_) => codes::FORM_TIME_TERM,
            FormError::NoDerivative(_) => codes::FORM_NO_DERIVATIVE,
            FormError::KernelMismatch(_) => codes::FORM_KERNEL_MISMATCH,
            FormError::Unsupported(_) => codes::FORM_UNSUPPORTED,
            FormError::NotSupported(_) => codes::PLAN_NOT_SUPPORTED,
        }
    }

    /// The category of the code.
    pub fn category(&self) -> Category {
        self.code().category().unwrap_or(Category::Internal)
    }

    /// The message text.
    pub fn message(&self) -> &str {
        match self {
            FormError::Parse(m)
            | FormError::UnknownSymbol(m)
            | FormError::UnknownOp(m)
            | FormError::AmbiguousOp(m)
            | FormError::Units(m)
            | FormError::Shape(m)
            | FormError::NotLinearInTest(m)
            | FormError::TimeTerm(m)
            | FormError::NoDerivative(m)
            | FormError::KernelMismatch(m)
            | FormError::Unsupported(m)
            | FormError::NotSupported(m) => m,
        }
    }

    /// Same kind of error with a new message.
    pub(crate) fn with_message(&self, msg: String) -> FormError {
        match self {
            FormError::Parse(_) => FormError::Parse(msg),
            FormError::UnknownSymbol(_) => FormError::UnknownSymbol(msg),
            FormError::UnknownOp(_) => FormError::UnknownOp(msg),
            FormError::AmbiguousOp(_) => FormError::AmbiguousOp(msg),
            FormError::Units(_) => FormError::Units(msg),
            FormError::Shape(_) => FormError::Shape(msg),
            FormError::NotLinearInTest(_) => FormError::NotLinearInTest(msg),
            FormError::TimeTerm(_) => FormError::TimeTerm(msg),
            FormError::NoDerivative(_) => FormError::NoDerivative(msg),
            FormError::KernelMismatch(_) => FormError::KernelMismatch(msg),
            FormError::Unsupported(_) => FormError::Unsupported(msg),
            FormError::NotSupported(_) => FormError::NotSupported(msg),
        }
    }
}

/// Edit distance, for did-you-mean.
pub(crate) fn levenshtein(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != *cb);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// The closest candidate within distance 2 (ties: first in order).
pub(crate) fn did_you_mean<'a>(
    name: &str,
    candidates: impl Iterator<Item = &'a str>,
) -> Option<String> {
    let mut best: Option<(usize, &str)> = None;
    for c in candidates {
        let d = levenshtein(name, c);
        if d <= 2 && d < name.chars().count().max(2) && best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, c));
        }
    }
    best.map(|(_, c)| c.to_string())
}
