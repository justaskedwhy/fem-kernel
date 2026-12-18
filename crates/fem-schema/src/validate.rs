//! Runs the JSON Schema validator and collects every problem at once.

use serde_json::Value;

use crate::{Schema, Strictness};
use fem_ids::{ErrorCode, codes};

/// One problem found in a document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    /// `schema.unknown_key` or `schema.invalid`.
    pub code: ErrorCode,
    /// Where, as a dotted path with indices: `ports.inputs[2].unit`. Empty
    /// for the document itself.
    pub path: String,
    /// What is wrong.
    pub message: String,
    /// "did you mean `units_check`?" for a close unknown key.
    pub suggestion: Option<String>,
    /// Other help, e.g. the keys allowed at this place.
    pub help: Option<String>,
    /// For an unknown key: the key itself (its location is the key, not the value).
    pub key: Option<String>,
}

impl Problem {
    pub(crate) fn invalid(path: String, message: String) -> Problem {
        Problem {
            code: codes::SCHEMA_INVALID,
            path,
            message,
            suggestion: None,
            help: None,
            key: None,
        }
    }
}

pub(crate) fn problems<T: Schema>(value: &Value) -> Vec<Problem> {
    let schema = T::schema_value();
    let mut out: Vec<Problem> = Vec::new();
    for err in T::validator().iter_errors(value) {
        let segments: Vec<String> = err.instance_path().iter().map(|s| s.to_string()).collect();
        let path = dotted(value, &segments);
        match err.kind() {
            jsonschema::error::ValidationErrorKind::AdditionalProperties { unexpected } => {
                let allowed = allowed_keys(schema, err.schema_path().as_str());
                for key in unexpected {
                    let key_path = if path.is_empty() {
                        key.clone()
                    } else {
                        format!("{path}.{key}")
                    };
                    let code = match T::STRICTNESS {
                        Strictness::Strict => codes::SCHEMA_UNKNOWN_KEY,
                        Strictness::Lenient => continue,
                    };
                    let place = if path.is_empty() {
                        "the document".to_string()
                    } else {
                        format!("[{path}]")
                    };
                    out.push(Problem {
                        code,
                        path: key_path,
                        message: format!("unknown key `{key}` in {place}"),
                        suggestion: suggest(key, &allowed).map(|s| format!("did you mean `{s}`?")),
                        help: (!allowed.is_empty())
                            .then(|| format!("keys allowed here: {}", allowed.join(", "))),
                        key: Some(key.clone()),
                    });
                }
            }
            _ => {
                let mut p = Problem::invalid(path, err.to_string());
                p.help = description_at(schema, err.schema_path().as_str())
                    .map(|d| format!("expected: {d}"));
                out.push(p);
            }
        }
    }
    // One report per place and message, in document order of discovery.
    let mut seen = std::collections::HashSet::new();
    out.retain(|p| seen.insert((p.path.clone(), p.message.clone())));
    out
}

/// Turns JSON-pointer segments into `a.b[2].c`, using the instance to tell
/// array indices from keys.
fn dotted(root: &Value, segments: &[String]) -> String {
    let mut out = String::new();
    let mut cur = Some(root);
    for seg in segments {
        match cur {
            Some(Value::Array(items)) => {
                out.push_str(&format!("[{seg}]"));
                cur = seg.parse::<usize>().ok().and_then(|i| items.get(i));
            }
            other => {
                if !out.is_empty() {
                    out.push('.');
                }
                out.push_str(seg);
                cur = other.and_then(|v| v.get(seg));
            }
        }
    }
    out
}

/// The property names allowed where an `additionalProperties` keyword failed.
fn allowed_keys(schema: &Value, schema_path: &str) -> Vec<String> {
    let parent = schema_path.rsplit_once('/').map_or("", |(p, _)| p);
    let Some(sub) = schema.pointer(parent) else {
        return Vec::new();
    };
    let mut keys: Vec<String> = sub
        .get("properties")
        .and_then(|p| p.as_object())
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    keys.sort();
    keys
}

/// The `description` of the schema whose keyword failed, if it has one.
fn description_at(schema: &Value, schema_path: &str) -> Option<String> {
    let parent = schema_path.rsplit_once('/').map_or("", |(p, _)| p);
    schema
        .pointer(parent)?
        .get("description")?
        .as_str()
        .map(str::to_string)
}

/// The closest allowed key within edit distance 2, if any.
pub(crate) fn suggest(key: &str, allowed: &[String]) -> Option<String> {
    allowed
        .iter()
        .map(|a| (edit_distance(key, a), a))
        .filter(|(d, _)| *d <= 2)
        .min_by_key(|(d, a)| (*d, (*a).clone()))
        .map(|(_, a)| a.clone())
}

/// Levenshtein distance over characters.
pub(crate) fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut row = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != cb);
            row.push(sub.min(prev[j + 1] + 1).min(row[j] + 1));
        }
        prev = row;
    }
    prev[b.len()]
}
