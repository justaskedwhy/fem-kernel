//! Runs the JSON Schema validator and collects every problem at once.

use crate::generated::problem::BcOn;
use serde_json::Value;

use crate::{Schema, Strictness};
use fem_ids::{ErrorCode, codes, warnings as codes_w};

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

impl BcOn {
    /// The tags, by name or number.
    pub fn tags(&self) -> Vec<String> {
        match self {
            BcOn::String(s) => vec![s.clone()],
            BcOn::Integer(n) => vec![n.to_string()],
            BcOn::Array(all) => all.iter().map(ToString::to_string).collect(),
        }
    }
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
    collect(T::validator(), T::schema_value(), value, T::STRICTNESS)
}

/// Checks `value` against a JSON Schema known only at run time: the
/// `[parameters]` and `[geometry]` of a module's manifest. `at` is the path
/// of `value` in the file it comes from. A schema that lists `properties` and
/// does not mention `additionalProperties` takes no other keys, so that a
/// typing mistake is found. `Err`: the schema itself is wrong.
pub fn check_value(schema: &Value, value: &Value, at: &str) -> Result<Vec<Problem>, String> {
    let mut schema = schema.clone();
    if let Some(m) = schema.as_object_mut() {
        if m.contains_key("properties") && !m.contains_key("additionalProperties") {
            m.insert("additionalProperties".into(), Value::Bool(false));
        }
    }
    let v = jsonschema::validator_for(&schema).map_err(|e| e.to_string())?;
    let mut list = collect(&v, &schema, value, Strictness::Strict);
    for p in &mut list {
        if at.is_empty() {
            continue;
        }
        p.path = match p.path.as_str() {
            "" => at.to_string(),
            rest => format!("{at}.{rest}"),
        };
        p.message = p.message.replace("in the document", &format!("in [{at}]"));
    }
    Ok(list)
}

/// What to say about a document that is right: keys that are on their way out
/// (`deprecated` in the schema, with what to use instead in `x-use`), and a
/// document written for a newer minor version than this reader knows (D-070).
pub fn usage<T: Schema>(value: &Value) -> Vec<Problem> {
    let mut out = newer_minor::<T>(value).into_iter().collect();
    let root = T::schema_value();
    old_keys(root, root, value, "", &mut out);
    out
}

/// The same for a value of the part `at` of a schema (`/$defs/Name`).
pub fn deprecated_in(root: &Value, at: &str, value: &Value) -> Vec<Problem> {
    let mut out = Vec::new();
    if let Some(s) = root.pointer(at) {
        old_keys(root, s, value, "", &mut out);
    }
    out
}

fn newer_minor<T: Schema>(value: &Value) -> Option<Problem> {
    let key = T::VERSION_KEY?;
    let claimed = crate::claimed_version::<T>(value)?;
    if claimed.major != T::ID.major || claimed.minor <= T::ID.minor {
        return None;
    }
    Some(Problem {
        code: codes_w::SCHEMA_NEWER_MINOR,
        path: key.to_string(),
        message: format!(
            "written for {claimed}, this kernel knows {}; what the newer version adds is not there",
            T::ID
        ),
        suggestion: None,
        help: Some("nothing to do if there is no other error; else upgrade the kernel".into()),
        key: None,
    })
}

fn old_keys(root: &Value, schema: &Value, value: &Value, at: &str, out: &mut Vec<Problem>) {
    let to = schema.get("$ref").and_then(Value::as_str);
    let to = to.and_then(|r| r.strip_prefix('#'));
    if let Some(s) = to.and_then(|p| root.pointer(p)) {
        old_keys(root, s, value, at, out);
    }
    for k in ["oneOf", "anyOf", "allOf"] {
        for s in schema
            .get(k)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            old_keys(root, s, value, at, out);
        }
    }
    match value {
        Value::Object(m) => {
            for (k, v) in m {
                let path = match at {
                    "" => k.clone(),
                    at => format!("{at}.{k}"),
                };
                let own = schema.get("properties").and_then(|p| p.get(k));
                let Some(s) = own.or_else(|| schema.get("additionalProperties")) else {
                    continue;
                };
                let old = s.get("deprecated").and_then(Value::as_bool) == Some(true);
                if old && !out.iter().any(|p| p.path == path) {
                    let new = s.get("x-use").and_then(Value::as_str);
                    out.push(Problem {
                        code: codes_w::SCHEMA_DEPRECATED,
                        message: format!("`{path}` is deprecated; it still works"),
                        path: path.clone(),
                        suggestion: None,
                        help: new.map(|n| format!("use `{n}`")),
                        key: Some(k.clone()),
                    });
                }
                old_keys(root, s, v, &path, out);
            }
        }
        Value::Array(l) => {
            if let Some(s) = schema.get("items") {
                for (k, v) in l.iter().enumerate() {
                    old_keys(root, s, v, &format!("{at}[{k}]"), out);
                }
            }
        }
        _ => {}
    }
}

fn collect(
    validator: &jsonschema::Validator,
    schema: &Value,
    value: &Value,
    strictness: Strictness,
) -> Vec<Problem> {
    let mut out: Vec<Problem> = Vec::new();
    // Keys that are not there, and keys that look like a slip for another.
    let (mut absent, mut meant) = (Vec::new(), Vec::new());
    for err in validator.iter_errors(value) {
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
                    let code = match strictness {
                        Strictness::Strict => codes::SCHEMA_UNKNOWN_KEY,
                        Strictness::Lenient => continue,
                    };
                    let near = suggest(key, &allowed);
                    meant.extend(near.clone().map(|n| (path.clone(), n)));
                    let place = if path.is_empty() {
                        "the document".to_string()
                    } else {
                        format!("[{path}]")
                    };
                    out.push(Problem {
                        code,
                        path: key_path,
                        message: format!("unknown key `{key}` in {place}"),
                        suggestion: near.map(|s| format!("did you mean `{s}`?")),
                        help: (!allowed.is_empty())
                            .then(|| format!("keys allowed here: {}", closest(key, &allowed))),
                        key: Some(key.clone()),
                    });
                }
            }
            jsonschema::error::ValidationErrorKind::Enum { options } => {
                let given = err.instance();
                let names = options.as_array().into_iter().flatten();
                let names: Vec<String> = names
                    .map(|v| v.as_str().map_or(v.to_string(), str::to_string))
                    .collect();
                let mut p = Problem::invalid(path, format!("{given} is not a value of this key"));
                let near = given.as_str().and_then(|g| suggest(g, &names));
                p.suggestion = near.map(|s| format!("did you mean \"{s}\"?"));
                let given = given.as_str().unwrap_or_default();
                p.help = Some(format!("one of {}", closest(given, &names)));
                out.push(p);
            }
            jsonschema::error::ValidationErrorKind::Required { property } => {
                let key = property.as_str().unwrap_or_default().to_string();
                absent.push((out.len(), (path.clone(), key)));
                let mut p = Problem::invalid(path, err.to_string());
                p.help = description_at(schema, err.schema_path().as_str())
                    .map(|d| format!("expected: {d}"));
                out.push(p);
            }
            _ => {
                let mut p = Problem::invalid(path, err.to_string());
                p.help = description_at(schema, err.schema_path().as_str())
                    .map(|d| format!("expected: {d}"));
                out.push(p);
            }
        }
    }
    // A misspelled key is one mistake, not also a missing one.
    for (at, key) in absent.iter().rev() {
        if meant.contains(key) {
            out.remove(*at);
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

/// The closest allowed name within edit distance 2, or 1 for names of up to
/// three letters unless they only have the same letters; if any. Of two
/// that are as close, the one with the same end (`cels`: `cells`, not `cell`).
pub fn suggest(key: &str, allowed: &[String]) -> Option<String> {
    let letters = |s: &str| {
        let mut l: Vec<char> = s.to_lowercase().chars().collect();
        l.sort_unstable();
        l
    };
    let near = |d: usize, a: &str| d <= 1 || (d == 2 && a.len() > 3) || letters(a) == letters(key);
    allowed
        .iter()
        .map(|a| (edit_distance(key, a), a))
        .filter(|(d, a)| near(*d, a))
        .min_by_key(|(d, a)| (*d, a.chars().last() != key.chars().last(), (*a).clone()))
        .map(|(_, a)| a.clone())
}

/// The names for a help line: all of a short list, the three closest to
/// `key` of a long one, with the number of the others.
pub fn closest(key: &str, all: &[String]) -> String {
    if all.len() <= 8 {
        return all.join(", ");
    }
    let mut by: Vec<&String> = all.iter().collect();
    by.sort_by_key(|a| (edit_distance(key, a), (*a).clone()));
    let first = [by[0].as_str(), by[1], by[2]].join(", ");
    format!("{first}{}{} more", AND, all.len() - 3)
}

/// Stands before the number of names that [`closest`] left out.
const AND: &str = " and ";

/// True if a help line ends in a list that [`closest`] cut.
pub fn is_cut(help: &str) -> bool {
    let n = help.strip_suffix(" more").and_then(|h| h.rsplit_once(AND));
    n.is_some_and(|(_, n)| n.parse::<usize>().is_ok())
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
