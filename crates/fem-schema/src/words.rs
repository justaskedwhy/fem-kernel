//! What a schema asks for, in the words of the messages: `a whole number of
//! at least 1`, not `{"type": "integer", "minimum": 1}`.

use std::fmt::Write as _;

use serde_json::Value;

/// `s`, or what its `$ref` in `root` names; a description next to the
/// `$ref` wins.
pub fn follow<'a>(s: &'a Value, root: &'a Value) -> &'a Value {
    let to = s["$ref"].as_str().and_then(|r| r.strip_prefix('#'));
    to.and_then(|p| root.pointer(p)).unwrap_or(s)
}

/// A text of a schema without the numbers of the decisions behind it, such
/// as `(D-091)`.
pub fn without_ids(text: &str) -> String {
    let id = |w: &&str| {
        let n = w.trim().split_once('-');
        n.is_some_and(|(a, n)| {
            a.len() == 1 && !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit())
        })
    };
    let mut out = String::new();
    let mut rest = text;
    while let Some(i) = rest.find(" (") {
        let end = rest[i..].find(')').map_or(rest.len(), |e| i + e + 1);
        let inside = rest[i + 2..end].trim_end_matches(')');
        let all: Vec<&str> = inside.split(", ").collect();
        let kept: Vec<&str> = all.iter().copied().filter(|w| !id(w)).collect();
        out.push_str(&rest[..i]);
        if kept.len() == all.len() {
            out.push_str(&rest[i..end]);
        } else if !kept.is_empty() {
            let _ = write!(out, " ({})", kept.join(", "));
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    match out.split_once("; ") {
        Some((first, after)) if id(&first) => after.into(),
        _ => out,
    }
}

/// What the schema `s` takes, to follow `expected`.
pub fn expected(s: &Value, root: &Value) -> String {
    if s["$ref"]
        .as_str()
        .is_some_and(|r| r.ends_with("/ModuleRef"))
    {
        return "a module such as \"fem.ref.direct@^1\"".into();
    }
    let s = follow(s, root);
    if let Some(e) = s["enum"].as_array() {
        let all: Vec<String> = e.iter().map(Value::to_string).collect();
        return either(&all);
    }
    if !s["const"].is_null() {
        return s["const"].to_string();
    }
    for k in ["oneOf", "anyOf"] {
        if let Some(l) = s[k].as_array() {
            let mut all: Vec<String> = Vec::new();
            for x in l.iter().map(|x| expected(x, root)) {
                if !all.contains(&x) {
                    all.push(x);
                }
            }
            return either(&all);
        }
    }
    let one = |t: &str| match t {
        "integer" => format!("a whole number{}", range(s)),
        "number" => format!("a number{}", range(s)),
        "string" => "text in quotes".into(),
        "boolean" => "true or false".into(),
        "array" => {
            let n = |k: &str| s[k].as_u64();
            let size = match (n("minItems").filter(|n| *n > 1), n("maxItems")) {
                (Some(a), Some(b)) if a == b => format!(" of {a}"),
                (Some(a), Some(b)) => format!(" of {a} to {b}"),
                (Some(a), None) => format!(" of at least {a}"),
                (None, Some(b)) => format!(" of at most {b}"),
                (None, None) => String::new(),
            };
            match s["items"].is_object() {
                true => format!("a list{size}, each {}", expected(&s["items"], root)),
                false => format!("a list{size}"),
            }
        }
        "object" => {
            let keys = s["required"].as_array().into_iter().flatten();
            let keys: Vec<String> = keys
                .filter_map(Value::as_str)
                .map(|k| format!("{k} = ..."))
                .collect();
            match keys.is_empty() {
                true => "a table".into(),
                false => format!("a table {{ {} }}", keys.join(", ")),
            }
        }
        t => t.into(),
    };
    match &s["type"] {
        Value::Array(l) => {
            let all: Vec<String> = l.iter().filter_map(Value::as_str).map(one).collect();
            either(&all)
        }
        Value::String(t) => one(t),
        _ => "another value".into(),
    }
}

/// `a, b or c`.
fn either(all: &[String]) -> String {
    match all {
        [] => String::new(),
        [one] => one.clone(),
        [first @ .., last] => format!("{} or {last}", first.join(", ")),
    }
}

/// ` from 1 to 4`, ` above 0`, ` of at least 1`.
fn range(s: &Value) -> String {
    let n = |k: &str| s[k].as_number().map(ToString::to_string);
    let low = n("minimum").map(|n| format!("of at least {n}"));
    let low = low.or_else(|| n("exclusiveMinimum").map(|n| format!("above {n}")));
    let high = n("maximum").map(|n| format!("of at most {n}"));
    let high = high.or_else(|| n("exclusiveMaximum").map(|n| format!("below {n}")));
    match (low, high, n("minimum"), n("maximum")) {
        (_, _, Some(a), Some(b)) => format!(" from {a} to {b}"),
        (Some(a), Some(b), ..) => format!(" {a} and {b}"),
        (Some(a), None, ..) | (None, Some(a), ..) => format!(" {a}"),
        (None, None, ..) => String::new(),
    }
}

/// A value of the file, to follow `found`; long ones by their kind only.
pub fn found(v: &Value) -> String {
    match v {
        Value::String(s) if s.chars().count() <= 60 => format!("the text {v}"),
        Value::String(_) => "a long text".into(),
        Value::Object(_) => "a table".into(),
        Value::Array(_) => "a list".into(),
        Value::Null => "nothing".into(),
        v => v.to_string(),
    }
}

/// A number in a message: -3e-10, not -0.0000000003, and 12.5 as it is.
pub fn number(v: f64) -> String {
    match v.abs() {
        a if a == 0.0 || (1e-4..1e7).contains(&a) || !v.is_finite() => v.to_string(),
        _ => format!("{v:e}"),
    }
}

/// `1 component`, `2 components`.
pub fn counted(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}
