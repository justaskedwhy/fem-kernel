//! Golden tests over `schemas/examples` (LLD fem-schema, Tests):
//! every valid example parses and round-trips; every invalid one fails with
//! exactly the expected codes and paths (`<name>.expect`, one `code path`
//! per line).

use std::path::{Path, PathBuf};

use fem_schema::{ErrorObject, Lock, Manifest, Message, ProblemFile, Schema, SchemaError};
use serde_json::Value;

fn examples() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/examples")
}

fn files(kind: &str, area: &str) -> Vec<PathBuf> {
    let dir = examples().join(kind).join(area);
    let mut v: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_none_or(|e| e != "expect"))
        .collect();
    v.sort();
    assert!(!v.is_empty(), "no examples in {}", dir.display());
    v
}

fn read<T: Schema>(path: &Path) -> Result<T, SchemaError> {
    let text = std::fs::read_to_string(path).unwrap();
    if path.extension().is_some_and(|e| e == "json") {
        fem_schema::from_json(&text)
    } else {
        fem_schema::from_toml(&text)
    }
}

/// Parses, writes back to JSON, parses again: the same document.
fn round_trip<T: Schema + PartialEq + std::fmt::Debug>(area: &str) {
    for path in files("valid", area) {
        let first: T = read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let json = fem_schema::to_json(&first);
        let second: T = fem_schema::from_json(&json)
            .unwrap_or_else(|e| panic!("{} (round trip): {e}", path.display()));
        assert_eq!(first, second, "{}", path.display());
        // JSON examples: equal to the input up to field order and ignored fields.
        if path.extension().is_some_and(|e| e == "json") {
            let input: Value =
                serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            let output: Value = serde_json::from_str(&json).unwrap();
            assert_subset(&output, &input, &path.display().to_string());
        }
    }
}

/// Every field of `sub` is in `sup` with the same value (null counts as absent).
fn assert_subset(sub: &Value, sup: &Value, ctx: &str) {
    match (sub, sup) {
        (Value::Object(a), Value::Object(b)) => {
            for (k, v) in a {
                match b.get(k) {
                    Some(w) => assert_subset(v, w, &format!("{ctx}.{k}")),
                    None => assert!(v.is_null(), "{ctx}.{k} appeared"),
                }
            }
            for (k, w) in b {
                if !a.contains_key(k) && !w.is_null() && !k.starts_with("added_") {
                    panic!("{ctx}.{k} was lost");
                }
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{ctx}");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_subset(x, y, &format!("{ctx}[{i}]"));
            }
        }
        (Value::Number(a), Value::Number(b)) => assert_eq!(a.as_f64(), b.as_f64(), "{ctx}"),
        _ => assert_eq!(sub, sup, "{ctx}"),
    }
}

fn expect_invalid<T: Schema + std::fmt::Debug>(area: &str) {
    for path in files("invalid", area) {
        let err = read::<T>(&path).expect_err(&path.display().to_string());
        let expect_path = path.with_extension("expect");
        let expected: Vec<(String, String)> = std::fs::read_to_string(&expect_path)
            .unwrap_or_else(|_| panic!("missing {}", expect_path.display()))
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let (c, p) = l.split_once(' ').unwrap_or((l, ""));
                (c.to_string(), p.trim().to_string())
            })
            .collect();
        let mut found: Vec<(String, String)> = match &err {
            SchemaError::Invalid { problems, .. } => problems
                .iter()
                .map(|p| (p.code.as_str().to_string(), p.path.clone()))
                .collect(),
            other => vec![(other.code().as_str().to_string(), String::new())],
        };
        let mut expected = expected;
        expected.sort();
        found.sort();
        found.dedup();
        assert_eq!(found, expected, "{}: {err}", path.display());
    }
}

#[test]
fn problem_files() {
    round_trip::<ProblemFile>("problem");
    expect_invalid::<ProblemFile>("problem");
}

#[test]
fn manifests() {
    round_trip::<Manifest>("manifest");
    expect_invalid::<Manifest>("manifest");
}

#[test]
fn locks() {
    round_trip::<Lock>("lock");
    expect_invalid::<Lock>("lock");
}

#[test]
fn error_objects() {
    round_trip::<ErrorObject>("error");
    expect_invalid::<ErrorObject>("error");
}

#[test]
fn messages() {
    round_trip::<Message>("msg");
    expect_invalid::<Message>("msg");
}
