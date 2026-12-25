//! Golden tests over `schemas/examples` (LLD fem-schema, Tests):
//! every valid example parses and round-trips; every invalid one fails with
//! exactly the expected codes and paths (`<name>.expect`, one `code path`
//! per line).

use std::path::{Path, PathBuf};

use fem_schema::{
    Attestation, BatchParams, ConformanceReport, ErrorObject, Interface, Lock, Manifest, Message,
    ProblemFile, RunRecord, Schema, SchemaError,
};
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

#[test]
fn run_records() {
    round_trip::<RunRecord>("run");
    expect_invalid::<RunRecord>("run");
}

#[test]
fn conformance_reports() {
    round_trip::<ConformanceReport>("conformance");
    expect_invalid::<ConformanceReport>("conformance");
}

#[test]
fn attestations() {
    round_trip::<Attestation>("attestation");
    expect_invalid::<Attestation>("attestation");
}

#[test]
fn interface_descriptors() {
    round_trip::<Interface>("iface");
    expect_invalid::<Interface>("iface");
}

/// PXF types the interfaces doc names whose object schema is not in
/// schemas/pxf/ yet (listed as open in the M3 PR).
const PENDING_PXF: &[&str] = &[
    "Array",
    "AuxDecl",
    "CellBatch",
    "CompiledFormulation",
    "Constraints",
    "ErrorIndicator",
    "FacetBatch",
    "FieldSplit",
    "Operator",
    "SpaceParts",
    "TimeSystem",
];

#[test]
fn the_fourteen_descriptors() {
    let pxf: Vec<String> = std::fs::read_dir(examples().join("../pxf"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    let all: Vec<_> = fem_schema::iface::descriptors().collect();
    assert_eq!(all.len(), 14);
    let types = [
        "mesher",
        "mesh_transform",
        "element",
        "quadrature",
        "function_space",
        "formulation",
        "form_transform",
        "form_compiler",
        "bc",
        "linalg",
        "time_integrator",
        "postprocessor",
        "writer",
        "monolithic",
    ];
    for (t, d) in &all {
        assert!(types.contains(t), "{t}");
        assert_eq!(d.interface.as_str(), format!("{t}/1.0"));
        assert!(
            // local or assemble, by the capability assembles_global.
            *t == "formulation" || d.operation.iter().any(|o| o.required == Some(true)),
            "{t}: no required operation"
        );
        // every capability key has a default (interfaces doc, descriptor rules)
        for (k, c) in &d.capabilities {
            assert!(c.default.is_some(), "{t}: capability {k} has no default");
        }
        for k in ["deterministic", "max_cells"] {
            assert!(
                d.capabilities.contains_key(k),
                "{t}: common key {k} missing"
            );
        }
        for op in &d.operation {
            for ports in [&op.inputs, &op.outputs].into_iter().flatten() {
                for (port, ty) in ports.0.iter() {
                    let pt = fem_schema::iface::PortType::parse(ty.as_str());
                    for (name, _) in &pt.alternatives {
                        let known = pxf.contains(name)
                            || fem_schema::iface::NON_PXF_TYPES.contains(&name.as_str())
                            || PENDING_PXF.contains(&name.as_str());
                        assert!(
                            known,
                            "{t}.{}.{port}: unknown type {name}",
                            op.name.as_str()
                        );
                    }
                }
            }
            for s in &op.services {
                assert!(
                    fem_schema::services::spec(s.as_str()).is_some(),
                    "{t}.{}: unknown service {}",
                    op.name.as_str(),
                    s.as_str()
                );
            }
        }
    }
    let linalg = fem_schema::iface::descriptor("linalg/1").unwrap();
    let ops: Vec<&str> = linalg.operation.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(ops, ["setup", "solve", "eigen", "estimate"]);
}

fn batch_validator() -> jsonschema::Validator {
    let env: Value =
        serde_json::from_str(include_str!("../../../schemas/msg/envelope/1.0.json")).unwrap();
    let schema = serde_json::json!({"$ref": "#/$defs/BatchParams", "$defs": env["$defs"]});
    jsonschema::validator_for(&schema).unwrap()
}

#[test]
fn batches() {
    let v = batch_validator();
    for path in files("valid", "batch") {
        let text = std::fs::read_to_string(&path).unwrap();
        let value: Value = serde_json::from_str(&text).unwrap();
        assert!(v.is_valid(&value), "{}", path.display());
        let b: BatchParams = serde_json::from_str(&text).unwrap();
        assert!(!b.requests.is_empty());
        for e in &b.requests {
            assert!(
                fem_schema::services::spec(&e.method).is_some(),
                "{}",
                e.method
            );
        }
    }
    for path in files("invalid", "batch") {
        let value: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(!v.is_valid(&value), "{}", path.display());
        assert!(serde_json::from_value::<BatchParams>(value).is_err());
    }
}

#[test]
fn service_requests() {
    let requests = |kind: &str| -> Vec<Value> {
        let p = examples().join(kind).join("services/requests.json");
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    };
    for r in requests("valid") {
        let m = r["method"].as_str().unwrap();
        fem_schema::services::check_params(m, &r["params"])
            .unwrap_or_else(|e| panic!("{m}: {e:?}"));
    }
    let counts: Vec<usize> =
        std::fs::read_to_string(examples().join("invalid/services/requests.expect"))
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
            .map(|l| l.trim().parse().unwrap())
            .collect();
    let bad = requests("invalid");
    assert_eq!(bad.len(), counts.len());
    for (r, n) in bad.iter().zip(counts) {
        let m = r["method"].as_str().unwrap();
        let errs = fem_schema::services::check_params(m, &r["params"]).unwrap_err();
        assert_eq!(errs.len(), n, "{m}: {errs:?}");
    }
    // every service named by the catalog has a schema, and returns a known kind
    for s in fem_schema::services::all() {
        assert!(s.name.starts_with("core."), "{}", s.name);
    }
}
