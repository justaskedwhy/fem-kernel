use super::*;
use fem_ids::codes;

const PROBLEM_WITH_TYPOS: &str = r#"schema = "fem.problem/1.0"

[time]
start = "0 s"
ned = "600 s"

[linalg.default]
use = "fem.ref.cg_amg@^1"
unit_check = "warn"
"#;

#[test]
fn unknown_key_gets_did_you_mean_and_location() {
    let diags = check_toml::<ProblemFile>("problem.toml", PROBLEM_WITH_TYPOS).unwrap_err();
    assert!(diags.has_errors());
    assert_eq!(diags.counts(), (2, 0));
    let ned = diags
        .0
        .iter()
        .find(|d| d.path == "time.ned")
        .expect("time.ned reported");
    assert_eq!(ned.code, codes::SCHEMA_UNKNOWN_KEY);
    assert_eq!(ned.suggestion.as_deref(), Some("did you mean `end`?"));
    let span = ned.span.as_ref().unwrap();
    assert_eq!((span.line, span.column, span.length), (5, 1, 3));
    let uc = diags
        .0
        .iter()
        .find(|d| d.path == "linalg.default.unit_check")
        .unwrap();
    assert_eq!(uc.span.as_ref().unwrap().line, 9);

    let text = diags.render("problem.toml", PROBLEM_WITH_TYPOS);
    assert!(
        text.contains("error[schema.unknown_key]: unknown key `ned` in [time]"),
        "{text}"
    );
    assert!(text.contains("problem.toml:5:1"), "{text}");
    assert!(text.contains("did you mean `end`?"), "{text}");
    assert!(text.contains("2 errors, 0 warnings."), "{text}");
}

#[test]
fn syntax_errors_have_line_and_column() {
    let err = from_toml::<ProblemFile>("schema = \"fem.problem/1.0\nx = 1\n").unwrap_err();
    assert_eq!(err.code(), codes::SCHEMA_SYNTAX);
    assert!(
        matches!(err, SchemaError::Syntax { line: 1, .. }),
        "{err:?}"
    );
    let err = from_json::<Message>("{\"jsonrpc\": ").unwrap_err();
    assert_eq!(err.code(), codes::SCHEMA_SYNTAX);
    let diags = check_toml::<ProblemFile>("p.toml", "schema = [").unwrap_err();
    assert_eq!(diags.0[0].code, codes::SCHEMA_SYNTAX);
    assert!(diags.0[0].span.is_some());
}

#[test]
fn value_problems_point_at_the_value() {
    let text = "schema = \"fem.problem/1.0\"\n[output]\noff_grid = \"nearest\"\n";
    let diags = check_toml::<ProblemFile>("p.toml", text).unwrap_err();
    let d = &diags.0[0];
    assert_eq!(d.code, codes::SCHEMA_INVALID);
    assert_eq!(d.path, "output.off_grid");
    let s = d.span.as_ref().unwrap();
    assert_eq!(&text[s.bytes.clone()], "\"nearest\"");
}

#[test]
fn messages_are_lenient_files_are_strict() {
    // A newer minor version may add fields to a message: ignored (D-070).
    let m: Message =
        from_json(r#"{"jsonrpc": "2.0", "method": "log", "params": {}, "future": 1}"#).unwrap();
    assert_eq!(m.method.as_deref(), Some("log"));
    // In a manifest an unknown key is an error.
    let err = from_toml::<Manifest>("manifest_version = 1\nfuture = 1\n").unwrap_err();
    assert!(
        matches!(&err, SchemaError::Invalid { problems, .. } if problems.iter().any(|p| p.code == codes::SCHEMA_UNKNOWN_KEY))
    );
}

#[test]
fn unsupported_major_version() {
    let err = from_toml::<ProblemFile>("schema = \"fem.problem/3.1\"\n").unwrap_err();
    assert_eq!(err.code(), codes::SCHEMA_UNSUPPORTED_VERSION);
    assert_eq!(err.category(), Category::Unsupported);
    let err = from_toml::<Manifest>("manifest_version = 2\n").unwrap_err();
    assert_eq!(err.code(), codes::SCHEMA_UNSUPPORTED_VERSION);
    // A newer minor of the same major is read.
    let p: Result<ProblemFile, _> = from_toml("schema = \"fem.problem/1.4\"\n");
    assert!(p.is_ok());
}

#[test]
fn negotiation_picks_the_highest_common_version() {
    let id = |name, major, minor| SchemaId { name, major, minor };
    let ours = [id("pxf", 1, 2), id("pxf", 2, 0), id("mesher", 1, 1)];
    assert_eq!(negotiate(&ours, &[id("pxf", 1, 1)]), Some(id("pxf", 1, 1)));
    assert_eq!(
        negotiate(&ours, &[id("pxf", 1, 5), id("pxf", 2, 3)]),
        Some(id("pxf", 2, 0))
    );
    assert_eq!(negotiate(&ours, &[id("pxf", 3, 0)]), None);
    assert_eq!(negotiate(&ours, &[]), None);
    assert_eq!(id("problem", 1, 0).to_string(), "fem.problem/1.0");
}

#[test]
fn every_supported_schema_has_one_id_and_compiles() {
    let mut names: Vec<_> = SUPPORTED.iter().map(|s| s.name).collect();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), SUPPORTED.len());
    let _ = ProblemFile::validator();
    let _ = Manifest::validator();
    let _ = Lock::validator();
    let _ = ErrorObject::validator();
    let _ = Message::validator();
    for v in [
        ProblemFile::schema_value(),
        Manifest::schema_value(),
        Lock::schema_value(),
        ErrorObject::schema_value(),
        Message::schema_value(),
    ] {
        assert_eq!(v["$schema"], "https://json-schema.org/draft/2020-12/schema");
    }
}

#[test]
fn error_object_from_catalog_code() {
    let e = ErrorObject::new(codes::LINALG_NOT_CONVERGED, "linear solve did not converge")
        .with_module("fem.ref.cg_amg@1.2.0")
        .with_stage("time_loop")
        .with_hint("try [linalg.fallback]")
        .with_detail("iterations", 1000);
    assert_eq!(e.category(), Category::Numerical);
    assert_eq!(e.jsonrpc_code(), -32005);
    let json = to_json(&e);
    let back: ErrorObject = from_json(&json).unwrap();
    assert_eq!(back, e);
    assert_eq!(back.details["iterations"], 1000);

    // A wrapper takes the category of the error it carries (D-098).
    let w = ErrorObject::new(codes::HOST_SERVICE_FAILED, "core.linalg.solve failed")
        .with_cause(e.clone());
    assert_eq!(w.category(), Category::Numerical);
    assert_eq!(w.cause.as_deref(), Some(&e));
    // A normal code keeps its own category.
    let n = ErrorObject::new(codes::INTEGRATOR_STEP_FAILED, "gave up")
        .with_cause(ErrorObject::new(codes::SHM_OOM, "oom"));
    assert_eq!(n.category(), Category::Numerical);
}

#[test]
fn edit_distance_and_suggestions() {
    use crate::validate::{edit_distance, suggest};
    assert_eq!(edit_distance("ned", "end"), 2);
    assert_eq!(edit_distance("unit_check", "units_check"), 1);
    assert_eq!(edit_distance("", "abc"), 3);
    let allowed: Vec<String> = ["start", "end", "dt0", "max_rejects"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(suggest("ned", &allowed).as_deref(), Some("end"));
    assert_eq!(suggest("completely_off", &allowed), None);
}

#[test]
fn schema_error_display_lists_problems() {
    let err = from_toml::<ProblemFile>(PROBLEM_WITH_TYPOS).unwrap_err();
    let s = err.to_string();
    assert!(
        s.starts_with("fem.problem/1.0 does not match its schema"),
        "{s}"
    );
    assert!(s.contains("(and 1 more)"), "{s}");
}

#[test]
fn generated_types_are_usable() {
    let p: ProblemFile = from_toml(include_str!(
        "../../../schemas/examples/valid/problem/plate-heat.toml"
    ))
    .unwrap();
    let mesher = p.mesher.as_ref().unwrap();
    assert_eq!(mesher.use_.as_str(), "fem.ref.box_mesher@^1");
    assert_eq!(p.linalg.len(), 2);
    assert!(p.fields.contains_key("T"));
    let m: Manifest = from_toml(include_str!(
        "../../../schemas/examples/valid/manifest/quadtree_mesher.toml"
    ))
    .unwrap();
    assert_eq!(m.module.id.as_str(), "org.example.quadtree_mesher");
    assert_eq!(m.entry.driver.len(), 2);
}

/// Found by fuzzing: the TOML parser names the last byte of the text, which
/// can be inside a character.
#[test]
fn an_error_inside_a_character_has_a_place() {
    for text in [
        "a = \"\"\"\nk\0b\u{feff}",
        "a = \"\"\"\nk\u{feff}",
        "a = \"é",
        "é",
    ] {
        let e = check_toml::<ProblemFile>("problem.toml", text).unwrap_err();
        assert!(!e.render("problem.toml", text).is_empty(), "{text:?}");
    }
    assert_eq!(crate::load::line_col("a\nbé", 4), (2, 2));
}

#[test]
fn numbers_and_counts_read_well() {
    use crate::words::{counted, number};
    for (v, text) in [
        (-0.0000000003, "-3e-10"),
        (0.0, "0"),
        (12.5, "12.5"),
        (2.1e11, "2.1e11"),
        (0.001, "0.001"),
        (f64::NAN, "NaN"),
    ] {
        assert_eq!(number(v), text);
    }
    assert_eq!(counted(1, "component"), "1 component");
    assert_eq!(counted(2, "component"), "2 components");
}
