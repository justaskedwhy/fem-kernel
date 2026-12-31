//! What helps the user: messages with a way out, `fem explain`, `fem keys`,
//! `fem modules show`, `fem new problem`, the schema for editors, `fem
//! doctor`, and the words of every `--help`.
//!
//! The snapshots are in `tests/snapshots`; `FEM_BLESS=1 cargo test -p
//! fem-cli --test help` writes them anew.

mod support;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;
use support::project::{Project, example, with};
use support::{modules, text};

fn fem(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fem"))
        .env("FEM_BUILTIN_MODULES", modules())
        .env("HOME", dir)
        .env_remove("FEM_MODULE_PATH")
        .current_dir(dir)
        .args(args)
        .output()
        .expect("fem runs")
}

fn ok(dir: &Path, args: &[&str]) -> String {
    let o = fem(dir, args);
    assert!(o.status.success(), "{args:?}:\n{}", text(&o));
    String::from_utf8(o.stdout).unwrap()
}

/// What a failing command says.
fn fails(dir: &Path, args: &[&str]) -> String {
    let o = fem(dir, args);
    assert_eq!(o.status.code(), Some(1), "{args:?}:\n{}", text(&o));
    text(&o)
}

fn has(said: &str, all: &[&str]) {
    for w in all {
        assert!(said.contains(w), "no {w:?} in\n{said}");
    }
}

/// `new` against the file in `tests/snapshots`.
fn snapshot(name: &str, new: &str) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/snapshots");
    let file = dir.join(name);
    if std::env::var_os("FEM_BLESS").is_some() {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&file, new).unwrap();
        return;
    }
    let old = std::fs::read_to_string(&file).unwrap_or_default();
    let at = old.lines().zip(new.lines()).position(|(a, b)| a != b);
    let at = at.unwrap_or(old.lines().count().min(new.lines().count()));
    let line = |t: &str| t.lines().nth(at).unwrap_or("(the end)").to_string();
    assert!(
        old == new,
        "{name}:{} is\n  {}\nand was\n  {}\nIf that is meant: FEM_BLESS=1 cargo test -p fem-cli --test help",
        at + 1,
        line(new),
        line(&old)
    );
}

#[test]
fn the_help_of_every_command() {
    let dir = tempfile::tempdir().unwrap();
    let mut all = String::new();
    let mut open = vec![vec![]];
    while let Some(path) = open.pop() {
        let mut args: Vec<&str> = path.iter().map(String::as_str).collect();
        args.push("--help");
        let help = ok(dir.path(), &args);
        // `fem --help` lists its commands in groups (Start:, Run:, ...)
        // before Options:; the others in one block under Commands:.
        let own = match help.split("Commands:\n").nth(1) {
            Some(rest) => rest
                .lines()
                .take_while(|l| l.starts_with("  "))
                .collect::<Vec<_>>(),
            None if path.is_empty() => help
                .split("Options:\n")
                .next()
                .unwrap_or_default()
                .lines()
                .filter(|l| l.starts_with("  ") && !l.starts_with("  fem "))
                .collect(),
            None => vec![],
        };
        let names = own.into_iter().filter_map(|l| l.split_whitespace().next());
        let below: Vec<_> = names
            .filter(|n| *n != "help")
            .map(|n| [path.clone(), vec![n.to_string()]].concat())
            .collect();
        open.extend(below.into_iter().rev());
        all += &format!("==== fem {}\n{}\n", args.join(" "), help.trim_end());
    }
    snapshot("help.txt", &all);
}

const POISSON: &str = r#"schema = "fem.problem/1.0"

[units]
system = "nondimensional"

[geometry]
shape = "square"

[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 4 }

[fields.u]
space = { degree = 1 }

[equations]
weak_form = "inner(grad(u), grad(v))*dx = v*dx"

[[bc]]
field = "u"
on = "left"
value = 0

[linalg.default]
use = "fem.ref.direct@^1"
"#;

/// Each mistake gets one message with its line, a way out and where to read
/// on; what is installed comes from the registry.
#[test]
fn messages_of_a_problem_file() {
    let dir = tempfile::tempdir().unwrap();
    let mut all = String::new();
    let cases: [(&str, &str, &str); 11] = [
        ("a key", "degree = 1", "degre = 1"),
        ("a table", "[linalg.default]", "[linalgs.default]"),
        ("a value of a module", "\"square\"", "\"sqare\""),
        ("a param of a module", "cells = 4", "cels = 4"),
        ("a tag", "\"left\"", "\"lfet\""),
        ("a field", "field = \"u\"", "field = \"w\""),
        ("a module", "box_mesher", "box_meshr"),
        ("a module without its publisher", "fem.ref.direct", "direct"),
        (
            "no solver",
            "[linalg.default]\nuse = \"fem.ref.direct@^1\"\n",
            "",
        ),
        (
            "no mesher",
            "[mesher]\nuse = \"fem.ref.box_mesher@^1\"\nparams = { cells = 4 }\n",
            "",
        ),
        ("a function", "grad(v)", "gard(v)"),
    ];
    for (what, old, new) in cases {
        std::fs::write(dir.path().join("p.toml"), with(POISSON, old, new)).unwrap();
        let o = fem(dir.path(), &["check", "p.toml", "--out", "x"]);
        assert_eq!(o.status.code(), Some(1), "{what}:\n{}", text(&o));
        std::fs::remove_dir_all(dir.path().join("runs")).ok();
        let said = String::from_utf8(o.stderr).unwrap();
        has(&said, &["see: fem explain "]);
        all += &format!("==== {what}\n{said}\n");
    }
    std::fs::write(dir.path().join("p.toml"), "schema = \"fem.problem/1.0\"\n").unwrap();
    all += "==== an empty file\n";
    all += &fails(dir.path(), &["check", "p.toml"]);
    snapshot("messages.txt", &all);
}

/// The words of the warnings. A new one needs a case here, or its name in
/// `ELSEWHERE` with the test that sees it.
#[test]
fn every_warning_has_its_words() {
    const ELSEWHERE: [(&str, &str); 23] = [
        ("adapt.first_guess", "review.rs"),
        ("bc.shared", "review.rs"),
        ("checkpoint.never_due", "review.rs"),
        ("form.compiler_fallback", "pipeline.rs"),
        ("form.finite_difference", "correctness.rs"),
        ("host.fallback", "correctness.rs"),
        ("host.lease_leak", "fem-host host.rs"),
        ("host.module_warning", "correctness.rs"),
        ("host.nesting_deep", "fem-host host.rs"),
        ("host.reload_lost", "sdk/python test_kernel.py"),
        ("linalg.loose", "review.rs"),
        ("memory.high", "behaviour.rs"),
        ("nonlinear.round_off", "behaviour.rs"),
        ("plan.unused_table", "review.rs"),
        ("registry.hash_changed", "tooling.rs"),
        ("registry.suite_outdated", "fem-host registry.rs"),
        ("schema.deprecated", "tooling.rs"),
        ("schema.newer_minor", "tooling.rs"),
        ("step.suspect", "review.rs"),
        ("store.high_usage", "fem-store tests.rs"),
        ("store.state_not_saved", "sdk/python test_kernel.py"),
        ("time.coarse_dt", "coldtest.rs"),
        ("units.field_scaled", "coldtest.rs"),
    ];
    let form = "[capabilities]\nterms = [\"dt\", \"linear\"]\n[[storage]]\nname = \"s\"\nkind = \"qp_state\"\nunits = \"1\"\n";
    let p = Project::new().module("test.solver", "linalg", "").module(
        "test.poisson",
        "formulation",
        form,
    );
    let e6 = example("E06_heat/problem.toml");
    let e6 = with(
        &e6[..e6.find("[expect").unwrap()],
        "degree = 4",
        "degree = 1",
    );
    let own = "use = \"test.solver@^0.1\"\nparams = { seed = 1 }";
    let units = "nondimensional\"\ncheck = \"warn";
    let eigen = "\n[linalg.eigen]\nuse = \"fem.ref.eigen@^1\"\nparams = { rtol = 1e-6 }\n";
    let form = e6.lines().find(|l| l.starts_with("weak_form")).unwrap();
    let fails =
        "use = \"test.solver@^0.1\"\nparams = { nan = true }\nfallback = \"fem.ref.direct@^1\"";
    let off = with(&e6, "every = 0.025", "at = [0.0126]");
    let off = with(&off, "order = 1", "order = 1, output = \"grid\"");
    let adapt =
        "\n[[postprocessor]]\nuse = \"fem.ref.zz@^1\"\n[adapt]\nlevels = 2\ntolerance = 1e-9\n";
    let cases = [
        (
            "check",
            with(
                POISSON,
                "[[bc]]\nfield = \"u\"\non = \"left\"\nvalue = 0\n",
                "",
            ),
        ),
        ("check", with(POISSON, "use = \"fem.ref.direct@^1\"", own)),
        ("check", format!("{POISSON}{eigen}")),
        (
            "check",
            with(
                &with(POISSON, "nondimensional", units),
                "value = 0",
                "value = \"1 s\"",
            ),
        ),
        ("check", with(&e6, "[time]", "rate = 0\n\n[time]")),
        ("check", with(&e6, form, "use = \"test.poisson@^0.1\"")),
        ("check", format!("{POISSON}\n[nonlinear]\nrtol = 1e-6\n")),
        (
            "check",
            with(&e6, "[time]", "[coefficients]\nq = 1\n[time]"),
        ),
        ("run", with(POISSON, "\"inner(", "\"-inner(")),
        ("run", off),
        ("run", with(POISSON, "use = \"fem.ref.direct@^1\"", fails)),
        ("run", format!("{POISSON}{adapt}")),
    ];
    let mut all = String::new();
    for (what, problem) in cases {
        std::fs::write(p.path().join("p.toml"), problem).unwrap();
        let o = fem(p.path(), &[what, "p.toml", "--dev"]);
        let said = String::from_utf8(o.stderr).unwrap();
        assert_eq!(o.status.code(), Some(0), "{said}");
        all += &format!("{said}\n");
    }
    // The run gone on from has lost its outputs.
    let kept = format!("{e6}\n[checkpoint]\nevery = {{ every_steps = 2 }}\n");
    std::fs::write(p.path().join("p.toml"), kept).unwrap();
    ok(p.path(), &["run", "p.toml", "--out", "kept"]);
    std::fs::remove_file(p.path().join("runs/kept/results.h5")).unwrap();
    let o = fem(p.path(), &["run", "p.toml", "--resume", "kept"]);
    all += &String::from_utf8(o.stderr).unwrap();
    for dir in [p.path().canonicalize().unwrap(), p.path().into()] {
        all = all.replace(dir.to_str().unwrap(), "<project>");
    }
    snapshot("warnings.txt", &all);
    for w in all.split("warning[").skip(1) {
        let own = w.split("\n\n").next().unwrap();
        assert!(own.contains(" = help: "), "no way out in\n{own}");
    }
    let list = ok(p.path(), &["explain"]);
    for l in list.lines() {
        let mut w = l.split_whitespace();
        let (Some(code), Some("warning")) = (w.next(), w.next()) else {
            continue;
        };
        let here = all.contains(&format!("warning[{code}]"));
        let there = ELSEWHERE.iter().any(|(c, _)| *c == code);
        assert!(
            here != there,
            "{code}: in the snapshot {here}, elsewhere {there}"
        );
    }
}

#[test]
fn twenty_errors_unless_asked_for_all() {
    let dir = tempfile::tempdir().unwrap();
    let bc = "[[bc]]\nfield = \"w\"\non = \"left\"\nvalue = 0\n";
    let p = with(
        POISSON,
        "[linalg.default]",
        &format!("{}[linalg.default]", bc.repeat(25)),
    );
    std::fs::write(dir.path().join("p.toml"), p).unwrap();
    let few = fails(dir.path(), &["check", "p.toml"]);
    assert_eq!(few.matches("error[").count(), 20, "{few}");
    has(&few, &["5 more (fem check --all)", "25 errors, 0 warnings"]);
    let all = fails(dir.path(), &["check", "p.toml", "--all"]);
    assert_eq!(all.matches("error[").count(), 25, "{all}");
    assert!(!all.contains("more (fem"), "{all}");
}

/// Colours only where they are asked for or a person looks on, and nothing
/// but them differs.
#[test]
fn colours_are_for_terminals() {
    let dir = tempfile::tempdir().unwrap();
    let wrong = with(POISSON, "\"left\"", "\"lfet\"");
    std::fs::write(dir.path().join("p.toml"), wrong).unwrap();
    let said = |more: &[&str]| {
        let o = fem(dir.path(), &[&["check", "p.toml"], more].concat());
        assert_eq!(o.status.code(), Some(1), "{}", text(&o));
        String::from_utf8(o.stderr).unwrap()
    };
    let plain = said(&[]);
    assert!(!plain.contains('\u{1b}'), "{plain:?}");
    assert_eq!(plain, said(&["--color", "never"]));
    let color = said(&["--color", "always"]);
    has(
        &color,
        &[
            "\u{1b}[1;31merror[plan.unknown_tag]\u{1b}[0m",
            "\u{1b}[1;31m1 error, 0 warnings.\u{1b}[0m",
        ],
    );
    let mut parts = color.split("\u{1b}[");
    let first = parts.next().unwrap().to_string();
    let bare = parts.fold(first, |s, p| s + p.split_once('m').unwrap().1);
    assert_eq!(bare, plain);
    let json = said(&["--color", "always", "--log", "json"]);
    assert!(!json.contains('\u{1b}'), "{json:?}");
}

/// The end of a run: values, solver, counts, and the folder on the last line.
#[test]
fn a_run_ends_with_its_key_numbers() {
    let p = Project::new();
    let probe = "[[postprocessor]]\nuse = \"fem.ref.probe@^1\"\nparams = { points = [[1, 0.5]] }\n\
                 [expect]\n\"probe.u[0]\" = { value = 0.5, atol = 1e-9 }\n";
    std::fs::write(p.path().join("p.toml"), format!("{POISSON}{probe}")).unwrap();
    let said = ok(p.path(), &["run", "p.toml", "--out", "a"]);
    let mut lines = said.lines();
    assert_eq!(lines.next(), Some("left: 4 facets, length 1"));
    let lines: Vec<&str> = lines.collect();
    assert_eq!(
        lines[0],
        "expect pass probe.u[0]: 0.500000 (expected 0.5 within 1.00e-9)"
    );
    assert_eq!(lines[1], "probe.u[0] = 0.500000");
    has(
        lines[2],
        &["solver default: fem.ref.direct@", "Cholesky", "1 solve"],
    );
    assert_eq!(lines[3], "linear: 1 solve");
    assert_eq!(lines[4], "size: 16 cells, 25 unknowns");
    assert_eq!(lines[5], "errors 0, warnings 0");
    assert!(lines[6].starts_with("run ok: "), "{said}");
    let whole = p.path().join("runs/a");
    assert!(
        lines[6].ends_with(&format!(": {}", whole.display())),
        "{said}"
    );
    assert_eq!(lines.len(), 7);

    let quiet = ok(p.path(), &["run", "p.toml", "--out", "b", "-q"]);
    assert!(!quiet.contains("solver"), "{quiet}");
    let line = ok(p.path(), &["run", "p.toml", "--out", "c", "--log", "json"]);
    let v: Value = serde_json::from_str(line.trim()).unwrap();
    assert_eq!(
        (&v["errors"], &v["warnings"]),
        (&0.into(), &serde_json::json!({}))
    );
}

/// Warnings of one kind are shown once, with their number.
#[test]
fn warnings_are_grouped() {
    let p = Project::new();
    let e6 = example("E06_heat/problem.toml");
    let e6 = &e6[..e6.find("[expect").unwrap()];
    let off = with(e6, "every = 0.025", "at = [0.0126, 0.0276, 0.0426]");
    // Its steps do not end on these times.
    let off = with(&off, "order = 1", "order = 1, output = \"grid\"");
    std::fs::write(p.path().join("p.toml"), off).unwrap();
    let o = fem(p.path(), &["run", "p.toml"]);
    let said = text(&o);
    assert!(o.status.success(), "{said}");
    has(
        &said,
        &[
            "warning[output.snapped] x3: ",
            "see: fem explain output.snapped",
            "output.snapped x3",
        ],
    );
    assert_eq!(said.matches("warning[output.snapped]").count(), 1, "{said}");
    let quiet = text(&fem(p.path(), &["run", "p.toml", "-q"]));
    assert!(!quiet.contains("warning["), "{quiet}");
    let json =
        String::from_utf8(fem(p.path(), &["run", "p.toml", "--log", "json"]).stderr).unwrap();
    assert_eq!(json.matches("output.snapped").count(), 3, "{json}");
}

/// The error of a module: which module, what led to it, the words of its
/// own `[[error]]`, and the code to look up.
#[test]
fn an_error_of_a_module_brings_its_own_words() {
    let own = "[[error]]\ncode = \"test.solver.tired\"\ncategory = \"numerical\"\n\
               meaning = \"The solver gave up\"\ncauses = [\"Too many zeros\"]\n\
               fix = \"Give it a rest\"\nexample = \"[linalg.default]\"\n";
    let p = Project::new().module("test.solver", "linalg", own);
    let slot = "use = \"test.solver@^0.1\"\nparams = { fail_with = \"test.solver.tired\" }";
    let bad = with(POISSON, "use = \"fem.ref.direct@^1\"", slot);
    std::fs::write(p.path().join("p.toml"), &bad).unwrap();
    let o = fem(p.path(), &["run", "p.toml", "--dev"]);
    assert_eq!(o.status.code(), Some(3), "{}", text(&o));
    has(
        &text(&o),
        &[
            "test.solver",
            "as asked",
            "help: Give it a rest",
            "see: fem explain test.solver.tired",
            "errors 1, warnings ",
        ],
    );
    let said = ok(p.path(), &["explain", "test.solver.tired"]);
    has(
        &said,
        &[
            "test.solver@0.1.0",
            "The solver gave up",
            "- Too many zeros",
            "Give it a rest",
        ],
    );
    let shown = ok(p.path(), &["modules", "show", "test.solver"]);
    has(&shown, &["errors of its own", "test.solver.tired"]);
}

#[test]
fn explain() {
    let dir = tempfile::tempdir().unwrap();
    let said = ok(dir.path(), &["explain", "schema.unknown_key"]);
    has(
        &said,
        &[
            "schema.unknown_key (error, invalid_params)",
            "how to fix it",
            "before",
            "after",
        ],
    );
    let v: Value = serde_json::from_str(&ok(
        dir.path(),
        &["explain", "output.snapped", "--log", "json"],
    ))
    .unwrap();
    assert_eq!(v["level"], "warning");
    let list = ok(dir.path(), &["explain"]);
    for e in fem_ids::ERRORS.iter().chain(fem_ids::WARNINGS) {
        assert!(list.contains(e.code.as_str()), "{} is not listed", e.code);
        ok(dir.path(), &["explain", e.code.as_str()]);
        if fem_ids::ERRORS.len() > 200 {
            break;
        }
    }
    has(
        &fails(dir.path(), &["explain", "plan.modul"]),
        &["there is no code plan.modul"],
    );
}

#[test]
fn keys_and_modules() {
    let dir = tempfile::tempdir().unwrap();
    let go = |args: &[&str]| ok(dir.path(), args);
    has(&go(&["keys"]), &["[[bc]]", "[time]", "schema"]);
    has(
        &go(&["keys", "time"]),
        &["value", "default", "max_rejects  integer >= 0  10 "],
    );
    has(
        &go(&["keys", "[fields.space]"]),
        &["[fields.<name>.space]", "degree"],
    );
    // No problem file: every mesher, with what it needs (D-150).
    has(
        &go(&["keys", "geometry"]),
        &[
            "Installed modules that fit",
            "fem.ref.box_mesher",
            "needs: shape",
            "fem.ref.gmsh",
            "--use fem.ref.box_mesher",
        ],
    );
    has(
        &go(&["keys", "geometry", "--use", "fem.ref.box_mesher"]),
        &[
            "chosen by --use",
            "shape = \"square\"   # TODO",
            "# size = ",
        ],
    );
    let listed = go(&["modules", "show"]);
    has(&listed, &["fem.ref.box_mesher", "`fem modules show <ID>`"]);
    has(
        &fails(dir.path(), &["keys", "tme"]),
        &["did you mean `time`?"],
    );

    let all = go(&["modules", "list", "--type", "mesher"]);
    assert_eq!(all.lines().count(), 2, "{all}");
    has(&all, &["fem.ref.box_mesher", "Meshes squares"]);
    has(
        &fails(dir.path(), &["modules", "list", "--type", "meshr"]),
        &["did you mean mesher?"],
    );
    has(
        &fails(dir.path(), &["modules", "show", "box_meshr"]),
        &["did you mean fem.ref.box_mesher?"],
    );
    snapshot(
        "box_mesher.txt",
        &go(&["modules", "show", "fem.ref.box_mesher"]),
    );
}

/// The `default` of a key is a value it can have, and only there: the text
/// about the key does not say it again.
#[test]
fn defaults_fit_their_keys() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/problem/1.0.json");
    let schema: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let mut found = 0;
    let tables = schema["$defs"].as_object().unwrap();
    for (name, table) in tables.iter().chain([(&"the file".to_string(), &schema)]) {
        for (k, key) in table["properties"].as_object().into_iter().flatten() {
            let Some(d) = key.get("default") else {
                continue;
            };
            found += 1;
            let mut alone = key.clone();
            alone["$defs"] = schema["$defs"].clone();
            let wrong = fem_schema::check_value(&alone, d, "").unwrap();
            assert!(wrong.is_empty(), "{name}.{k}: {wrong:?}");
            let text = key["description"].as_str().unwrap_or_default();
            assert!(!text.contains("default"), "{name}.{k}: {text}");
        }
    }
    assert!(found > 35, "{found} defaults");
}

/// The tables of the example of every reference module are ones that `fem
/// check` takes.
#[test]
fn the_examples_of_modules_are_right() {
    let dir = tempfile::tempdir().unwrap();
    ok(dir.path(), &["schema", "--project"]);
    let schema = project_schema(dir.path());
    let all = ok(dir.path(), &["modules", "list"]);
    assert!(all.lines().count() >= 12, "{all}");
    for id in all.lines().map(|l| l.split('@').next().unwrap()) {
        let v: Value =
            serde_json::from_str(&ok(dir.path(), &["modules", "show", id, "--log", "json"]))
                .unwrap();
        let text = format!(
            "schema = \"fem.problem/1.0\"\n{}",
            v["example"].as_str().unwrap()
        );
        let doc: Value = toml::from_str(&text).unwrap_or_else(|e| panic!("{id}: {e}\n{text}"));
        let wrong = fem_schema::check_value(&schema, &doc, "").unwrap();
        assert!(wrong.is_empty(), "{id}: {wrong:?}\n{text}");
    }
}

fn project_schema(dir: &Path) -> Value {
    let p = dir.join(".fem/problem.schema.json");
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

/// The schema for editors takes every example, and knows the params and the
/// geometry of the module in use.
#[test]
fn the_schema_of_a_project() {
    let dir = tempfile::tempdir().unwrap();
    ok(dir.path(), &["schema", "--project"]);
    let schema = project_schema(dir.path());
    let wrong = |text: &str| {
        let doc: Value = toml::from_str(text).unwrap();
        fem_schema::check_value(&schema, &doc, "").unwrap()
    };
    let mut seen = 0;
    for e in std::fs::read_dir(support::root().join("examples")).unwrap() {
        let e = e.unwrap().path();
        for f in std::fs::read_dir(&e).into_iter().flatten().flatten() {
            let f: PathBuf = f.path();
            if f.extension().is_some_and(|x| x == "toml") {
                let text = std::fs::read_to_string(&f).unwrap();
                // A file with an `include` is not whole by itself.
                if text.contains("include = ") {
                    continue;
                }
                let w = wrong(&text);
                assert!(w.is_empty(), "{}: {w:?}", f.display());
                seen += 1;
            }
        }
    }
    assert!(seen > 15, "only {seen} files");
    assert!(wrong(POISSON).is_empty());
    for (old, new) in [
        ("cells = 4", "cels = 4"),
        ("\"square\"", "\"sqare\""),
        ("^1\"\n", "^1\"\nparams = { method = \"chol\" }\n"),
    ] {
        let last = POISSON.rfind(old).unwrap();
        let text = format!(
            "{}{}",
            &POISSON[..last],
            POISSON[last..].replacen(old, new, 1)
        );
        assert!(!wrong(&text).is_empty(), "{new} passes");
    }
}

/// Every starting point is a problem that runs, with its TODO marks, and
/// that the schema for editors takes.
#[test]
fn new_problems_run_as_they_are() {
    let p = Project::new();
    for kind in ["static", "transient", "eigen", "nonlinear", "mixed"] {
        for (dim, components) in [("2", "1"), ("2", "2"), ("3", "1"), ("3", "3"), ("2", "4")] {
            if kind == "mixed" && components != "1" {
                continue;
            }
            let name = format!("{kind}{dim}{components}");
            let args = ["new", "problem", &name, "--kind", kind, "--dim", dim];
            let args = [&args[..], &["--components", components]].concat();
            has(&ok(p.path(), &args), &["next: fem check "]);
            let file = p.path().join(&name).join("problem.toml");
            let text = std::fs::read_to_string(&file).unwrap();
            assert!(
                text.starts_with("#:schema ./.fem/problem.schema.json\n"),
                "{text}"
            );
            assert!(text.matches("TODO").count() > 4, "{text}");
            let doc: Value = toml::from_str(&text).unwrap();
            let schema = project_schema(&p.path().join(&name));
            let wrong = fem_schema::check_value(&schema, &doc, "").unwrap();
            assert!(wrong.is_empty(), "{name}: {wrong:?}");
            let said = ok(p.path(), &["run", file.to_str().unwrap()]);
            has(&said, &["errors 0, warnings 0", "run ok"]);
        }
    }
    let again = ["new", "problem", "static21", "--kind", "static"];
    has(&fails(p.path(), &again), &["is already there"]);
}

#[test]
fn new_problem_from_an_example_or_not_at_all() {
    let dir = tempfile::tempdir().unwrap();
    ok(dir.path(), &["new", "problem", "a", "--from", "E3"]);
    for f in ["problem.toml", "nearly_incompressible.toml", "cook.msh"] {
        assert!(dir.path().join("a").join(f).is_file(), "{f}");
    }
    has(
        &ok(dir.path(), &["run", "a/problem.toml"]),
        &["expect pass"],
    );
    let no = ["new", "problem", "b", "--from", "E99"];
    has(&fails(dir.path(), &no), &["E03_cooks_membrane"]);
    // Not in a terminal: nothing to ask.
    has(
        &fails(dir.path(), &["new", "problem", "b"]),
        &["--kind", "--from"],
    );
    let no = ["new", "problem", "b", "--kind", "static", "--dim", "4"];
    has(&fails(dir.path(), &no), &["--dim is 2 or 3"]);
    assert!(!dir.path().join("b").exists());
}

#[test]
fn doctor() {
    let p = Project::new();
    let said = ok(p.path(), &["doctor"]);
    has(
        &said,
        &[
            "ok        modules     14 installed",
            "HDF5",
            "Python SDK",
            "C++ SDK",
            "ParaView",
        ],
    );
    has(&said, &["ready to run problems"]);
    // One bad module does not hide the others.
    let bad = p.path().join("modules/bad");
    std::fs::create_dir_all(&bad).unwrap();
    std::fs::write(bad.join("fem-module.toml"), "manifest_version = 1\n").unwrap();
    let said = fails(p.path(), &["doctor"]);
    has(
        &said,
        &[
            "BAD       modules",
            "14 installed",
            "problems cannot run yet",
        ],
    );

    let o = Command::new(env!("CARGO_BIN_EXE_fem"))
        .env("FEM_BUILTIN_MODULES", p.path().join("none"))
        .env("HOME", p.path())
        .current_dir(std::env::temp_dir())
        .args(["doctor", "--project", "/nowhere"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(1));
    has(&text(&o), &["cargo xtask modules --release"]);
}

/// The defaults of the params are `default` fields in the manifests, where
/// `fem modules show` and editors find them, not words in a description.
#[test]
fn the_defaults_of_params_are_fields() {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p
                .file_name()
                .is_some_and(|n| n == "fem-module.toml" || n == "manifest.toml")
            {
                out.push(p);
            }
        }
    }
    fn look(at: &str, v: &toml::Value, wrong: &mut Vec<String>) {
        let Some(t) = v.as_table() else { return };
        let said = t.get("description").and_then(toml::Value::as_str);
        if said.is_some_and(|d| d.contains("default")) && !t.contains_key("default") {
            wrong.push(at.to_string());
        }
        for (k, v) in t {
            look(&format!("{at}.{k}"), v, wrong);
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut files = Vec::new();
    walk(&root.join("modules"), &mut files);
    walk(&root.join("sdk"), &mut files);
    assert!(files.len() > 20, "{}", files.len());
    let mut wrong = Vec::new();
    for f in &files {
        let t = std::fs::read_to_string(f).unwrap();
        // Templates have marks in place of whole tables.
        let t: String = t
            .lines()
            .filter(|l| !l.starts_with('@'))
            .map(|l| format!("{l}\n"))
            .collect();
        let t: toml::Value = toml::from_str(&t).unwrap_or_else(|e| panic!("{f:?}: {e}"));
        let name = f.strip_prefix(&root).unwrap().display().to_string();
        look(&name, &t, &mut wrong);
    }
    // These depend on another param, so no single value is right; and the
    // word has another meaning in what a module says of itself.
    let known = [".cell", ".size", ".origin", ".module", ".max_subspace"];
    wrong.retain(|w| !known.iter().any(|k| w.ends_with(k)));
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `fem new` alone shows both of its forms, not only the module one.
#[test]
fn bare_new_shows_both_forms() {
    let dir = tempfile::tempdir().unwrap();
    let o = fem(dir.path(), &["new"]);
    assert_eq!(o.status.code(), Some(2));
    has(
        &text(&o),
        &[
            "fem new problem [OPTIONS] <DIR>",
            "--lang <LANG> <TYPE> <ID>",
            "problem",
        ],
    );
    let o = fem(dir.path(), &["new", "--lang", "python"]);
    has(&text(&o), &["fem new problem [OPTIONS] <DIR>"]);
}

/// Commands on a run take the newest one when none is named, and say so
/// when there is none.
#[test]
fn run_folder_defaults_to_the_newest() {
    let dir = tempfile::tempdir().unwrap();
    for cmd in ["report", "diagnose", "view", "replay"] {
        has(
            &fails(dir.path(), &[cmd]),
            &["no run in ./runs", "name the run folder"],
        );
    }
    for (name, age) in [("old", 2), ("new", 1)] {
        let run = dir.path().join("runs").join(name);
        std::fs::create_dir_all(&run).unwrap();
        std::fs::write(run.join("run.json"), "{}").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20 * age));
    }
    // Both are broken runs; the message names the one that was taken.
    let said = text(&fem(dir.path(), &["report"]));
    assert!(said.contains("new") && !said.contains("runs/old"), "{said}");
}

/// `fem keys` in a folder with a problem file follows each table to the
/// module that the file chooses, and says where the file stands (D-150).
#[test]
fn keys_follow_the_problem_file() {
    let dir = tempfile::tempdir().unwrap();
    let go = |args: &[&str]| ok(dir.path(), args);
    go(&["new", "problem", "p", "--kind", "static"]);
    let file = dir.path().join("p/problem.toml");
    let file = file.to_str().unwrap();
    let geometry = go(&["keys", "geometry", "--problem", file]);
    has(
        &geometry,
        &[
            "fem.ref.box_mesher",
            "chosen by",
            "shape   = \"square\"",
            "to start from",
        ],
    );
    let mesher = go(&["keys", "mesher", "--problem", file]);
    has(
        &mesher,
        &[
            "[mesher] params",
            "cells  = ",
            "order  not set: 1 by default",
            "use = \"fem.ref.box_mesher@^1\"",
        ],
    );
    // The one named [linalg.<name>] of the file.
    has(
        &go(&["keys", "linalg", "--problem", file]),
        &[
            "[linalg.default] params",
            "fem.ref.direct",
            "method  not set",
        ],
    );
    // problem.toml in the current folder counts without --problem.
    let here = ok(&dir.path().join("p"), &["keys", "geometry"]);
    has(&here, &["chosen by problem.toml"]);
    has(
        &fails(dir.path(), &["keys", "geomentry"]),
        &["plan.unknown_table_key", "did you mean `geometry`?"],
    );
}

/// `fem keys` reads what `fem check` would: the included files and `--set`
/// (D-154).
#[test]
fn keys_read_the_file_as_check_does() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("p");
    std::fs::create_dir(&p).unwrap();
    let mesher = "[mesher]\nuse = \"fem.ref.box_mesher@^1\"\nparams = { cells = 4 }\n";
    std::fs::write(p.join("mesh.toml"), mesher).unwrap();
    let main = format!("include = [\"mesh.toml\"]\n{}", with(POISSON, mesher, ""));
    std::fs::write(p.join("problem.toml"), main).unwrap();
    let said = ok(&p, &["keys", "geometry"]);
    has(
        &said,
        &["fem.ref.box_mesher", "chosen by problem.toml", "shape   = "],
    );
    let said = ok(&p, &["keys", "mesher", "--set", "mesher.params.order=2"]);
    has(&said, &["cells  = 4", "order  = 2"]);
    // The only one below is taken, and named.
    let o = fem(dir.path(), &["keys", "mesher"]);
    let said = text(&o);
    has(
        &said,
        &[
            "reading p/problem.toml, the only problem file",
            "cells  = 4",
        ],
    );
    // Two of them: not a guess.
    std::fs::create_dir(dir.path().join("q")).unwrap();
    std::fs::write(dir.path().join("q/problem.toml"), POISSON).unwrap();
    let said = ok(dir.path(), &["keys", "mesher"]);
    let looked = "there is no ./problem.toml, but 2 below (p/problem.toml, q/problem.toml)";
    has(
        &said,
        &[
            looked,
            "--problem names a file",
            "Installed modules that fit",
        ],
    );
    has(
        &fails(
            dir.path(),
            &["keys", "mesher", "--set", "mesher.params.order=2"],
        ),
        &[looked, "--problem <FILE>"],
    );
    // A file that is not TOML gets the words of `fem check`.
    std::fs::write(p.join("problem.toml"), "[mesher\n").unwrap();
    has(
        &fails(&p, &["keys", "mesher"]),
        &["error[schema.syntax]", "problem.toml:1"],
    );
}

/// Without its table a slot shows the modules that take what the file has,
/// their choices, and a table to paste (D-154).
#[test]
fn a_missing_table_comes_ready_to_paste() {
    let dir = tempfile::tempdir().unwrap();
    let mesher = "[mesher]\nuse = \"fem.ref.box_mesher@^1\"\nparams = { cells = 4 }\n";
    let none = with(POISSON, mesher, "");
    std::fs::write(dir.path().join("problem.toml"), &none).unwrap();
    let table = [
        "[mesher]",
        "use = \"fem.ref.box_mesher@^1\"",
        "params = { cells = 1 }   # TODO",
    ];
    let said = fails(dir.path(), &["check", "problem.toml"]);
    has(&said, &table);
    has(
        &said,
        &[
            "your [geometry] (shape): fem.ref.box_mesher",
            "cell: tri | quad | tet | hex",
        ],
    );
    let said = ok(dir.path(), &["keys", "mesher"]);
    has(&said, &table);
    has(
        &said,
        &[
            "takes what [geometry] has: shape",
            "cell: tri | quad | tet | hex",
            "needs: cells",
        ],
    );
    // Files are for the other one.
    let files = with(&none, "shape = \"square\"", "files = [\"a.msh\"]");
    std::fs::write(dir.path().join("problem.toml"), files).unwrap();
    let said = ok(dir.path(), &["keys", "geometry"]);
    let gmsh = said.find("fem.ref.gmsh").expect("gmsh");
    assert!(
        gmsh < said.find("fem.ref.box_mesher").expect("the other"),
        "{said}"
    );
}

/// Slips that a message can put right (D-154).
#[test]
fn slips_are_named() {
    let dir = tempfile::tempdir().unwrap();
    let said = |problem: &str| {
        std::fs::write(dir.path().join("p.toml"), problem).unwrap();
        fails(dir.path(), &["check", "p.toml"])
    };
    // A param next to `use`.
    let flat = said(&with(POISSON, "params = { cells = 4 }", "cells = 4"));
    has(
        &flat,
        &[
            "did you mean `params.cells`?",
            "`cells` is a param of fem.ref.box_mesher",
        ],
    );
    // Nothing ran, so there is no folder to name.
    assert!(!flat.contains("plan_failed"), "{flat}");
    assert!(flat.trim_end().ends_with("0 warnings."), "{flat}");
    // Quotes in quotes.
    let form = POISSON
        .lines()
        .find(|l| l.starts_with("weak_form"))
        .unwrap();
    let quoted = said(&with(POISSON, form, "weak_form = \"a(\"u\") = 0\""));
    has(&quoted, &["error[schema.syntax]", "write `\\\"`", "'...'"]);
    let open = said(&with(POISSON, form, "weak_form = \"a = 0"));
    assert!(!open.contains("'...'"), "{open}");
    has(
        &ok(dir.path(), &["explain", "schema.syntax"]),
        &["single quotes"],
    );
}

/// `fem view --warp` hands ParaView a script that moves the shape (D-154).
#[test]
fn view_shows_the_deformed_shape() {
    let dir = tempfile::tempdir().unwrap();
    let e3 = example("E03_cooks_membrane/problem.toml");
    let mesh = support::root().join("examples/E03_cooks_membrane/cook.msh");
    let e3 = with(
        &e3[..e3.find("[expect").unwrap()],
        "cook.msh",
        mesh.to_str().unwrap(),
    );
    std::fs::write(dir.path().join("p.toml"), e3).unwrap();
    ok(dir.path(), &["run", "p.toml", "--out", "r"]);
    let view = |args: &[&str]| {
        let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_fem"));
        c.env("FEM_PARAVIEW", "echo").current_dir(dir.path());
        c.args([&["view", "runs/r"], args].concat())
            .output()
            .unwrap()
    };
    let o = view(&["--warp", "u", "--scale", "2.5"]);
    assert!(o.status.success(), "{}", text(&o));
    let script = std::fs::read_to_string(dir.path().join("runs/r/warp.py")).unwrap();
    has(
        &script,
        &[
            "solution_000000.vtkhdf",
            "[\"POINTS\", \"u\"]",
            "ScaleFactor = 2.5",
        ],
    );
    let o = view(&["--warp", "w"]);
    assert_eq!(o.status.code(), Some(1));
    has(&text(&o), &["w is not in the output of this run", "u"]);
}

/// A Newton iteration that came down to round-off in one step was done
/// (D-152).
#[test]
fn diagnose_names_round_off_first() {
    let dir = tempfile::tempdir().unwrap();
    let run = dir.path().join("r");
    std::fs::create_dir(&run).unwrap();
    let error = |residuals: &str| {
        format!(
            r#"{{"status": "solver_failed", "exit_code": 2, "steps": 0, "outputs": [], "warnings": [],
            "errors": [{{"code": "nonlinear.max_iterations", "message": "no", "details": {{"residuals": {residuals}}}}}]}}"#
        )
    };
    std::fs::write(run.join("plan.json"), r#"{"forms": {"linear": true}}"#).unwrap();
    std::fs::write(run.join("run.json"), error("[2.0, 3e-9, 2.8e-9, 3.1e-9]")).unwrap();
    let said = ok(dir.path(), &["diagnose", "r"]);
    let causes = said.split("usual causes\n").nth(1).expect("causes");
    assert!(
        causes.starts_with("  - It converged to round-off"),
        "{said}"
    );
    has(
        &said,
        &[
            "this problem is linear",
            "1. ask for less: [nonlinear] rtol",
        ],
    );
    std::fs::write(run.join("run.json"), error("[2.0, 0.3, 0.29, 0.31]")).unwrap();
    let said = ok(dir.path(), &["diagnose", "r"]);
    assert!(!said.contains("round-off"), "{said}");
}

/// Numbers of decisions, such as those of the design log, are of no use to a
/// user, who cannot look them up: no text of the programs has one.
#[test]
fn no_message_names_a_decision() {
    let digits = |t: &str| t.len() >= 3 && t.bytes().take(3).all(|b| b.is_ascii_digit());
    let named = |line: &str| line.split("D-").skip(1).any(digits);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut dirs = vec![root.join("crates"), root.join("modules")];
    let mut wrong = Vec::new();
    let mut seen = 0;
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let (p, name) = (e.path(), e.file_name().to_string_lossy().to_string());
            if p.is_dir() {
                if !["tests", "generated", "target"].contains(&name.as_str()) {
                    dirs.push(p);
                }
                continue;
            }
            // The catalog says where a code comes from; nothing prints that.
            if !name.ends_with(".rs") || name == "tests.rs" || name.starts_with("gen_") {
                continue;
            }
            seen += 1;
            let text = std::fs::read_to_string(&p).unwrap();
            for (n, line) in text.lines().enumerate() {
                // Comments may: they are for those who work on the kernel.
                let code = line.split("//").next().unwrap_or_default();
                if named(code) {
                    wrong.push(format!("{}:{}: {}", p.display(), n + 1, line.trim()));
                }
            }
        }
    }
    assert!(seen > 100, "{seen}");
    assert!(wrong.is_empty(), "{wrong:#?}");
    // What comes from the schemas is stripped when it is shown.
    let dir = tempfile::tempdir().unwrap();
    for args in [
        &["keys"][..],
        &["keys", "bc"],
        &["keys", "hooks"],
        &["explain", "plan.bad_value"],
    ] {
        let said = ok(dir.path(), args);
        assert!(!said.lines().any(named), "{args:?}:\n{said}");
    }
}
