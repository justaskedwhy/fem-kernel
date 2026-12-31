//! `fem conform` through the command line: the reference modules pass, and
//! only a module with a passing record runs outside development mode.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Mutex;

use serde_json::Value;

mod support;
use support::{copy_dir, modules, root, text};

fn fem(dir: &Path, args: &[&str]) -> Output {
    fem_of(&dir.join("home"), dir, args)
}

/// `fem` of somebody with this home folder.
fn fem_of(home: &Path, dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fem"))
        .current_dir(dir)
        .env("HOME", home)
        .env("FEM_BUILTIN_MODULES", modules())
        .args(args)
        .output()
        .expect("fem runs")
}

fn code(o: &Output, code: i32) {
    assert_eq!(o.status.code(), Some(code), "{}", text(o));
}

#[test]
fn every_reference_module_passes_strict() {
    let mut all: Vec<PathBuf> = std::fs::read_dir(modules())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.join(fem_host::MANIFEST_FILE).is_file())
        .collect();
    assert_eq!(all.len(), 14);
    all.sort();
    let (left, failed) = (Mutex::new(all), Mutex::new(String::new()));
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let project = tempfile::tempdir().unwrap();
                loop {
                    let Some(m) = left.lock().unwrap().pop() else {
                        break;
                    };
                    let m = m.to_str().unwrap();
                    let o = fem(project.path(), &["conform", m, "--level", "strict"]);
                    if !o.status.success() {
                        *failed.lock().unwrap() += &text(&o);
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().unwrap();
    assert!(failed.is_empty(), "{failed}");
}

/// The reference module `name` under the id of somebody else, `mylab.a.<name>`.
fn third_party(parent: &Path, name: &str, more: &str) -> PathBuf {
    let (old, id) = (format!("fem.ref.{name}"), format!("mylab.a.{name}"));
    let dir = parent.join(&id);
    copy_dir(&modules().join(name), &dir);
    // The library answers with its id too, so the new one is as long as the old one.
    let old = old.as_bytes();
    assert_eq!(old.len(), id.len());
    for f in std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()) {
        if !f.is_file() {
            continue;
        }
        let mut bytes = std::fs::read(&f).unwrap();
        let mut at = 0;
        while let Some(i) = bytes[at..].windows(old.len()).position(|w| w == old) {
            at += i + old.len();
            bytes[at - old.len()..at].copy_from_slice(id.as_bytes());
        }
        if f.ends_with(fem_host::MANIFEST_FILE) {
            bytes.extend(more.as_bytes());
        }
        std::fs::write(&f, bytes).unwrap();
    }
    dir
}

/// Example E1 in the project, with that solver.
fn run_e1(project: &Path, args: &[&str]) -> Output {
    let e1 = root().join("examples/E01_poisson/problem.toml");
    std::fs::copy(e1, project.join("problem.toml")).unwrap();
    let mut all = vec!["run", "problem.toml"];
    all.extend(["--set", "linalg.default.use=mylab.a.direct@^1"]);
    all.extend(args);
    fem(project, &all)
}

fn lock(project: &Path) -> Value {
    let text = std::fs::read_to_string(project.join("modules.lock")).unwrap();
    let all: Value = toml::from_str(&text).unwrap();
    let find = |v: &Value| {
        let list = v["module"].as_array().or(v["modules"].as_array())?;
        list.iter().find(|m| m["id"] == "mylab.a.direct").cloned()
    };
    find(&all).unwrap_or_else(|| panic!("{text}"))
}

#[test]
fn a_module_runs_once_it_has_passed() {
    let (there, project) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let project = project.path();
    let src = third_party(there.path(), "direct", "");

    // Copied by hand, there is no record.
    copy_dir(&src, &project.join("modules/mylab.a.direct"));
    let o = run_e1(project, &[]);
    code(&o, 1);
    assert!(text(&o).contains("host.not_conformant"), "{}", text(&o));
    code(&run_e1(project, &["--dev"]), 0);

    // `--only` says nothing about the module.
    let only = ["conform", "mylab.a.direct", "--only", "conform.linalg.001"];
    code(&fem(project, &only), 0);
    code(&run_e1(project, &[]), 1);

    code(&fem(project, &["conform", "mylab.a.direct"]), 0);
    let record = &lock(project)["conformance"];
    assert_eq!(record["level"], "basic");
    assert_eq!(record["passed"], true);
    let report = project.join(".fem/conformance/mylab.a.direct@1.0.0.json");
    let report: Value = serde_json::from_slice(&std::fs::read(report).unwrap()).unwrap();
    assert_eq!(record["tree_hash"], report["module"]["tree_hash"]);
    code(&run_e1(project, &[]), 0);

    // A basic run does not take a strict record away.
    code(
        &fem(project, &["conform", "mylab.a.direct", "--level", "strict"]),
        0,
    );
    code(&fem(project, &["conform", "mylab.a.direct"]), 0);
    assert_eq!(lock(project)["conformance"]["level"], "strict");

    // Another content is another module.
    std::fs::write(project.join("modules/mylab.a.direct/notes.txt"), "new").unwrap();
    code(&run_e1(project, &[]), 1);
}

#[test]
fn installing_a_module_tests_it() {
    let (there, project) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let project = project.path();
    let src = third_party(there.path(), "direct", "");
    let o = fem(project, &["modules", "add", src.to_str().unwrap()]);
    code(&o, 0);
    assert_eq!(lock(project)["conformance"]["passed"], true);
    code(&run_e1(project, &[]), 0);
}

/// `passed = true` in a lock that comes with a project let its modules run
/// (review 12-7): `fem check` of somebody else's project ran their program.
#[test]
fn a_project_from_elsewhere_asks_before_its_modules_run() {
    let (there, project) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let project = project.path();
    let src = third_party(there.path(), "direct", "");
    let add = ["modules", "add", src.to_str().unwrap()];
    code(&fem(project, &add), 0);
    code(&run_e1(project, &[]), 0);

    // The same folder on another computer.
    let home = there.path().join("other");
    let here = |args: &[&str]| fem_of(&home, project, args);
    let solver = ["--set", "linalg.default.use=mylab.a.direct@^1"];
    for what in ["check", "run"] {
        let o = here(&[&[what, "problem.toml"][..], &solver].concat());
        code(&o, 1);
        let s = text(&o);
        assert!(s.contains("host.not_trusted"), "{s}");
        assert!(
            s.contains("this project brings 1 module that has not run here: mylab.a.direct"),
            "{s}"
        );
        assert!(s.contains("`fem modules trust mylab.a.direct`"), "{s}");
    }
    let s = text(&here(&["modules", "list"]));
    assert!(s.contains("ok, not accepted on this computer"), "{s}");
    let s = text(&here(&["modules", "info", "mylab.a.direct"]));
    assert!(s.contains("not accepted on this computer"), "{s}");
    // Who works on a module is not asked.
    code(
        &here(&[&["check", "problem.toml", "--dev"][..], &solver].concat()),
        0,
    );

    let o = here(&["modules", "trust", "mylab.a.direct"]);
    code(&o, 0);
    assert!(
        text(&o).contains("mylab.a.direct@1.0.0 may run"),
        "{}",
        text(&o)
    );
    code(&here(&[&["run", "problem.toml"][..], &solver].concat()), 0);
    code(&here(&["modules", "trust", "mylab.a.nothing"]), 1);
    code(&here(&["modules", "trust", "fem.ref.direct"]), 1);

    // It is the content that was accepted, not the name.
    std::fs::write(project.join("modules/mylab.a.direct/notes.txt"), "new").unwrap();
    let lock = project.join("modules.lock");
    let old = std::fs::read_to_string(&lock).unwrap();
    let hash = |d: &Path| fem_host::tree_hash(d).unwrap().to_hex();
    let new = old.replace(&hash(&src), &hash(&project.join("modules/mylab.a.direct")));
    std::fs::write(&lock, new).unwrap();
    let o = here(&[&["check", "problem.toml"][..], &solver].concat());
    assert!(text(&o).contains("host.not_trusted"), "{}", text(&o));
}

/// Two modules with the same id and version went unnoticed (review 12-9).
#[test]
fn the_same_version_with_other_content_is_not_added() {
    let there = tempfile::tempdir().unwrap();
    let src = third_party(there.path(), "direct", "");
    let home = there.path().join("home");
    let project = |name: &str| {
        let dir = there.path().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    };
    let (a, b) = (project("a"), project("b"));
    let add = ["modules", "add", src.to_str().unwrap()];
    code(&fem_of(&home, &a, &add), 0);
    code(&fem_of(&home, &b, &add), 0);
    std::fs::remove_dir_all(b.join("modules")).unwrap();
    std::fs::write(src.join("notes.txt"), "new").unwrap();
    let o = fem_of(&home, &b, &add);
    code(&o, 1);
    let s = text(&o);
    assert!(
        s.contains("registry.version_reused") && s.contains("--module-dir"),
        "{s}"
    );
    assert!(!b.join("modules/mylab.a.direct").exists());
    // Its author names the folder it is written in.
    let own = [&add[..], &["--module-dir", src.to_str().unwrap()]].concat();
    code(&fem_of(&home, &b, &own), 0);
}

/// Loosened tolerances, one of them further than its test allows, said
/// nothing in the summary or the lock (review 09-6).
#[test]
fn a_pass_says_how_many_tolerances_were_loosened() {
    let (there, project) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let project = project.path();
    let more =
        "\n[conformance.tolerances]\n\"conform.linalg.002\" = 1e-7\n\"conform.linalg.005\" = 1.0\n";
    let src = third_party(there.path(), "direct", more);
    copy_dir(&src, &project.join("modules/mylab.a.direct"));
    let o = fem(project, &["conform", "mylab.a.direct", "--level", "strict"]);
    code(&o, 0);
    let s = text(&o);
    assert!(s.contains("passed strict, 2 tolerances loosened:"), "{s}");
    assert!(
        s.contains("modules.lock: strict, 2 tolerances loosened"),
        "{s}"
    );
    assert!(s.contains("the most that this test allows"), "{s}");
    let record = &lock(project)["conformance"];
    assert_eq!(record["level"], "strict");
    assert_eq!(record["loosened"], 2);
}

#[test]
fn a_module_that_fails_has_an_exit_code_and_kept_calls() {
    let (there, project) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let project = project.path();
    // No solver is that accurate.
    let more = "\n[conformance.tolerances]\n\"conform.linalg.005\" = 1e-300\n";
    let src = third_party(there.path(), "direct", more);
    let args = [
        "conform",
        src.to_str().unwrap(),
        "--level",
        "strict",
        "--keep",
    ];
    let o = fem(project, &args);
    println!("{}", text(&o));
    code(&o, 3);
    let kept = project.join(".fem/conformance/failures");
    assert!(std::fs::read_dir(kept).unwrap().next().is_some());
    // It is not installed here, so nothing says it passed or failed.
    assert!(!project.join("modules.lock").exists());
}

#[test]
fn tests_are_listed_and_explained() {
    let here = tempfile::tempdir().unwrap();
    let o = fem(here.path(), &["conform", "--list"]);
    code(&o, 0);
    let s = text(&o);
    assert!(s.contains("conform.common.001") && s.contains("conform.monolithic.001"));
    let o = fem(here.path(), &["conform", "--explain", "conform.linalg.002"]);
    code(&o, 0);
    code(
        &fem(here.path(), &["conform", "--explain", "conform.no.1"]),
        1,
    );
    let o = fem(here.path(), &["conform", "not.here"]);
    code(&o, 1);
    assert!(text(&o).contains("neither a folder nor the id"));
}

#[test]
fn fem_test_runs_what_the_ci_of_a_module_does() {
    let there = tempfile::tempdir().unwrap();
    let project = tempfile::tempdir().unwrap();
    let dir = third_party(there.path(), "newmark", "");
    let test = |what: &str| fem(project.path(), &["test", what, dir.to_str().unwrap()]);

    code(&test("--conformance"), 0);
    let o = test("--examples");
    code(&o, 0);
    let s = text(&o);
    assert!(s.contains("7 passed, 0 failed"), "{s}");
    assert!(s.contains("skip E01_poisson/problem"), "{s}");

    // E7 measures the order that the manifest claims.
    let path = dir.join(fem_host::MANIFEST_FILE);
    let manifest = std::fs::read_to_string(&path).unwrap();
    let wrong = manifest.replace("\norder = 2\n", "\norder = 3\n");
    assert_ne!(manifest, wrong);
    std::fs::write(&path, wrong).unwrap();
    let o = test("--examples");
    code(&o, 3);
    assert!(text(&o).contains("expect.failed"), "{}", text(&o));
}

/// "0 passed, 35 skipped" and a mesh of other cells than the example is about
/// were exit code 0 (cold test, A1).
#[test]
fn examples_that_show_nothing_are_no_pass() {
    let project = tempfile::tempdir().unwrap();
    let test = |change: &dyn Fn(&str) -> String| {
        let there = tempfile::tempdir().unwrap();
        let dir = third_party(there.path(), "box_mesher", "");
        let path = dir.join(fem_host::MANIFEST_FILE);
        let old = std::fs::read_to_string(&path).unwrap();
        let new = change(&old);
        assert_ne!(old, new);
        std::fs::write(&path, new).unwrap();
        let args = ["test", "--examples", dir.to_str().unwrap()];
        fem(project.path(), &args)
    };
    // It makes none of the shapes.
    let none = test(&|t| {
        t.replace(
            "[geometry.properties.size]",
            "[geometry.properties.radius]\ntype = \"number\"\n[geometry.properties.size]",
        )
        .replace(
            "required = [\"shape\"]",
            "required = [\"shape\", \"radius\"]",
        )
    });
    let s = text(&none);
    code(&none, 3);
    assert!(s.contains("0 passed, 0 failed, 40 skipped"), "{s}");
    assert!(s.contains("no example ran, so nothing was tested"), "{s}");
    // It has no param `cell`, so its mesh is not the one of the example.
    let other = test(&|t| {
        t.replace(
            "[parameters.properties.cell]",
            "[parameters.properties.kind]",
        )
    });
    let s = text(&other);
    code(&other, 3);
    assert!(s.contains("the example sets `cell` of the mesher"), "{s}");
}
