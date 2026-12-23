//! The standard examples through the real `fem run`, with the reference
//! modules built and laid out as they ship. Each example checks itself
//! (`[expect]`), so a zero exit code means its known answer was found.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The staged reference modules, built once per test run.
fn modules() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("modules");
        let out = Command::new(env!("CARGO"))
            .current_dir(root())
            .args(["xtask", "modules", "--out"])
            .arg(&dir)
            .output()
            .expect("cargo runs");
        assert!(
            out.status.success(),
            "cargo xtask modules: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        dir
    })
}

fn fem(problem: &Path, args: &[&str]) -> (Output, tempfile::TempDir) {
    let project = tempfile::tempdir().expect("a folder");
    let out = Command::new(env!("CARGO_BIN_EXE_fem"))
        .env("FEM_BUILTIN_MODULES", modules())
        .arg("run")
        .arg(problem)
        .arg("--project")
        .arg(project.path())
        .args(args)
        .output()
        .expect("fem runs");
    (out, project)
}

fn text(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// Runs every problem file of an example's folder.
fn example(folder: &str) {
    let dir = root().join("examples").join(folder);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("the example's folder")
        .map(|e| e.expect("an entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no problem file in {folder}");
    for f in files {
        let (o, _p) = fem(&f, &[]);
        let t = text(&o);
        assert!(o.status.success(), "{}:\n{t}", f.display());
        assert!(
            t.contains("expect pass"),
            "{} checks nothing:\n{t}",
            f.display()
        );
    }
}

#[test]
fn e01_poisson() {
    example("E01_poisson");
}

#[test]
fn a_failed_expectation_has_its_own_exit_code() {
    let f = root().join("examples/E01_poisson/problem.toml");
    let (o, p) = fem(
        &f,
        &[
            "--set",
            "expect.convergence.levels=2",
            "--set",
            "expect.convergence.rate.value=3.0",
            "--out",
            "r",
        ],
    );
    let t = text(&o);
    assert_eq!(o.status.code(), Some(5), "{t}");
    assert!(t.contains("expect.failed"), "{t}");
    let rec: serde_json::Value =
        serde_json::from_slice(&std::fs::read(p.path().join("runs/r/run.json")).expect("run.json"))
            .expect("JSON");
    assert_eq!(rec["status"], "expect_failed");
    let list = rec["expect"].as_array().expect("results");
    assert_eq!(list.len(), 2);
    assert_eq!(list[0]["passed"], false);
    assert_eq!(list[1]["passed"], true);
}
