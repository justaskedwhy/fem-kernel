//! End to end through the `fem` binary (M3 done-when): `fem check` and
//! `fem run` on Poisson with the built-in Lagrange space and RefKernel and
//! a test-only linalg module (T1 over the socket, and T0), checked against
//! the hand-computed answer; exit codes per failure class; modules.lock
//! commands; JSON diagnostics; Ctrl-C in a time loop.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FEM: &str = env!("CARGO_BIN_EXE_fem");
const MODULE: &str = env!("CARGO_BIN_EXE_fem-cli-test-module");

fn module(root: &Path, id: &str, ty: &str, tier: &str, requires: &[&str], extra: &str) {
    let dir = root.join("modules").join(id);
    std::fs::create_dir_all(&dir).unwrap();
    let mut t = format!(
        "manifest_version = 1\n[module]\nid = \"{id}\"\nversion = \"0.1.0\"\ntype = \"{ty}\"\nlicense = \"Apache-2.0\"\n\n[interface]\nimplements = [\"{ty}/1\"]\n\n"
    );
    if tier == "T0" {
        t += &format!(
            "[[entry.driver]]\ntier = \"T0\"\ncommand = [\"{MODULE}\", \"t0\", \"{{dir}}\"]\n\n"
        );
    } else {
        t += &format!("[[entry.driver]]\ntier = \"T1\"\ncommand = [\"{MODULE}\", \"t1\"]\n\n");
    }
    if !requires.is_empty() {
        t += "[requires.services]\n";
        for r in requires {
            t += &format!("\"{r}\" = \">=1.0\"\n");
        }
        t += "\n";
    }
    t += extra;
    std::fs::write(dir.join(fem_host::MANIFEST_FILE), t).unwrap();
}

struct Project {
    _tmp: tempfile::TempDir,
    root: PathBuf,
}

impl Project {
    fn new() -> Project {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("proj");
        std::fs::create_dir_all(root.join("home")).unwrap();
        module(
            &root,
            "test.mesher",
            "mesher",
            "T1",
            &[],
            "[capabilities]\ndims = [2]\n",
        );
        module(&root, "test.direct", "linalg", "T1", &[], "");
        module(&root, "test.direct0", "linalg", "T0", &[], "");
        module(
            &root,
            "test.be",
            "time_integrator",
            "T1",
            &[
                "core.constraints.apply",
                "core.assemble.combination",
                "core.assemble.action",
                "core.assemble.force",
                "core.vector.combine",
                "core.linalg.solve",
            ],
            "",
        );
        Project { _tmp: tmp, root }
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.root.join(name);
        std::fs::write(&p, text).unwrap();
        p
    }

    /// `fem <args>` in the project, with a private HOME so no user
    /// modules or config leak in.
    fn cmd(&self, args: &[&str]) -> Command {
        let mut c = Command::new(FEM);
        c.args(args)
            .current_dir(&self.root)
            .env("HOME", self.root.join("home"))
            .env_remove("FEM_MODULE_PATH")
            .env("FEM_BUILTIN_MODULES", self.root.join("no-builtin"));
        c
    }

    fn fem(&self, args: &[&str]) -> Output {
        self.cmd(args).output().unwrap()
    }
}

fn text(o: &Output) -> String {
    format!(
        "exit {:?}\n--- stdout\n{}--- stderr\n{}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

const POISSON: &str = r#"
schema = "fem.problem/1.0"

[geometry]
nx = 4
ny = 2

[mesher]
use = "test.mesher@^0.1"

# The tests read values by the number of their node.
[space]
renumber = false

[fields.u]
space = { degree = 1 }
units = "1"

[coefficients]
f = "1 m^-2"

[equations]
weak_form = "inner(grad(u), grad(v))*dx = f*v*dx"

[[bc]]
field = "u"
on = ["left", "right"]
value = 0

[linalg.default]
use = "test.direct@^0.1"
"#;

fn run_dir(o: &Output) -> PathBuf {
    let s = String::from_utf8_lossy(&o.stdout);
    let line = s.lines().last().unwrap_or_default();
    PathBuf::from(line.rsplit(": ").next().unwrap().trim())
}

fn solution(dir: &Path) -> Vec<Vec<f64>> {
    let path = dir.join("results.h5");
    let a = fem_shm::Allocator::new(std::sync::Arc::new(fem_shm::NoopHook));
    fem_pxf::hdf5::names(&path)
        .unwrap()
        .iter()
        .map(|n| {
            let o = fem_pxf::hdf5::read_named(&path, Some(n), &a).unwrap();
            o.array("values").unwrap().to_vec::<f64>().unwrap()
        })
        .collect()
}

fn assert_poisson(u: &[f64]) {
    // -lap u = 1 on (0,1) x (0, 1/2), u = 0 at x = 0 and 1, natural
    // elsewhere: u = x (1 - x) / 2, which Q1 reproduces at the nodes.
    assert_eq!(u.len(), 15);
    for j in 0..3 {
        for i in 0..5 {
            let x = i as f64 / 4.0;
            let want = x * (1.0 - x) / 2.0;
            assert!(
                (u[j * 5 + i] - want).abs() < 1e-12,
                "node {i},{j}: {} vs {want}",
                u[j * 5 + i]
            );
        }
    }
}

#[test]
fn check_then_run_poisson_t1() {
    let p = Project::new();
    p.write("poisson.toml", POISSON);
    let c = p.fem(&["check", "poisson.toml", "--dev"]);
    assert_eq!(c.status.code(), Some(0), "{}", text(&c));
    assert!(
        String::from_utf8_lossy(&c.stdout).contains("plan ok"),
        "{}",
        text(&c)
    );
    assert!(
        !run_dir(&c).join("results.h5").exists(),
        "check runs nothing"
    );

    let r = p.fem(&["run", "poisson.toml", "--dev", "--out", "first"]);
    assert_eq!(r.status.code(), Some(0), "{}", text(&r));
    let dir = run_dir(&r);
    assert_eq!(dir.file_name().unwrap(), "first");
    let u = solution(&dir);
    assert_eq!(u.len(), 1);
    assert_poisson(&u[0]);
    // The log went where fem-plan said (D-061), as JSON lines.
    let log = std::fs::read_to_string(dir.join("log.jsonl")).unwrap();
    assert!(log.lines().any(|l| l.contains("fem start")), "{log}");
    assert!(
        log.lines()
            .all(|l| serde_json::from_str::<serde_json::Value>(l).is_ok())
    );
    // `fem report` reads it back.
    let rep = p.fem(&["report", dir.to_str().unwrap()]);
    assert_eq!(rep.status.code(), Some(0), "{}", text(&rep));
    assert!(
        String::from_utf8_lossy(&rep.stdout).contains("status   ok"),
        "{}",
        text(&rep)
    );
}

#[test]
fn run_poisson_with_a_t0_solver() {
    let p = Project::new();
    p.write(
        "poisson.toml",
        &POISSON.replace("test.direct@", "test.direct0@"),
    );
    let r = p.fem(&["run", "poisson.toml", "--dev"]);
    assert_eq!(r.status.code(), Some(0), "{}", text(&r));
    assert_poisson(&solution(&run_dir(&r))[0]);
}

#[test]
fn set_overrides_a_problem_value() {
    let p = Project::new();
    p.write("poisson.toml", POISSON);
    // f = 2 doubles the solution.
    let r = p.fem(&[
        "run",
        "poisson.toml",
        "--dev",
        "--set",
        "coefficients.f=2 m^-2",
    ]);
    assert_eq!(r.status.code(), Some(0), "{}", text(&r));
    let u = &solution(&run_dir(&r))[0];
    assert!((u[2] - 0.25).abs() < 1e-12, "{}", u[2]);
}

#[test]
fn exit_codes_follow_the_failure_class() {
    let p = Project::new();
    // 1: plan error, with a compiler-style diagnostic.
    p.write(
        "bad.toml",
        &POISSON.replace("test.direct@", "test.nothere@"),
    );
    let o = p.fem(&["check", "bad.toml", "--dev"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.contains("error[plan.module_missing]") && err.contains("bad.toml:"),
        "{}",
        text(&o)
    );
    // 1 as well: a schema error in the problem file.
    p.write("typo.toml", &POISSON.replace("[equations]", "[equation]"));
    assert_eq!(p.fem(&["check", "typo.toml"]).status.code(), Some(1));
    // 3: a module crashes in the middle of a call.
    p.write(
        "crash.toml",
        &POISSON.replace(
            "use = \"test.direct@^0.1\"",
            "use = \"test.direct@^0.1\"\nparams = { crash_on = \"solve\" }",
        ),
    );
    let o = p.fem(&["run", "crash.toml", "--dev"]);
    assert_eq!(o.status.code(), Some(3), "{}", text(&o));
    // 4: a budget too small for the solve.
    p.write("poisson.toml", POISSON);
    let o = p.fem(&["run", "poisson.toml", "--dev", "--mem", "1K"]);
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    // --deny-warnings: dev-mode warnings fail the plan.
    let o = p.fem(&["check", "poisson.toml", "--dev", "--deny-warnings"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
}

#[test]
fn json_diagnostics_for_scripts() {
    let p = Project::new();
    p.write(
        "bad.toml",
        &POISSON.replace("test.direct@", "test.nothere@"),
    );
    let o = p.fem(&["--log", "json", "check", "bad.toml", "--dev"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    let lines: Vec<serde_json::Value> = String::from_utf8_lossy(&o.stderr)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{l}: {e}")))
        .collect();
    let e = lines
        .iter()
        .find(|l| l["code"] == "plan.module_missing")
        .expect("the error as a JSON line");
    assert_eq!(e["severity"], "error");
    assert!(e["line"].as_u64().is_some());
    let last: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&o.stdout).lines().last().unwrap()).unwrap();
    assert_eq!(last["status"], "plan_failed");
    assert_eq!(last["exit_code"], 1);
}

#[test]
fn modules_lock_verify_and_add() {
    let p = Project::new();
    let o = p.fem(&["modules", "list"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let s = String::from_utf8_lossy(&o.stdout);
    assert!(
        s.contains("test.direct@0.1.0") && s.contains("unpinned"),
        "{s}"
    );

    // Nothing compared is no pass: no lock, no such project (review 01-6).
    for args in [&[][..], &["--project", "/nope"]] {
        let o = p.fem(&[&["modules", "verify"], args].concat());
        assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    }
    let o = p.fem(&["modules", "lock", "test.direct", "test.be", "test.mesher"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let o = p.fem(&["modules", "verify"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    let verdict = "3 match, 1 not pinned: test.direct0@0.1.0\n";
    assert!(text(&o).contains(verdict), "{}", text(&o));

    let o = p.fem(&["modules", "lock"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(p.root.join("modules.lock").exists());
    let o = p.fem(&["modules", "verify"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let said = String::from_utf8_lossy(&o.stdout);
    assert!(said.ends_with("4 match\n"), "{said}");
    assert!(!said.contains("fem.ref."), "{said}");

    // Changed content under the same version is caught.
    let copy = p.root.join("direct-copy");
    std::fs::create_dir_all(&copy).unwrap();
    std::fs::copy(
        p.root
            .join("modules/test.direct")
            .join(fem_host::MANIFEST_FILE),
        copy.join(fem_host::MANIFEST_FILE),
    )
    .unwrap();
    std::fs::write(p.root.join("modules/test.direct/notes.txt"), "edited").unwrap();
    let o = p.fem(&["modules", "verify"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("host.lock_mismatch"),
        "{}",
        text(&o)
    );
    let o = p.fem(&[
        "modules",
        "diff",
        copy.to_str().unwrap(),
        p.root.join("modules/test.direct").to_str().unwrap(),
    ]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        String::from_utf8_lossy(&o.stdout).contains("+ notes.txt"),
        "{}",
        text(&o)
    );

    // add: copies into modules/ and pins.
    let src = p.root.join("elsewhere/test.extra");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        src.join(fem_host::MANIFEST_FILE),
        std::fs::read_to_string(
            p.root
                .join("modules/test.direct0")
                .join(fem_host::MANIFEST_FILE),
        )
        .unwrap()
        .replace("test.direct0", "test.extra"),
    )
    .unwrap();
    let o = p.fem(&["modules", "add", src.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        p.root
            .join("modules/test.extra")
            .join(fem_host::MANIFEST_FILE)
            .exists()
    );
    let lock = std::fs::read_to_string(p.root.join("modules.lock")).unwrap();
    assert!(lock.contains("test.extra"), "{lock}");
}

/// A repository on disk stands in for a server; what `git+https` adds is
/// the transport.
#[test]
fn modules_add_from_git_pins_the_commit() {
    let p = Project::new();
    let repo = p.root.join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    std::fs::rename(p.root.join("modules/test.direct0"), repo.join("m")).unwrap();
    for e in std::fs::read_dir(repo.join("m")).unwrap() {
        let e = e.unwrap();
        std::fs::rename(e.path(), repo.join(e.file_name())).unwrap();
    }
    std::fs::remove_dir(repo.join("m")).unwrap();
    let git = |args: &[&str]| {
        let o = Command::new("git")
            .current_dir(&repo)
            .args(["-c", "user.name=t", "-c", "user.email=t@example.org"])
            .args(["-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"])
            .args(args)
            .output()
            .expect("git runs");
        assert!(o.status.success(), "git {args:?}: {}", text(&o));
        String::from_utf8_lossy(&o.stdout).trim().to_string()
    };
    git(&["init", "-q"]);
    git(&["add", "-A"]);
    git(&["commit", "-qm", "one"]);
    git(&["tag", "v1"]);
    let tagged = git(&["rev-parse", "HEAD"]);
    std::fs::write(repo.join("later.txt"), "later").unwrap();
    git(&["add", "-A"]);
    git(&["commit", "-qm", "two"]);

    let url = format!("file://{}", repo.canonicalize().unwrap().display());
    let o = p.fem(&["modules", "add", &format!("git+{url}@v1")]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let dir = p.root.join("modules/test.direct0");
    assert!(dir.join(fem_host::MANIFEST_FILE).exists());
    assert!(!dir.join("later.txt").exists() && !dir.join(".git").exists());
    let lock = std::fs::read_to_string(p.root.join("modules.lock")).unwrap();
    assert!(lock.contains(&tagged) && lock.contains(&url), "{lock}");

    let o = p.fem(&["modules", "add", &format!("git+{url}@v9")]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
}

/// A module that comes as source is built while it is installed; only what
/// the manifest names gets into the copy. The project here compiles nothing.
#[test]
fn modules_add_builds_a_cmake_project() {
    let p = Project::new();
    let src = p.root.join("source");
    std::fs::rename(p.root.join("modules/test.direct0"), &src).unwrap();
    let manifest = src.join(fem_host::MANIFEST_FILE);
    let was = std::fs::read_to_string(&manifest).unwrap();
    let line = was.lines().find(|l| l.starts_with("command")).unwrap();
    let (_, program) = line.split_once("[\"").unwrap();
    let (program, args) = program.split_once('"').unwrap();
    let ours = was.replace(line, &format!("command = [\"build/run\"{args}"));
    std::fs::write(&manifest, ours).unwrap();
    let cmake = |extra: &str| {
        let t = format!(
            "cmake_minimum_required(VERSION 3.24)\nproject(m NONE)\n{extra}\n\
             file(WRITE ${{CMAKE_BINARY_DIR}}/run \"#!/bin/sh\\nexec '{program}' \\\"$@\\\"\\n\")\n\
             file(CHMOD ${{CMAKE_BINARY_DIR}}/run PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)\n"
        );
        std::fs::write(src.join("CMakeLists.txt"), t).unwrap();
    };

    cmake("message(FATAL_ERROR \"no compiler today\")");
    let add = ["modules", "add", src.to_str().unwrap()];
    let o = p.fem(&add);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    for w in [
        "test.direct0@",
        "does not build",
        "no compiler today",
        "CMAKE_PREFIX_PATH",
    ] {
        assert!(text(&o).contains(w), "no {w:?} in {}", text(&o));
    }
    let dir = p.root.join("modules/test.direct0");
    assert!(!dir.exists());

    cmake("");
    let o = p.fem(&add);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let made: Vec<_> = std::fs::read_dir(dir.join("build")).unwrap().collect();
    assert_eq!(made.len(), 1, "{made:?}");
    assert!(!src.join("build").exists());
    // The same source again is the module that is there.
    let o = p.fem(&add);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(!text(&o).contains("building"), "{}", text(&o));

    // The lock has the hash of the sources, the same on every machine
    // (D-144), and still finds a built file that somebody changed.
    let hash = |d: &Path| fem_host::tree_hash(d).unwrap();
    assert_eq!(hash(&dir), hash(&src));
    let lock = std::fs::read_to_string(p.root.join("modules.lock")).unwrap();
    assert!(lock.contains(&hash(&src).to_string()), "{lock}");
    let run = dir.join("build/run");
    let was = std::fs::read(&run).unwrap();
    std::fs::write(&run, "#!/bin/sh\nexit 0\n").unwrap();
    let o = p.fem(&["modules", "verify"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    std::fs::write(&run, &was).unwrap();
    // The other modules of the project are not pinned here.
    let o = p.fem(&["modules", "verify"]);
    let s = text(&o);
    assert!(s.contains("1 match, 3 not pinned"), "{s}");
    assert!(
        s.contains("test.direct0@0.1.0: built here, not pinned: build/run"),
        "{s}"
    );

    // The source changes and the lock follows it, but not the old build
    // (review 12-2).
    let notes = dir.join("notes.txt");
    std::fs::write(&notes, "changed").unwrap();
    let o = p.fem(&["modules", "lock"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let o = p.fem(&["modules", "verify"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    let s = text(&o);
    assert!(s.contains("host.build_stale"), "{s}");
    assert!(s.contains("the source changed after the build"), "{s}");
    assert!(s.contains("`fem modules build test.direct0`"), "{s}");
    let o = p.fem(&["modules", "build", "test.direct0"]);
    assert!(
        text(&o).contains("built and pinned test.direct0@0.1.0"),
        "{}",
        text(&o)
    );
    let o = p.fem(&["modules", "verify"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let o = p.fem(&["modules", "build", "test.direct"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(text(&o).contains("nothing to build"), "{}", text(&o));
    std::fs::remove_file(&notes).unwrap();
    let o = p.fem(&["modules", "build", "test.direct0"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));

    // A clone of the project has the sources only, and builds them.
    std::fs::remove_dir_all(dir.join("build")).unwrap();
    let o = p.fem(&add);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(text(&o).contains("building"), "{}", text(&o));
    assert!(run.exists() && hash(&dir) == hash(&src));

    // A module cannot say itself which of its files do not count.
    let other = p.root.join("other");
    std::fs::rename(&dir, &other).unwrap();
    std::fs::remove_file(p.root.join("modules.lock")).unwrap();
    let o = p.fem(&["modules", "add", other.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_ne!(hash(&dir), hash(&src));
}

#[test]
fn schema_version_and_help() {
    let p = Project::new();
    let out = p.root.join("schemas-out");
    let o = p.fem(&["schema", "--out", out.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(out.join("problem/1.0.json").exists());
    assert!(out.join("iface/linalg/1.toml").exists());
    assert!(out.join("pxf/Vector/1.0.json").exists());
    let o = p.fem(&["schema", "problem"]);
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert!(v.get("$schema").is_some() || v.get("properties").is_some());

    let o = p.fem(&["version"]);
    let s = String::from_utf8_lossy(&o.stdout);
    for k in ["kernel", "protocol", "pxf", "t2 abi", "schemas"] {
        assert!(s.contains(k), "{s}");
    }

    let o = p.fem(&["--help"]);
    let s = String::from_utf8_lossy(&o.stdout);
    for c in [
        "run", "check", "view", "modules", "schema", "report", "version",
    ] {
        assert!(s.contains(c), "{s}");
    }
    let o = p.fem(&["run", "--help"]);
    let s = String::from_utf8_lossy(&o.stdout);
    for f in [
        "--out",
        "--mem",
        "--threads",
        "--deterministic",
        "--dev",
        "--set",
        "--module-dir",
        "--deny-warnings",
        "--log",
        "--color",
    ] {
        assert!(s.contains(f), "{f} missing in run --help:\n{s}");
    }
    // view: no writer module in M3, so no VTKHDF output to open.
    p.write("poisson.toml", POISSON);
    let r = p.fem(&["run", "poisson.toml", "--dev"]);
    let o = p.fem(&["view", run_dir(&r).to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(String::from_utf8_lossy(&o.stderr).contains("vtkhdf"));
}

const SLOW_HEAT: &str = r#"
schema = "fem.problem/1.0"

[geometry]
nx = 3
ny = 2

[mesher]
use = "test.mesher@^0.1"

# The tests read values by the number of their node.
[space]
renumber = false

[fields.u]
space = { degree = 1 }
units = "1"

[coefficients]
f = "1 s^-1"
kappa = "1 m^2*s^-1"

[equations]
weak_form = "dt(u)*v*dx + kappa*inner(grad(u), grad(v))*dx = f*v*dx"

[[bc]]
field = "u"
on = ["left", "right"]
value = 0

[initial.u]
value = 0

[time]
end = "100 s"
dt0 = "0.1 s"

[output]
times = { every = "10 s" }

[time_integrator]
use = "test.be@^0.1"
params = { step_sleep_ms = 20 }

[linalg.default]
use = "test.direct@^0.1"
"#;

#[test]
fn ctrl_c_stops_gracefully_with_a_checkpoint() {
    let p = Project::new();
    p.write("heat.toml", SLOW_HEAT);
    let child = p
        .cmd(&["run", "heat.toml", "--dev", "--out", "heat"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // Wait until the loop is stepping (the log names step calls), then
    // send one SIGINT.
    let log = p.root.join("runs/heat/log.jsonl");
    let t0 = std::time::Instant::now();
    loop {
        std::thread::sleep(std::time::Duration::from_millis(50));
        let started = std::fs::read_to_string(&log)
            .map(|s| s.contains("fem start"))
            .unwrap_or(false);
        if started && t0.elapsed() > std::time::Duration::from_millis(600) {
            break;
        }
        assert!(t0.elapsed().as_secs() < 60, "the run never started");
    }
    let k = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(k.success());
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(130), "{}", text(&out));
    let dir = p.root.join("runs/heat");
    let cps: Vec<_> = std::fs::read_dir(dir.join("checkpoints"))
        .unwrap()
        .flatten()
        .collect();
    assert!(!cps.is_empty(), "a checkpoint was written");
    assert!(cps.iter().any(|c| c.path().join("loop.json").exists()));
    let rec: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("run.json")).unwrap()).unwrap();
    assert_eq!(rec["status"], "interrupted");
    assert_eq!(rec["exit_code"], 130);
}

#[test]
fn new_module_from_a_template() {
    let tmp = tempfile::tempdir().unwrap();
    let templates = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/cpp/templates");
    let new = |id: &str| {
        Command::new(FEM)
            .current_dir(tmp.path())
            .args(["new", "--lang", "cpp", "linalg", id, "--templates"])
            .arg(&templates)
            .output()
            .unwrap()
    };
    let out = new("mylab.my_solver");
    assert!(out.status.success(), "{}", text(&out));
    let source = tmp.path().join("mylab.my_solver/src/mylab_my_solver.cpp");
    let source = std::fs::read_to_string(source).unwrap();
    assert!(source.contains("class MySolver : public fem::Linalg"));

    let again = new("mylab.my_solver");
    assert_eq!(again.status.code(), Some(1));
    assert!(text(&again).contains("already there"), "{}", text(&again));
    let reserved = new("fem.my_solver");
    assert!(text(&reserved).contains("registry.id_reserved"));
}

#[test]
fn a_second_ctrl_c_stops_a_module_that_is_running() {
    let p = Project::new();
    p.write(
        "heat.toml",
        &SLOW_HEAT.replace("step_sleep_ms = 20", "step_sleep_ms = 60000"),
    );
    let child = p
        .cmd(&["run", "heat.toml", "--dev", "--out", "heat"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let log = p.root.join("runs/heat/log.jsonl");
    let t0 = std::time::Instant::now();
    while !std::fs::read_to_string(&log).is_ok_and(|s| s.contains("fem start")) {
        assert!(t0.elapsed().as_secs() < 60, "the run never started");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    // By now or soon the first step sleeps for a minute.
    for _ in 0..2 {
        std::thread::sleep(std::time::Duration::from_millis(1500));
        let k = Command::new("kill")
            .args(["-INT", &child.id().to_string()])
            .status()
            .unwrap();
        assert!(k.success());
    }
    let out = child.wait_with_output().unwrap();
    assert!(t0.elapsed().as_secs() < 40, "it waited for the module");
    assert_eq!(out.status.code(), Some(130), "{}", text(&out));
    let run = std::fs::read(p.root.join("runs/heat/run.json")).unwrap();
    let rec: serde_json::Value = serde_json::from_slice(&run).unwrap();
    assert_eq!(rec["status"], "interrupted");
}
