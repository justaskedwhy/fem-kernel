//! The commands around modules, development mode, and what a run reports
//! about the modules it used.

mod support;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;
use support::project::{Project, example, with};
use support::{copy_dir, modules, text};

fn has(said: &str, all: &[&str]) {
    for w in all {
        assert!(said.contains(w), "no {w:?} in\n{said}");
    }
}

fn json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn report(p: &Project, run: &str) -> Value {
    json(&p.path().join("runs").join(run).join("report.json"))
}

fn e1() -> String {
    let e1 = example("E01_poisson/problem.toml");
    e1[..e1.find("[expect").unwrap()].to_string()
}

/// Pins the module as it is, as one that has passed.
fn trust(p: &Project, id: &str) {
    p.cli(&["modules", "lock"]);
    let path = p.path().join("modules.lock");
    let mut all: toml::Table = std::fs::read_to_string(&path).unwrap().parse().unwrap();
    let list = all["module"].as_array_mut().unwrap();
    let m = list
        .iter_mut()
        .find(|m| m["id"].as_str() == Some(id))
        .unwrap();
    let hash = m["hash"].clone();
    let mut passed = toml::Table::new();
    passed.insert("passed".into(), true.into());
    passed.insert("level".into(), "basic".into());
    passed.insert("tree_hash".into(), hash);
    passed.insert("kernel_api".into(), fem_host::KERNEL_API.into());
    passed.insert("suite".into(), fem_host::registry::CONFORMANCE_SUITE.into());
    m.as_table_mut()
        .unwrap()
        .insert("conformance".into(), passed.into());
    std::fs::write(path, toml::to_string(&all).unwrap()).unwrap();
    p.cli(&["modules", "trust", id]);
}

/// `fem run` as a user does it, without `--dev`.
fn run(p: &Project, name: &str, problem: &str) -> (Output, Value) {
    std::fs::write(p.path().join("problem.toml"), problem).unwrap();
    let o = p.command(&["run", "problem.toml", "--out", name]).output();
    let o = o.unwrap();
    assert!(o.status.success(), "{name}:\n{}", text(&o));
    (o, report(p, name))
}

// ------------------------------------------------------------ dev mode

/// The files of the solver change while it runs: it starts again and the
/// run goes on (D-023).
#[test]
fn a_changed_module_is_loaded_again_in_development_mode() {
    let p = Project::new().module("test.solver", "linalg", "");
    let dir = p.path().join("modules/test.solver");
    let manifest = std::fs::read_to_string(dir.join("fem-module.toml")).unwrap();
    // The first start changes the folder a little later.
    let (_, command) = manifest.split_once("command = [\"").unwrap();
    let (program, _) = command.split_once('"').unwrap();
    let start = format!(
        "#!/bin/sh\nif [ ! -e \"$0.again\" ]; then touch \"$0.again\"; (sleep 0.6; echo new > \"$0.txt\") & fi\nexec \"{program}\" \"$@\"\n"
    );
    let script = dir.join("start.sh");
    std::fs::write(&script, start).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let own = manifest.replace(program, script.to_str().unwrap());
    std::fs::write(dir.join("fem-module.toml"), own).unwrap();

    let e6 = example("E06_heat/problem.toml");
    let e6 = with(
        &e6[..e6.find("[expect").unwrap()],
        "degree = 4",
        "degree = 1",
    );
    let e6 = with(
        &e6,
        "use = \"fem.ref.direct@^1\"",
        "use = \"test.solver@^0.1\"\nparams = { sleep_ms = 60 }",
    );
    let r = p.run("dev", &e6);
    let again = r["reloaded"].as_array().unwrap();
    assert!(
        again.iter().any(|m| m["slot"] == "linalg.default"),
        "{:#}",
        r["reloaded"]
    );
    assert_eq!(r["service_cache"], serde_json::json!({}));

    // Every message is in the trace, each request with its answer.
    let trace = p.path().join("runs/dev/modules");
    let trace = std::fs::read_dir(trace)
        .unwrap()
        .map(|e| e.unwrap().path().join("protocol.jsonl"))
        .find(|f| f.to_string_lossy().contains("linalg"));
    let lines = std::fs::read_to_string(trace.unwrap()).unwrap();
    let all: Vec<Value> = lines
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let of = |m: &str| all.iter().filter(|l| l["method"] == m).count();
    assert!(of("initialize") >= 2, "{lines}");
    assert!(of("run") > 10);
    let answers = all
        .iter()
        .filter(|l| l.get("result").is_some() || l.get("error").is_some());
    let asked = all.iter().filter(|l| l.get("params").is_some());
    assert_eq!(answers.count(), asked.count());

    // The report for people has both.
    let said = p.cli(&["report", "runs/dev"]);
    has(&said, &["module calls", "test.solver@0.1.0", "reloaded"]);
}

// ------------------------------------------------------------ the report

const SQUARE: &str = r#"
[[provides.service]]
name = "ext.test.op.square.eval"
version = "1.0"
inputs = { args = "Vector" }
outputs = { result = "Vector" }
pure = true
cost = "expensive"
[[provides.service]]
name = "ext.test.op.double"
version = "1.0"
inputs = { x = "Vector" }
outputs = { y = "Vector" }
[[provides.operator]]
name = "ext.test.op.square"
args = [{ shape = "scalar", units = "1" }]
result = { shape = "scalar", units = "1" }
linear = false
allow_fd = true
eval_service = "ext.test.op.square.eval"
"#;

fn squared(more: &str) -> String {
    let own = with(&e1(), "= f*v*dx", "+ ext.test.op.square(u)*v*dx = f*v*dx");
    format!("{own}\n[[service_provider]]\nuse = \"test.op@^0.1\"\n{more}")
}

/// D-137: kept only when the module says `pure` and the problem asks.
#[test]
fn results_of_a_pure_service_are_kept_when_asked() {
    let p = Project::new().module("test.op", "postprocessor", SQUARE);
    trust(&p, "test.op");
    let (_, plain) = run(&p, "plain", &squared(""));
    assert_eq!(plain["service_cache"], serde_json::json!({}));
    let log = std::fs::read_to_string(p.path().join("runs/plain/log.jsonl")).unwrap();
    has(
        &log,
        &["ext.test.op.square.eval of test.op@0.1.0 is pure and expensive"],
    );

    let kept = squared("cache = [\"ext.test.op.square.eval\"]\n");
    let count = |r: &Value, k: &str| {
        let c = &r["service_cache"]["ext.test.op.square.eval"];
        c[k].as_u64().unwrap()
    };
    let (_, first) = run(&p, "first", &kept);
    assert!(count(&first, "misses") > 0, "{first:#}");
    let (_, second) = run(&p, "second", &kept);
    assert_eq!(count(&second, "misses"), 0);
    assert_eq!(
        count(&second, "hits"),
        count(&first, "misses") + count(&first, "hits")
    );
    assert_eq!(p.field("first", "u"), p.field("plain", "u"));
    assert_eq!(p.field("second", "u"), p.field("plain", "u"));
    has(&p.cli(&["report", "runs/second"]), &["found, 0 computed"]);
    // A module that is being written is asked every time.
    assert_eq!(p.run("dev", &kept)["service_cache"], serde_json::json!({}));

    let said = p.refused("no", &squared("cache = [\"ext.test.op.double\"]\n"));
    has(
        &said,
        &["error[plan.bad_value]", "ext.test.op.double is not pure"],
    );
    let said = p.refused("typo", &squared("cache = [\"ext.test.op.duoble\"]\n"));
    has(&said, &["did you mean \"ext.test.op.double\""]);

    // What is kept goes with `fem cache clear`.
    let said = p.cli(&["cache", "clear"]);
    assert!(!said.contains(" 0 files"), "{said}");
    let (_, third) = run(&p, "third", &kept);
    assert_eq!(count(&third, "misses"), count(&first, "misses"));
}

/// D-105: the same version with other content gives other results.
#[test]
fn a_run_tells_which_modules_changed_since_the_last_one() {
    let p = Project::new().module("test.op", "postprocessor", SQUARE);
    trust(&p, "test.op");
    let own = squared("");
    let (o, r) = run(&p, "one", &own);
    assert!(!text(&o).contains("registry.hash_changed"));
    assert_eq!(r["changed_modules"], serde_json::json!([]));

    std::fs::write(p.path().join("modules/test.op/notes.txt"), "new").unwrap();
    trust(&p, "test.op");
    let (o, r) = run(&p, "two", &own);
    has(
        &text(&o),
        &[
            "registry.hash_changed",
            "test.op@0.1.0 changed since the last run of this problem",
        ],
    );
    assert_eq!(r["changed_modules"][0]["id"], "test.op");
    has(&p.cli(&["report", "runs/two"]), &["changed  test.op"]);
    let (o, _) = run(&p, "three", &own);
    assert!(!text(&o).contains("registry.hash_changed"));
    // Another problem has no last run.
    let o = p.fem("other", &own, &[]);
    assert!(!text(&o).contains("registry.hash_changed"));
}

/// Metrics of E1: calls, memory and spans.
#[test]
fn a_run_reports_what_its_modules_and_stages_took() {
    let p = Project::new().module(
        "test.solver",
        "linalg",
        "[capabilities]\ndeterministic = false\n",
    );
    let own = "use = \"test.solver@^0.1\"";
    let r = p.run("e1", &with(&e1(), "use = \"fem.ref.direct@^1\"", own));
    let calls = r["module_calls"].as_array().unwrap();
    let solver = calls
        .iter()
        .find(|c| c["module"] == "test.solver@0.1.0")
        .unwrap();
    for k in ["calls", "seconds", "around_s", "bytes_in", "bytes_out"] {
        assert!(solver[k].as_f64().unwrap() > 0.0, "{k}: {solver:#}");
    }
    if cfg!(target_os = "linux") {
        assert!(solver["peak_memory"].as_u64().unwrap() > 1 << 20);
    }
    let most = |stage: &str, k: &str| {
        let all = r["stages"].as_array().unwrap().iter();
        let own = all.filter(|s| s["stage"] == stage);
        own.map(|s| s[k].as_u64().unwrap()).max().unwrap()
    };
    assert!(most("assemble", "peak") > 0);
    assert!(most("solve", "bytes_in") > 0, "{:#}", r["stages"]);
    assert_eq!(
        r["nondeterministic"],
        serde_json::json!(["test.solver@0.1.0"])
    );
    assert!(r["leases"]["given"].is_u64());

    let log = std::fs::read_to_string(p.path().join("runs/e1/log.jsonl")).unwrap();
    for span in ["exec.stage", "host.call"] {
        assert!(log.contains(&format!("\"name\":\"{span}\"")), "{span}");
    }
}

// ------------------------------------------------------------ warnings

#[test]
fn old_names_and_newer_minors_are_announced() {
    let p = Project::new().module("test.op", "postprocessor", SQUARE);
    let own = squared("");
    let old = format!("{own}\n[runtime]\ndeterministic_chunk = 64\n");
    let o = p.fem("old", &old, &[]);
    assert!(o.status.success(), "{}", text(&o));
    has(
        &text(&o),
        &[
            "warning[schema.deprecated]",
            "`runtime.deterministic_chunk` is deprecated",
            "use `runtime.chunk`",
        ],
    );
    // The new name says the same and is not announced.
    let new = with(&old, "deterministic_chunk", "chunk");
    let o = p.fem("new", &new, &[]);
    assert!(!text(&o).contains("schema.deprecated"), "{}", text(&o));

    let newer = with(&own, "fem.problem/1.0", "fem.problem/1.9");
    has(
        &text(&p.fem("newer", &newer, &[])),
        &["warning[schema.newer_minor]", "1.9"],
    );
}

// ------------------------------------------------------------ commands

/// The reference module `direct` as `mylab.a.direct`, with that version. The
/// library answers with both, so they are as long as the old ones.
fn solver(parent: &Path, version: &str) -> PathBuf {
    let dir = parent.join("solver");
    let _ = std::fs::remove_dir_all(&dir);
    copy_dir(&modules().join("direct"), &dir);
    for f in std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()) {
        let Ok(mut bytes) = std::fs::read(&f) else {
            continue;
        };
        for (old, new) in [("fem.ref.direct", "mylab.a.direct"), ("1.0.0", version)] {
            assert_eq!(old.len(), new.len());
            let all = bytes.windows(old.len()).enumerate();
            let at: Vec<usize> = all
                .filter_map(|(i, w)| (w == old.as_bytes()).then_some(i))
                .collect();
            for i in at {
                bytes[i..i + old.len()].copy_from_slice(new.as_bytes());
            }
        }
        if f.ends_with("fem-module.toml") {
            let t = String::from_utf8(bytes).unwrap();
            let t = format!(
                "{t}\n[[error]]\ncode = \"mylab.a.direct.cold\"\ncategory = \"numerical\"\nmeaning = \"The matrix is too cold.\"\n"
            );
            bytes = t.into_bytes();
        }
        std::fs::write(&f, bytes).unwrap();
    }
    dir
}

fn git(dir: &Path, args: &[&str]) {
    let o = Command::new("git")
        .current_dir(dir)
        .args(["-c", "user.name=t", "-c", "user.email=t@example.org"])
        .args(["-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"])
        .args(args)
        .output()
        .expect("git runs");
    assert!(o.status.success(), "git {args:?}: {}", text(&o));
}

#[test]
fn an_installed_module_is_shown_and_updated() {
    let there = tempfile::tempdir().unwrap();
    let release = |version: &str| {
        let dir = there.path().join("solver/.git");
        let kept = there.path().join("git");
        if dir.exists() {
            std::fs::rename(&dir, &kept).unwrap();
        }
        let src = solver(there.path(), version);
        match kept.exists() {
            true => std::fs::rename(&kept, &dir).unwrap(),
            false => git(&src, &["init", "-q"]),
        }
        git(&src, &["add", "-A", "-f"]);
        git(&src, &["commit", "-qm", version]);
        git(&src, &["tag", &format!("v{version}")]);
        src
    };
    let src = release("1.0.0");
    let p = Project::new();
    let url = format!("git+file://{}@v1.0.0", src.display());
    p.cli(&["modules", "add", &url]);
    let id = "mylab.a.direct";
    has(
        &p.cli(&["modules", "info", id]),
        &[
            "module        mylab.a.direct@1.0.0",
            "type          linalg",
            "implements    linalg/1",
            "git+file://",
            "mylab.a.direct.cold",
            "The matrix is too cold.",
        ],
    );
    let old = p.cli(&["modules", "update", id]);
    has(&old, &["1.0.0"]);

    release("1.0.1");
    release("1.1.0");
    release("2.0.0");
    let version = || {
        let f = p.path().join("modules").join(id).join("fem-module.toml");
        let t: toml::Table = std::fs::read_to_string(f).unwrap().parse().unwrap();
        t["module"]["version"].as_str().unwrap().to_string()
    };
    p.cli(&["modules", "update", id, "--dry-run"]);
    assert_eq!(version(), "1.0.0");
    let said = p.cli(&["modules", "update", id, "--allow", "patch"]);
    has(&said, &["1.0.1", "2.0.0 needs --allow major"]);
    assert_eq!(version(), "1.0.1");
    // Minor versions when nothing is said.
    p.cli(&["modules", "update"]);
    assert_eq!(version(), "1.1.0");
    // Changes made here are not undone.
    let f = p.path().join("modules").join(id).join("notes.txt");
    std::fs::write(&f, "mine").unwrap();
    let o = p
        .command(&["modules", "update", "--allow", "major"])
        .output();
    let o = o.unwrap();
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    has(&text(&o), &["were changed since they were installed"]);
    std::fs::remove_file(f).unwrap();
    p.cli(&["modules", "update", "--allow", "major"]);
    assert_eq!(version(), "2.0.0");
}

/// The author signs what the tests said; who trusts the author does not run
/// them again.
#[test]
fn a_signed_attestation_stands_in_for_the_tests() {
    let there = tempfile::tempdir().unwrap();
    let src = solver(there.path(), "1.0.0");
    let dir = src.to_str().unwrap();
    let author = Project::new();
    let key = author.path().join("lab.key");
    let key = key.to_str().unwrap();
    let sign = |more: &[&str]| {
        let args = ["modules", "attest", dir, "--key", key, "--signer", "My lab"];
        let o = author.command(&[&args[..], more].concat()).output();
        o.unwrap()
    };
    // There is nothing to sign before the tests ran.
    assert!(!sign(&["--new-key"]).status.success());
    author.cli(&["conform", dir]);
    let o = sign(if Path::new(key).exists() {
        &[]
    } else {
        &["--new-key"]
    });
    assert!(o.status.success(), "{}", text(&o));
    let a = json(&src.join("attestation.json"));
    let public = a["key"].as_str().unwrap().to_string();

    // Somebody who does not know the key runs the tests.
    let user = Project::new();
    let said = user.cli(&["modules", "add", dir]);
    has(&said, &["My lab"]);
    let lock = |p: &Project| std::fs::read_to_string(p.path().join("modules.lock")).unwrap();
    assert!(!lock(&user).contains("attested_by"));

    let friend = Project::new();
    std::fs::create_dir_all(friend.path().join(".fem")).unwrap();
    let trusted = format!("[signers]\n\"Lab next door\" = \"{public}\"\n");
    std::fs::write(friend.path().join(".fem/trusted-signers.toml"), trusted).unwrap();
    friend.cli(&["modules", "add", dir]);
    has(
        &lock(&friend),
        &["attested_by = \"Lab next door\"", "passed = true"],
    );
    let e1 = with(
        &e1(),
        "use = \"fem.ref.direct@^1\"",
        "use = \"mylab.a.direct@^1\"",
    );
    run(&friend, "e1", &e1);

    // It holds for these files only.
    std::fs::write(src.join("notes.txt"), "new").unwrap();
    let other = Project::new();
    let said = other.cli(&["modules", "add", dir]);
    has(&said, &["attestation"]);
    assert!(!lock(&other).contains("attested_by"));
}

#[test]
fn services_and_benchmarks() {
    let p = Project::new().module("test.op", "postprocessor", SQUARE);
    has(
        &p.cli(&["services"]),
        &["core.linalg.solve", "ext.test.op.double", "test.op@0.1.0"],
    );
    let one = p.cli(&["services", "core.vector.dot"]);
    has(&one, &["core.vector.dot 1.0", "takes"]);
    let lines = p.cli(&["services", "core.vector.dot", "--log", "json"]);
    let one: Value = serde_json::from_str(lines.trim()).unwrap();
    assert_eq!(one["name"], "core.vector.dot");
    let o = p.command(&["services", "no.such"]).output().unwrap();
    assert_eq!(o.status.code(), Some(1));

    let said = p.cli(&["bench", "fem.ref.cg_amg", "--refine", "1", "--repeat", "1"]);
    has(
        &said,
        &[
            "E01_poisson/problem, 128 cells",
            "fem.ref.cg_amg@1.0.0",
            "solve",
            "whole run",
        ],
    );
    let said = p.cli(&["bench", "--refine", "1", "2", "--repeat", "1"]);
    has(&said, &["128 cells", "512 cells"]);
    let o = p.command(&["bench", "no.such"]).output().unwrap();
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
}

/// `[tests] extra` runs after the suite, in the module's folder.
#[test]
fn a_module_brings_its_own_tests() {
    let there = tempfile::tempdir().unwrap();
    let src = solver(there.path(), "1.0.0");
    let p = Project::new();
    let manifest = src.join("fem-module.toml");
    let own = std::fs::read_to_string(&manifest).unwrap();
    let tests = |conformance: &str, script: &str| {
        let t = format!("{own}\n[tests]\nconformance = \"{conformance}\"\nextra = [\"own.sh\"]\n");
        std::fs::write(&manifest, t).unwrap();
        let f = src.join("own.sh");
        std::fs::write(&f, format!("#!/bin/sh\n{script}\n")).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o755)).unwrap();
        let args = ["test", "--conformance", src.to_str().unwrap()];
        p.command(&args).output().unwrap()
    };
    let o = tests("linalg/1", "test -f fem-module.toml && test -x \"$FEM\"");
    assert!(o.status.success(), "{}", text(&o));
    has(&text(&o), &["pass own.sh"]);
    let o = tests("linalg/1", "exit 4");
    assert_eq!(o.status.code(), Some(3), "{}", text(&o));
    has(&text(&o), &["fail own.sh"]);
    let o = tests("mesher/1", "true");
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    has(&text(&o), &["[tests] conformance", "linalg/1"]);
}
