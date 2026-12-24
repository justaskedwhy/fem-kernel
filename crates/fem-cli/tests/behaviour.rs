//! What the kernel does with a problem file around the numbers: related time
//! units, included files, timeouts, the lock file of the first run, boundary
//! points in blocks, and the record of every call.

mod support;

use serde_json::Value;
use support::project::{Project, example, with};

/// u' = 1 s^-1 on a strip, dimensional; u = 0 on both sides.
const HEAT: &str = r#"schema = "fem.problem/1.0"
[units]
system = "si"
[geometry]
shape = "square"
size = ["1 m", "1 m"]
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 3 }
[fields.u]
space = { degree = 1 }
units = "1"
[coefficients]
f = "1 s^-1"
kappa = "1e-3 m^2*s^-1"
[equations]
weak_form = "dt(u)*v*dx + kappa*inner(grad(u), grad(v))*dx = f*v*dx"
[[bc]]
field = "u"
on = ["left", "right"]
value = 0
[initial.u]
value = 0
[time]
end = "6 s"
dt0 = "2 s"
[time_integrator]
use = "fem.ref.bdf@^1"
params = { order = 1 }
[[postprocessor]]
use = "fem.ref.probe@^1"
params = { points = [[0.5, 0.5]] }
[linalg.default]
use = "fem.ref.direct@^1"
"#;

fn probe(report: &Value) -> f64 {
    let all = report["stats"]["scalars"].as_array().expect("scalars");
    let v = &all.last().expect("an output")["values"]["probe.u[0]"];
    v.as_f64().unwrap_or_else(|| panic!("{report:#}"))
}

/// The id of the module of a call on record.
fn module(call: &Value) -> &str {
    let m = call["module"].as_str().unwrap_or_default();
    m.split('@').next().unwrap_or_default()
}

fn run_json(p: &Project, name: &str) -> Value {
    let f = p.path().join("runs").join(name).join("run.json");
    serde_json::from_slice(&std::fs::read(f).unwrap()).unwrap()
}

fn has(said: &str, all: &[&str]) {
    for w in all {
        assert!(said.contains(w), "no {w:?} in\n{said}");
    }
}

/// A time may be in another unit than the end of the run, as long as an
/// exact factor lies between them (P-08).
#[test]
fn times_in_related_units() {
    let p = Project::new();
    let seconds = p.run("s", HEAT);
    assert!(probe(&seconds) > 1.0, "{seconds:#}");
    for (name, end, dt0) in [
        ("ms", "6 s", "2000 ms"),
        ("min", "0.1 min", "2 s"),
        ("both", "6000 ms", "2e-3 ks"),
    ] {
        let t = with(HEAT, "end = \"6 s\"", &format!("end = \"{end}\""));
        let t = with(&t, "dt0 = \"2 s\"", &format!("dt0 = \"{dt0}\""));
        let r = p.run(name, &t);
        let off = (probe(&r) - probe(&seconds)).abs();
        assert!(off < 1e-12, "{name}: {} is off by {off:e}", probe(&r));
    }
    // Output times too.
    let out = "[output]\ntimes = { at = [\"2000 ms\", \"0.1 min\"] }\n[[postprocessor]]";
    p.run("at", &HEAT.replacen("[[postprocessor]]", out, 1));

    // A length is no time.
    let said = p.refused("m", &with(HEAT, "dt0 = \"2 s\"", "dt0 = \"2 m\""));
    has(&said, &["error[units."]);
}

/// Two times whose factor is no exact number of the kernel.
#[test]
fn times_without_an_exact_factor_are_refused() {
    // Without time derivatives the unit of `end` is the unit of the run.
    let load = with(HEAT, "dt(u)*v*dx + ", "");
    let load = with(&load, "[initial.u]\nvalue = 0\n", "");
    let load = with(
        &load,
        "[time_integrator]\nuse = \"fem.ref.bdf@^1\"\nparams = { order = 1 }\n",
        "",
    );
    let odd = with(&load, "dt0 = \"2 s\"", "dt0 = \"2 min^24*s^-23\"");
    let odd = with(&odd, "end = \"6 s\"", "end = \"6 min^-10*s^11\"");
    let said = Project::new().refused("odd", &odd);
    has(
        &said,
        &[
            "error[problem.scale_unrelated]",
            "write both times in the same unit",
        ],
    );
}

#[test]
fn included_files_may_include_others() {
    let p = Project::new();
    let write = |name: &str, text: &str| {
        let f = p.path().join(name);
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(f, text).unwrap();
    };
    let (head, solver) = HEAT.split_at(HEAT.find("[linalg.default]").unwrap());
    let (_, body) = head.split_once('\n').unwrap();
    // The second path counts from the file that names it.
    write(
        "parts/heat.toml",
        &format!("include = [\"more/solver.toml\"]\n{body}"),
    );
    write("parts/more/solver.toml", solver);
    let top = "schema = \"fem.problem/1.0\"\ninclude = [\"parts/heat.toml\"]\n";
    p.run("nested", top);

    // The nearer file wins over the one it includes.
    write(
        "parts/heat.toml",
        &format!(
            "include = [\"more/solver.toml\"]\n{body}[linalg.default]\nuse = \"fem.ref.cg_amg@^1\"\n"
        ),
    );
    let r = p.run("nearer", top);
    let said = serde_json::to_string(&r).unwrap();
    assert!(said.contains("fem.ref.cg_amg"), "{r:#}");

    // A mistake is shown where it is written.
    write("parts/more/solver.toml", &with(solver, "use", "uses"));
    write(
        "parts/heat.toml",
        &format!("include = [\"more/solver.toml\"]\n{body}"),
    );
    let said = p.refused("typo", top);
    has(
        &said,
        &["┌─ parts/more/solver.toml:2:1", "did you mean `use`?"],
    );
    write("parts/more/solver.toml", solver);
    let o = p.fem("set", top, &["--set", "time.dt0=\"2 K\""]);
    has(
        &support::text(&o),
        &["= from the command line: --set time.dt0=\"2 K\""],
    );

    write("parts/more/solver.toml", "include = [\"../heat.toml\"]\n");
    let said = p.refused("round", top);
    has(&said, &["heat.toml", "includes itself"]);
}

/// A slot or a manifest may bound how long a call takes (D-081).
#[test]
fn a_call_that_takes_too_long_ends_the_run() {
    let p = Project::new()
        .module("test.solver", "linalg", "")
        .module("test.slow", "linalg", "");
    // The manifest's own bound, and a module that runs as a T0 command.
    let bound = |id: &str, old: &str, new: &str| {
        let f = p.path().join("modules").join(id).join("fem-module.toml");
        let t = with(&std::fs::read_to_string(&f).unwrap(), old, new);
        std::fs::write(f, t).unwrap();
    };
    bound("test.slow", "license", "timeout = \"300 ms\"\nlicense");
    let f = p.path().join("modules/test.slow/fem-module.toml");
    let t = std::fs::read_to_string(&f).unwrap();
    let at = t.find("tier = ").unwrap();
    std::fs::write(
        &f,
        format!("{}tier = \"T0\"\ncommand = [\"sleep\", \"30\"]\n", &t[..at]),
    )
    .unwrap();

    let slot = "use = \"fem.ref.direct@^1\"";
    // The first test to run builds the modules; that is not to be timed.
    support::modules();
    let start = std::time::Instant::now();
    let said = p.refused("t0", &with(HEAT, slot, "use = \"test.slow@^0.1\""));
    has(
        &said,
        &["error[transport.timeout]", "test.slow", "see: fem explain"],
    );

    let sleepy = "use = \"test.solver@^0.1\"\ntimeout = \"200 ms\"\nparams = { sleep_ms = 30000 }";
    let said = p.refused("t1", &with(HEAT, slot, sleepy));
    has(&said, &["error[transport.timeout]", "test.solver"]);
    // The slot counts more than the manifest.
    let longer = "use = \"test.slow@^0.1\"\ntimeout = \"100 ms\"";
    p.refused("slot", &with(HEAT, slot, longer));
    assert!(start.elapsed().as_secs() < 25, "it waited for the module");

    let said = p.refused(
        "unit",
        &with(HEAT, slot, &format!("{slot}\ntimeout = \"3 m\"")),
    );
    has(&said, &["timeout"]);
}

/// The first run writes down every module it used; a run in dev mode
/// leaves out the ones under development.
#[test]
fn the_first_run_locks_its_modules() {
    let p = Project::new().module("test.solver", "linalg", "");
    let lock = p.path().join("modules.lock");
    std::fs::write(p.path().join("p.toml"), HEAT).unwrap();
    p.cli(&["run", "p.toml"]);
    let first = std::fs::read_to_string(&lock).unwrap();
    let all = [
        "fem.ref.box_mesher",
        "fem.ref.bdf",
        "fem.ref.probe",
        "fem.ref.direct",
    ];
    has(&first, &all);
    assert!(!first.contains("fem.ref.cg_amg"), "{first}");
    p.cli(&["run", "p.toml"]);
    assert_eq!(first, std::fs::read_to_string(&lock).unwrap());

    std::fs::remove_file(&lock).unwrap();
    p.run(
        "dev",
        &with(
            HEAT,
            "use = \"fem.ref.direct@^1\"",
            "use = \"test.solver@^0.1\"",
        ),
    );
    let dev = std::fs::read_to_string(&lock).unwrap_or_default();
    assert!(!dev.contains("test.solver"), "{dev}");
}

/// A bc module that takes few cells at once gets its points in blocks.
#[test]
fn boundary_points_come_in_blocks() {
    let p = Project::new().module("test.bc", "bc", "").module(
        "test.bc_few",
        "bc",
        "[capabilities]\nmax_cells = 2\n",
    );
    let e1 = example("E01_poisson/problem.toml");
    let e1 = &e1[..e1.find("[expect.conv").unwrap()];
    let values = |name: &str, id: &str| {
        let own = format!("use = \"{id}@^0.1\"\nparams = {{ scale = 1 }}");
        p.run(name, &with(e1, "value = 0", &own));
        let run = run_json(&p, name);
        let calls = run["calls"].as_array().unwrap();
        let own = |c: &&Value| module(c) == id && c["method"] == "run:values";
        (calls.iter().filter(own).count(), p.field(name, "u"))
    };
    let (one, u) = values("whole", "test.bc");
    let (many, same) = values("blocks", "test.bc_few");
    assert!(one >= 1 && many > 4 * one, "{one} and {many} calls");
    assert_eq!(u, same);
}

/// The defaults in the schema are the ones the kernel takes: they are what
/// run.json records, and a file that spells them out gives the same run.
#[test]
fn the_schema_has_the_defaults_of_the_kernel() {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../schemas/problem/1.0.json"
    );
    let schema: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    // The definition of a table of the file, such as `runtime`.
    let table = |name: &str| {
        let to = schema["properties"][name]["$ref"].as_str().unwrap();
        &schema["$defs"][to.rsplit('/').next().unwrap()]["properties"]
    };
    let p = Project::new();
    p.run("plain", HEAT);
    let mut checked = 0;
    for s in run_json(&p, "plain")["settings"].as_array().unwrap() {
        if s["source"] != "default" || s["value"].is_null() {
            continue;
        }
        let key = s["key"].as_str().unwrap();
        let (t, k) = key.split_once('.').unwrap();
        assert_eq!(table(t)[k]["default"], s["value"], "{key}");
        checked += 1;
    }
    assert!(checked >= 15, "{checked} settings");

    // Every default of a table, as lines of a problem file. JSON strings,
    // numbers and lists of nothing are TOML as well.
    let lines = |name: &str| {
        let all = table(name).as_object().unwrap().iter();
        let all = all.filter_map(|(k, v)| Some(format!("{k} = {}\n", v.get("default")?)));
        all.collect::<String>()
    };
    // `start` is a time, and this problem has units.
    let time = lines("time").replace("start = 0\n", "start = \"0 s\"\n");
    let spelled = with(HEAT, "[time]\n", &format!("[time]\n{time}"))
        + &["output", "checkpoint", "space", "mesh", "failure"]
            .map(|t| format!("[{t}]\n{}", lines(t)))
            .concat();
    p.run("spelled", &spelled);
    assert_eq!(p.field("plain", "u"), p.field("spelled", "u"));
}

/// run.json tells of each call which module ran, with what.
#[test]
fn every_call_is_on_record() {
    let p = Project::new().module("test.solver", "linalg", "");
    let own = "use = \"test.solver@^0.1\"\nparams = { seed = 7 }";
    p.run("a", &with(HEAT, "use = \"fem.ref.direct@^1\"", own));
    let run = run_json(&p, "a");
    let calls = run["calls"].as_array().unwrap();
    assert!(calls.len() > 8, "{} calls", calls.len());
    for c in calls {
        for k in ["call", "module", "method", "duration_s", "ok"] {
            assert!(!c[k].is_null(), "no {k} in {c:#}");
        }
    }
    let solve = calls
        .iter()
        .find(|c| module(c) == "test.solver" && c["method"] == "run:solve");
    let solve = solve.unwrap_or_else(|| panic!("no solve in {calls:#?}"));
    assert_eq!(solve["seeds"]["seed"], 7, "{solve:#}");
    assert!(
        solve["manifest_hash"]
            .as_str()
            .is_some_and(|h| h.len() > 32),
        "{solve:#}"
    );
    assert!(
        solve["peak_memory"].as_u64().is_some_and(|b| b > 100_000),
        "{solve:#}"
    );
    assert!(
        !solve["inputs"].as_object().unwrap().is_empty(),
        "{solve:#}"
    );
}

/// A command that does not start is a line in a manifest to look at.
#[test]
fn a_module_that_does_not_start_shows_its_line() {
    let p = Project::new().module("test.solver", "linalg", "");
    let f = p.path().join("modules/test.solver/fem-module.toml");
    let t = std::fs::read_to_string(&f).unwrap();
    let at = t.find("command = ").unwrap();
    std::fs::write(&f, format!("{}command = [\"./not_there\"]\n", &t[..at])).unwrap();
    let said = p.refused("a", &with(HEAT, "fem.ref.direct@^1", "test.solver@^0.1"));
    has(
        &said,
        &[
            "error[transport.spawn]",
            "not_there",
            "test.solver/fem-module.toml:11",
        ],
    );
}

/// `--module-dir` counts from where `fem` runs.
#[test]
fn a_module_dir_counts_from_here() {
    let p = Project::new().module("test.solver", "linalg", "");
    std::fs::rename(p.path().join("modules"), p.path().join("mine")).unwrap();
    std::fs::create_dir(p.path().join("sub")).unwrap();
    let text = with(HEAT, "fem.ref.direct@^1", "test.solver@^0.1");
    std::fs::write(p.path().join("sub/p.toml"), text).unwrap();
    p.cli(&[
        "run",
        "sub/p.toml",
        "--project",
        "sub",
        "--dev",
        "--module-dir",
        "mine",
    ]);
}
