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

const PAST: &str = r#"
[[provides.service]]
name = "ext.ID.past"
version = "1.0"
outputs = { memory = "Vector" }
[[provides.operator]]
name = "past"
class = "time.memory.exponential"
args = [{ shape = "scalar", units = "1" }, { shape = "scalar", units = "s^-1" }]
result = { shape = "scalar", units = "s" }
eval_service = "ext.ID.past"
[requires.services]
"core.history.times" = "^1"
"core.history.combine" = "^1"
"core.history.close" = "^1"
"#;

/// A strip without gradients: every value is that of one equation in time.
fn flat(form: &str, more: &str) -> String {
    let own = with(
        HEAT,
        "dt(u)*v*dx + kappa*inner(grad(u), grad(v))*dx = f*v*dx",
        form,
    );
    let own = with(
        &own,
        "[[bc]]\nfield = \"u\"\non = [\"left\", \"right\"]\nvalue = 0\n",
        "",
    );
    let own = with(
        &own,
        "[coefficients]",
        "[coefficients]\nc = \"0.3 s^-1\"\nq = \"0.2 s^-2\"",
    );
    format!("{own}\n[[service_provider]]\nuse = \"test.past@^0.1\"\n{more}")
}

/// `u' + q * integral of exp(-c (t - s)) u(s) ds = f`, backward Euler and the
/// trapezoidal rule.
fn by_hand(steps: usize, dt: f64) -> f64 {
    let (c, q) = (0.3, 0.2);
    let mut u = vec![0.0];
    for n in 1..=steps {
        let e = |k: usize| (-c * dt * (n - k) as f64).exp();
        let mut past = 0.5 * dt * e(0) * u[0];
        past += (1..n).map(|k| dt * e(k) * u[k]).sum::<f64>();
        let last = u[n - 1];
        u.push((last + dt * (1.0 - q * past)) / (1.0 + 0.5 * q * dt * dt));
    }
    u[steps]
}

/// An operator of the class time acts on the accepted states (D-139): the
/// kernel keeps them and the module weighs them, also after a restart.
#[test]
fn a_time_operator_sees_the_history_of_its_field() {
    let manifest = PAST.replace("ID", "test.past");
    let p = Project::new().module("test.past", "postprocessor", &manifest);
    let own = flat("dt(u)*v*dx + q*past(u, c)*v*dx = f*v*dx", "");
    let whole = p.run("whole", &own);
    let want = by_hand(3, 2.0);
    assert!(
        (probe(&whole) - want).abs() < 1e-10,
        "{} {want}",
        probe(&whole)
    );

    // Another name for it, and a sign.
    let sign = own.replace("past(u, c)", "Ψ(u, c)");
    let sign = format!("{sign}\n[operators]\n\"Ψ\" = \"test.past:past\"\n");
    assert_eq!(probe(&p.run("sign", &sign)), probe(&whole));

    // The history is in the checkpoint.
    let kept = format!("{own}\n[checkpoint]\nevery = {{ every_steps = 2 }}\n");
    p.run("kept", &kept);
    let o = p.fem("rest", &kept, &["--resume", "kept"]);
    assert!(o.status.success(), "{}", support::text(&o));
    let steps = |name: &str| {
        let r = run_json(&p, name);
        let calls = r["calls"].as_array().expect("calls").iter();
        calls.filter(|c| c["method"] == "run:step").count()
    };
    assert_eq!((steps("kept"), steps("rest")), (3, 1));
    assert_eq!(p.field("rest", "u"), p.field("whole", "u"));
}

#[test]
fn a_time_operator_needs_a_field_and_time_steps() {
    let manifest = PAST.replace("ID", "test.past");
    let p = Project::new().module("test.past", "postprocessor", &manifest);
    let own = flat("dt(u)*v*dx + q*past(2*u, c)*v*dx = f*v*dx", "");
    has(
        &p.refused("no-field", &own),
        &[
            "form.time_term",
            "test.past:past acts on the history of an unknown field",
        ],
    );
    let own = flat("dt(u)*v*dx + q*past(u, c)*v*dx = f*v*dx", "");
    let own = with(
        &own,
        "\n[[service_provider]]\nuse = \"test.past@^0.1\"\n",
        "",
    );
    has(
        &p.refused("no-module", &own),
        &[
            "plan.service_missing",
            "[[service_provider]]",
            "test.past@^0.1",
        ],
    );
}

/// Two modules with an operator of one name: the weak form says which.
#[test]
fn an_operator_name_of_two_modules_is_ambiguous() {
    let p = Project::new()
        .module(
            "test.past",
            "postprocessor",
            &PAST.replace("ID", "test.past"),
        )
        .module(
            "other.past",
            "postprocessor",
            &PAST.replace("ID", "other.past"),
        );
    let own = flat("dt(u)*v*dx + q*past(u, c)*v*dx = f*v*dx", "");
    has(
        &p.refused("two", &own),
        &[
            "error[plan.operator_ambiguous]",
            "two modules provide the operator `past`",
            "= other.past:past   (class time.memory.exponential)",
            "= test.past:past    (class time.memory.exponential)",
            "[operators]\n",
            "past   = \"other.past:past\"",
            "past_t = \"test.past:past\"",
        ],
    );
    let named = format!("{own}\n[operators]\npast = \"test.past:past\"\n");
    p.run("named", &named);
    let wrong = format!("{own}\n[operators]\npast = \"test.past:pats\"\n");
    has(
        &p.refused("wrong", &wrong),
        &["form.unknown_op", "did you mean `test.past:past`?"],
    );
    let shadow = format!("{own}\n[operators]\ngrad = \"test.past:past\"\n");
    has(
        &p.refused("shadow", &shadow),
        &["grad is a built-in operator already"],
    );
    let l = p.cli(&["modules", "list", "--class", "time.memory"]);
    has(
        &l,
        &[
            "test.past:past",
            "other.past:past",
            "time.memory.exponential",
        ],
    );
}

/// E1 with this solver from the test modules, on a coarse mesh.
fn solver(params: &str) -> (Project, String) {
    let e1 = example("E01_poisson/problem.toml");
    let e1 = &e1[..e1.find("[expect.convergence]").unwrap()];
    let own = format!("use = \"test.solver@^0.1\"\nparams = {params}");
    let p = Project::new().module("test.solver", "linalg", "");
    (p, with(e1, "use = \"fem.ref.direct@^1\"", &own))
}

/// What `fem` with these arguments says, and its exit code.
fn says(p: &Project, name: &str, problem: &str, args: &[&str]) -> (String, i32) {
    let o = p.fem(name, problem, args);
    (support::text(&o), o.status.code().unwrap_or(-1))
}

/// A step above the limit of an explicit integrator ends the run, and the
/// step it proposes works (D-141).
#[test]
fn a_step_that_is_too_large_is_named_with_one_that_works() {
    let p = Project::new();
    let e7 = example("E07_elastic_wave/central_difference.toml");
    let e7 = &e7[..e7.find("[expect.exact]").unwrap()];
    let e7 = with(e7, "cells = 16", "cells = 6");
    let e7 = with(&e7, "end = 0.5", "end = 6");
    let (said, code) = says(&p, "a", &with(&e7, "dt0 = 0.002", "dt0 = 0.06"), &[]);
    assert_eq!(code, 3, "{said}");
    has(
        &said,
        &["error[step.unstable]", "take dt0 below", "implicit"],
    );
    let at = said.find("take dt0 below about ").unwrap() + "take dt0 below about ".len();
    let dt: f64 = said[at..]
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(dt > 0.01 && dt < 0.06, "{dt}");
    p.run("b", &with(&e7, "dt0 = 0.002", &format!("dt0 = {dt}")));
    // Without the check the numbers go on until they are no longer finite.
    let far = with(&e7, "dt0 = 0.002", "dt0 = 0.06");
    let (said, _) = says(&p, "c", &far, &["--validate", "off"]);
    assert!(!said.contains("step.unstable"), "{said}");
}

/// The first number that is not finite has a name (D-141).
#[test]
fn a_number_that_is_not_finite_is_traced_to_its_source() {
    let p = Project::new();
    let log = "f = { expr = \"log(1 - t/4)\", units = \"s^-1\" }";
    let said = p.refused("a", &with(HEAT, "f = \"1 s^-1\"", log));
    has(
        &said,
        &["[assembly.nonfinite]", "the coefficient f is -inf at x = ["],
    );
    let (p, own) = solver("{ nan = true }");
    let said = p.refused("a", &own);
    has(
        &said,
        &["error[linalg.singular]", "linalg.default gave NaN"],
    );
}

/// `--validate`: strict sees a solver that is a little wrong (D-137).
#[test]
fn strict_validation_checks_the_residuals() {
    let (p, own) = solver("{ times = 1.001 }");
    p.run("a", &own);
    let (said, code) = says(&p, "b", &own, &["--validate", "strict"]);
    assert_eq!(code, 3, "{said}");
    has(&said, &["error[linalg.residual]", "--validate strict"]);
    // Also as a key; the right solver passes.
    let right = with(&own, "times = 1.001", "seed = 1");
    let right = format!("{right}\n[diagnostics]\nvalidate = \"strict\"\n");
    p.run("c", &right);
}

/// A module that stops leaves its last call behind (D-141).
#[test]
fn the_call_in_which_a_module_stopped_can_be_made_again() {
    let (p, own) = solver("{ crash_on = \"solve\" }");
    let (said, code) = says(&p, "a", &own, &[]);
    assert_eq!(code, 3, "{said}");
    has(
        &said,
        &["error[transport.closed]", "exit code 9", "fem replay"],
    );
    let said = p.cli(&["replay", "runs/a"]);
    has(
        &said,
        &["fails", "solve of test.solver@0.1.0", "0 of 1 calls differ"],
    );
    let said = p.cli(&["diagnose", "runs/a"]);
    has(
        &said,
        &[
            "module_failed (exit code 3)",
            "[transport.closed]",
            "usual causes",
            "fem replay",
            "fem explain transport.closed",
        ],
    );
    // The module is well again, and says that it was not set up: only the
    // last call was kept.
    let f = p.path().join("runs/a/bad/calls.jsonl");
    let kept = std::fs::read_to_string(&f).unwrap();
    std::fs::write(&f, kept.replace("\"crash_on\":\"solve\"", "\"seed\":1")).unwrap();
    let o = p.command(&["replay", "runs/a"]).output().unwrap();
    assert_eq!(o.status.code(), Some(5), "{}", support::text(&o));
    has(&support::text(&o), &["DIFFERS", "solve before setup"]);
}

/// `--keep-intermediates` keeps every call, and `fem replay` gets the same
/// numbers from them, services included.
#[test]
fn a_run_that_keeps_its_calls_can_be_replayed() {
    let p = Project::new();
    let o = p.fem("a", HEAT, &["--keep-intermediates"]);
    assert!(o.status.success(), "{}", support::text(&o));
    let said = p.cli(&["replay", "runs/a"]);
    has(&said, &["same", "step of fem.ref.bdf", "0 of "]);
    assert!(!said.contains("DIFFERS"), "{said}");
    let mesh = p.cli(&["replay", "runs/a", "--stage", "mesh"]);
    has(&mesh, &["generate of fem.ref.box_mesher", "0 of 1 calls"]);
    let services = run_json(&p, "a")["calls"].as_array().unwrap().clone();
    let services = services.iter().filter(|c| c["provider"] == "kernel");
    let mut n = 0;
    for s in services {
        assert!(s["version"].is_string(), "{s:#}");
        n += 1;
    }
    assert!(n > 0, "no service calls on record");

    // Another run keeps nothing, and says what to do.
    p.run("b", HEAT);
    let o = p.command(&["replay", "runs/b"]).output().unwrap();
    has(
        &support::text(&o),
        &["kept no calls", "--keep-intermediates"],
    );
}

/// A field that nothing holds is seen before the run, and the warning can be
/// allowed (D-141).
#[test]
fn a_free_field_is_warned_about_unless_allowed() {
    let (p, own) = solver("{ seed = 1 }");
    let hold = "on = [\"left\", \"right\", \"bottom\", \"top\"]\nvalue = 0\n";
    let free = with(&own, &format!("[[bc]]\nfield = \"u\"\n{hold}"), "");
    let warned = |problem: &str| {
        let o = p.check(problem);
        support::text(&o)
    };
    let said = warned(&free);
    has(&said, &["warning[plan.free_motion]", "nothing holds u"]);
    let allow = |code: &str| format!("{free}\n[diagnostics]\nallow = [\"{code}\"]\n");
    let said = warned(&allow("plan.free_motion"));
    assert!(!said.contains("free_motion"), "{said}");
    has(
        &warned(&allow("plan.free_moton")),
        &["error[plan.bad_value]", "did you mean \"plan.free_motion\""],
    );
    // A term with the value of u, or a boundary, holds it.
    assert!(!warned(&own).contains("free_motion"));
    let robin = with(&free, "= f*v*dx", "+ u*v*ds(\"left\") = f*v*dx");
    assert!(!warned(&robin).contains("free_motion"));

    // One direction of a body.
    let e7 = example("E07_elastic_wave/central_difference.toml");
    let body = &e7[..e7.find("[expect.exact]").unwrap()];
    let body = with(body, "rho*dot(dt2(u), v)*dx + ", "");
    let body = with(&body, "\"bottom\", \"top\"", "\"left\", \"right\"");
    let body = with(&body, "component = 1", "component = 0");
    let part = |from: &str, to: &str| {
        let (a, b) = (body.find(from).unwrap(), body.find(to).unwrap());
        (a, b)
    };
    let (a, b) = part("[initial.u]", "[linalg.default]");
    let still = format!("{}{}", &body[..a], &body[b..]);
    has(&warned(&still), &["a shift of u in y (component 1)"]);
}

/// Newton says how it went and what may help (D-141).
#[test]
fn newton_that_gets_nowhere_shows_its_history() {
    let p = Project::new();
    let e1 = example("E01_poisson/problem.toml");
    let e1 = &e1[..e1.find("[expect.convergence]").unwrap()];
    // u^2 + 1 has no zero.
    let form = "0.001*inner(grad(u), grad(v))*dx + (u^2 + 1)*v*dx = 0";
    let said = p.refused("a", &with(e1, "inner(grad(u), grad(v))*dx = f*v*dx", form));
    has(&said, &["error[nonlinear.", "residual", "line_search"]);
}

/// `fem check` says what the run will hold, and a budget that is too small
/// for the solve is found there (Check 14).
#[test]
fn the_memory_is_estimated_before_the_run() {
    let p = Project::new();
    let said = support::text(&p.check(HEAT));
    has(&said, &["memory: about ", "cells and ", "each time step"]);
    let e1 = example("E01_poisson/problem.toml");
    let (said, code) = says(&p, "small", &e1, &["--mem", "100K"]);
    assert_eq!(code, 4, "{said}");
    has(&said, &["error[plan.budget]", "for its 4225 unknowns"]);
    // The first unknowns are those of 64 x 64 squares cut in two.
    let one = &e1[..e1.find("[expect.convergence]").unwrap()];
    let r = p.run("one", &with(one, "cells = 4", "cells = 16"));
    let plan = p.path().join("runs/one/plan.json");
    let plan: Value = serde_json::from_slice(&std::fs::read(plan).unwrap()).unwrap();
    let e = &plan["memory"]["estimate"];
    assert_eq!(e["dofs"], r["stats"]["dofs"], "{e}");
    let (a, b) = (e["nnz"].as_f64().unwrap(), &r["stats"]["nnz"]);
    let b = b.as_f64().unwrap();
    assert!((a / b - 1.0).abs() < 0.2, "{a} {b}");
    // The solver says what it needs itself.
    let solver = e["solver"]["bytes"].as_u64().or(e["solver"].as_u64());
    assert!(solver.is_some_and(|n| n > 10_000), "{e}");
}

/// The user's cantilever: plane strain with a body load, held on the left.
const CANTILEVER: &str = r#"schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "rectangle"
size = [10.0, 1.0]
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cell = "quad", cells = [160, 16] }
[fields.u]
space = { degree = 2, components = 2 }
units = "1"
[coefficients]
mu = 1.0
lam = 1.0
q = { expr = ["0", "-1"] }
[equations]
weak_form = "2*mu*inner(sym(grad(u)), sym(grad(v)))*dx + lam*tr(grad(u))*tr(grad(v))*dx = dot(q, v)*dx"
[[bc]]
field = "u"
on = "left"
value = { expr = ["0", "0"] }
[linalg.default]
use = "fem.ref.direct@^1"
"#;

/// A linear problem is solved once, with no Newton iteration whose tolerance
/// round-off could keep it from (D-152).
#[test]
fn a_linear_problem_is_solved_once() {
    let p = Project::new();
    // More than twice as strict as what this one can reach.
    let strict = format!("{CANTILEVER}[nonlinear]\nrtol = 1e-10\n");
    let (said, code) = says(&p, "direct", &strict, &[]);
    assert_eq!(code, 0, "{said}");
    has(
        &said,
        &["linear: 1 solve", "21186 unknowns", "[nonlinear.unused]"],
    );
    assert!(!said.contains("Newton"), "{said}");
    // The deflection of a beam with shear, within 2 %.
    let u = p.field("direct", "u_nodes");
    let least = u.iter().copied().fold(f64::INFINITY, f64::min);
    assert!((least / -5666.6 - 1.0).abs() < 0.02, "{least}");
    let report = run_json(&p, "direct");
    let solves = report["calls"].as_array().unwrap().iter();
    let solves = solves.filter(|c| c["method"] == "solve" || c["operation"] == "solve");
    assert_eq!(solves.count(), 1);
}

/// The defaults of the reference solvers reach their tolerance on more than
/// 20 thousand unknowns of elasticity (D-152).
#[test]
fn the_solvers_reach_their_default_tolerances() {
    let p = Project::new();
    let amg = with(CANTILEVER, "fem.ref.direct@^1", "fem.ref.cg_amg@^1");
    let r = p.run("amg", &amg);
    let text = r["linalg"].to_string();
    assert!(
        text.contains("CG, AMG") && !text.contains("GMRES"),
        "{text}"
    );
    let load = "q = { expr = [\"0\", \"-1\"] }\n";
    let form = CANTILEVER.lines().find(|l| l.starts_with("weak_form"));
    let modes = with(&with(CANTILEVER, load, ""), "[equations]\n", "");
    let modes = with(
        &modes,
        form.unwrap(),
        "[eigen]\nnev = 4\nb = \"dot(u, v)*dx\"\na = \"2*mu*inner(sym(grad(u)), sym(grad(v)))*dx + lam*tr(grad(u))*tr(grad(v))*dx\"",
    );
    let modes = format!("{modes}[linalg.eigen]\nuse = \"fem.ref.eigen@^1\"\n");
    let (said, code) = says(&p, "modes", &modes, &[]);
    assert_eq!(code, 0, "{said}");
    has(&said, &["0.0002711", "0.0097"]);
}

/// Newton that can get no further because of round-off is done, and says so
/// (D-152).
#[test]
fn newton_ends_at_round_off() {
    let p = Project::new();
    let e9 = example("E09_nonlinear_diffusion/problem.toml");
    let e9 = &e9[..e9.find("[expect").unwrap()];
    let strict = format!("{e9}\n[nonlinear]\nrtol = 1e-30\natol = 1e-300\nmax_iterations = 30\n");
    let (said, code) = says(&p, "strict", &strict, &[]);
    assert_eq!(code, 0, "{said}");
    has(&said, &["warning[nonlinear.round_off]", "rtol"]);
}

/// A run that would not fit is stopped with a report, not killed (D-153).
#[test]
fn a_run_stops_at_its_memory_budget() {
    let p = Project::new();
    let (said, code) = says(&p, "tight", CANTILEVER, &["--mem", "25M"]);
    assert_eq!(code, 4, "{said}");
    has(
        &said,
        &[
            // Before the run ...
            "warning[memory.high]: the run will hold about ",
            // ... and in it.
            "error[run.memory_exceeded]: the run was stopped: it held ",
            "help: raise --mem",
            "out_of_memory: ",
        ],
    );
    let dir = p.path().join("runs/tight");
    let r: Value =
        serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
    assert!(r["memory"]["process_peak"].as_u64() > r["memory"]["budget"].as_u64());
    assert_eq!(run_json(&p, "tight")["exit_code"], 4);
    assert!(!dir.join("running.json").exists());
    let said = p.cli(&["diagnose", "runs/tight"]);
    has(
        &said,
        &["[run.memory_exceeded]", "fem explain run.memory_exceeded"],
    );

    // One that the system killed could not say anything: what it left does.
    let killed = p.path().join("runs/killed");
    std::fs::create_dir(&killed).unwrap();
    std::fs::copy(dir.join("log.jsonl"), killed.join("log.jsonl")).unwrap();
    let left = r#"{"pid": 4194305, "node": "solve", "stage": "solve", "held": 3221225472, "budget": 4294967296}"#;
    std::fs::write(killed.join("running.json"), left).unwrap();
    let said = p.cli(&["diagnose", "runs/killed"]);
    let seen = "probably out of memory: the run was last seen in \"solve\", with 3072 MiB";
    has(&said, &[seen, "smaller --mem"]);
}

/// The mesher says itself, without a mesh, which of its params do not fit
/// the geometry (D-154).
#[test]
fn a_cell_that_does_not_fit_the_shape_is_found_by_check() {
    let p = Project::new();
    let cube = with(CANTILEVER, "\"rectangle\"\nsize = [10.0, 1.0]", "\"cube\"");
    let cube = with(&cube, "[160, 16]", "4").replace("components = 2", "components = 3");
    let cube = cube.replace("[\"0\", ", "[\"0\", \"0\", ");
    let o = p.check(&cube);
    let said = support::text(&o);
    assert_eq!(o.status.code(), Some(1), "{said}");
    has(
        &said,
        &[
            "error[plan.bad_value]",
            "quad does not fit a 3D shape",
            "tet or hex",
            "params = {",
        ],
    );
    let o = p.check(&with(&cube, "\"quad\"", "\"hex\""));
    assert!(o.status.success(), "{}", support::text(&o));
}

/// Values that are the same everywhere need no mesh to disagree (Check 10).
#[test]
fn a_start_that_contradicts_the_boundary_is_found_by_check() {
    let p = Project::new();
    let e6 = example("E06_heat/problem.toml");
    let expr = "value = { expr = \"sin(pi*x)*sin(pi*y)\" }";
    let wrong = with(&e6, expr, "value = 2");
    let said = support::text(&p.check(&wrong));
    has(
        &said,
        &[
            "[plan.initial_conditions]",
            "u is 0 here",
            "[initial] says 2",
        ],
    );
    // Only the mesh can say where the sides are.
    assert!(p.check(&e6).status.success());
}

/// What a module in a process reads is made in shared memory (D-055), and
/// its inputs are leased while it runs (D-064) without a lease left over.
#[test]
fn objects_for_processes_are_shared_from_the_start() {
    let p = Project::new().module("test.writer", "writer", "");
    let e1 = example("E01_poisson/problem.toml");
    let e1 = &e1[..e1.find("[expect.convergence]").unwrap()];
    let own = format!("{e1}\n[[writer]]\nuse = \"test.writer@^0.1\"\n");
    let r = p.run("a", &own);
    let plan = p.path().join("runs/a/plan.json");
    let plan: Value = serde_json::from_slice(&std::fs::read(plan).unwrap()).unwrap();
    assert_eq!(
        plan["memory"]["shared"],
        serde_json::json!(["derived", "node_fields", "output_mesh"])
    );
    let warned = r["warnings"].to_string();
    assert!(!warned.contains("lease"), "{warned}");
}

/// `[adapt]`: solve, estimate, split the worst cells, and again.
const PEAK: &str = r#"schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "square"
size = [1, 1]
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 4 }
[fields.u]
space = { degree = 1 }
units = "1"
[equations]
weak_form = "inner(grad(u), grad(v))*dx = f*v*dx"
[coefficients]
f = { expr = "exp(-200*((x - 0.2)^2 + (y - 0.2)^2))" }
[[bc]]
field = "u"
on = ["left", "right", "bottom", "top"]
value = 0
[linalg.default]
use = "fem.ref.direct@^1"
[[postprocessor]]
use = "fem.ref.zz@^1"
[adapt]
levels = 5
"#;

#[test]
fn adaptive_meshes_stop_where_they_are_told() {
    let p = Project::new();
    let meshes = |r: &Value| r["stats"]["adapt"].as_array().unwrap().clone();
    let cells = |r: &Value| -> Vec<u64> {
        let all = meshes(r);
        all.iter().map(|m| m["cells"].as_u64().unwrap()).collect()
    };
    let all = p.run("all", PEAK);
    let n = cells(&all);
    assert_eq!(n.len(), 5, "{all:#}");
    assert!(n[0] == 16 && n.windows(2).all(|w| w[0] < w[1]), "{n:?}");
    let e: Vec<f64> = meshes(&all)
        .iter()
        .map(|m| m["estimate"].as_f64().unwrap())
        .collect();
    assert!(e[4] < 0.5 * e[1], "{e:?}");
    // The output is that of the last mesh, with the estimate of its cells.
    let shown = p.field("all", "zz_u_indicator");
    assert_eq!(shown.len() as u64, n[4]);
    let sum = shown.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!((sum - e[4]).abs() < 1e-12, "{sum} {e:?}");
    // Enough cells, or a small enough error, end it earlier.
    let limit = format!("levels = 5\nmax_cells = {}", n[2]);
    let few = p.run("few", &with(PEAK, "levels = 5", &limit));
    assert_eq!(cells(&few), n[..3]);
    let near = format!("levels = 5\ntolerance = {}", 1.001 * e[3]);
    let near = p.run("near", &with(PEAK, "levels = 5", &near));
    assert_eq!(cells(&near), n[..4]);
    // Every cell in every step: theta = 1.
    let whole = "levels = 3\n[adapt.refine]\nuse = \"fem.ref.refine@^1\"\nparams = { theta = 1.0 }";
    let whole = p.run("whole", &with(PEAK, "levels = 5", whole));
    assert_eq!(cells(&whole), [16, 64, 256]);
}

#[test]
fn adapt_says_what_it_needs() {
    let p = Project::new();
    let zz = "[[postprocessor]]\nuse = \"fem.ref.zz@^1\"\n";
    let none = p.refused("none", &with(PEAK, zz, ""));
    has(
        &none,
        &[
            "plan.missing_key",
            "says where the error is large",
            "fem.ref.zz",
        ],
    );
    let name = with(PEAK, "levels = 5", "levels = 5\nindicator = \"probe\"");
    has(&p.refused("name", &name), &["called probe", "these do: zz"]);
    let field = with(PEAK, "levels = 5", "levels = 5\nfield = \"w\"");
    has(
        &p.refused("field", &field),
        &["plan.unknown_field", "w is not an unknown field"],
    );
    let vary = "[expect.convergence]\nquantity = \"error.l2\"\nrate = { value = 2, tol = 1 }\n\
                [expect.exact]\nu = { expr = \"0\" }\n";
    let refine = format!(
        "{PEAK}{}",
        with(vary, "quantity", "vary = \"mesh.refine\"\nquantity")
    );
    has(&p.refused("vary", &refine), &["already changes the mesh"]);
    let adapt = with(vary, "quantity", "vary = \"adapt\"\nquantity");
    let bare = with(PEAK, "[adapt]\nlevels = 5\n", "");
    has(
        &p.refused("bare", &format!("{bare}{adapt}")),
        &["needs an [adapt] table"],
    );
    let both = with(&adapt, "quantity", "levels = 3\nquantity");
    has(
        &p.refused("both", &format!("{PEAK}{both}")),
        &["give its levels instead"],
    );
}

/// E1 on a square of `cells` by `cells` quads, or on what `tiles` makes of
/// them; the errors only have to be numbers.
fn e1_on(cells: u32, more: &str) -> String {
    let e1 = example("E01_poisson/problem.toml");
    let e1 = with(
        &e1,
        "cells = 4, cell = \"tri\"",
        &format!("cells = {cells}, cell = \"quad\""),
    );
    let e1 = &e1[..e1.find("[expect.convergence]").unwrap()];
    format!(
        "{e1}[expect]\n\"error.l2\" = {{ value = 0.0, atol = 1.0 }}\n\
         \"error.h1\" = {{ value = 0.0, atol = 1.0 }}\n{more}"
    )
}

const TILES: &str = "[[mesh_transform]]\nuse = \"test.tiles@^0.1\"\n";

/// The two errors of [`e1_on`], H1 first.
fn errors(p: &Project, name: &str, problem: &str) -> [f64; 2] {
    p.run(name, problem);
    let r = std::fs::read(p.path().join("runs").join(name).join("run.json")).unwrap();
    let r: Value = serde_json::from_slice(&r).unwrap();
    [0, 1].map(|k| r["expect"][k]["value"].as_f64().unwrap())
}

#[test]
fn polygons_of_any_length_make_a_mesh() {
    let takes = "[capabilities]\npolytopes = true\nmax_order = 4\n";
    let p = Project::new()
        .module("test.tiles", "mesh_transform", "")
        .module("test.nodal", "element", takes)
        .module(
            "test.nodal_not",
            "element",
            "[capabilities]\nmax_order = 4\n",
        )
        .module(
            "test.least",
            "quadrature",
            "[capabilities]\nmax_degree = 9\n",
        );
    // Cells with 4, 5, 6 and 8 sides converge like quadrilaterals.
    let [a, b] = [8, 16].map(|n| errors(&p, &format!("tiles{n}"), &e1_on(n, TILES)));
    let rate = [0, 1].map(|k| (a[k] / b[k]).log2());
    assert!((rate[1] - 2.0).abs() < 0.1, "{rate:?} from {a:?} and {b:?}");
    assert!((rate[0] - 1.0).abs() < 0.1, "{rate:?} from {a:?} and {b:?}");
    let files = p.path().join("runs/tiles8/output");
    assert!(std::fs::read_dir(files).unwrap().count() > 0);

    // The same functions from a module, with the rules of the reference one.
    let own = |id: &str| {
        let element =
            format!("degree = 1, element = \"{id}@^0.1\", quadrature = \"fem.ref.gauss@^1\" }}");
        with(&e1_on(8, TILES), "degree = 1 }", &element)
    };
    let x = errors(&p, "module", &own("test.nodal"));
    for k in [0, 1] {
        assert!((x[k] - a[k]).abs() < 1e-6 * a[k], "{x:?} and {a:?}");
    }

    // A linear solution comes out exactly.
    let flat = with(&e1_on(4, TILES), "2*pi^2*sin(pi*x)*sin(pi*y)", "0*x");
    let flat = with(&flat, "value = 0\n", "value = { expr = \"x + 2*y\" }\n");
    let flat = with(&flat, "sin(pi*x)*sin(pi*y)", "x + 2*y");
    let x = errors(&p, "flat", &flat);
    assert!(x[0] < 1e-5 && x[1] < 1e-6, "{x:?}");

    // Modules say whether they know polygons, and the kernel has order 1.
    let e = p.refused("not", &own("test.nodal_not"));
    assert!(e.contains("does not take polygons"), "{e}");
    let rule = "degree = 1, quadrature = \"test.least@^0.1\" }";
    let e = p.refused("rule", &with(&e1_on(4, TILES), "degree = 1 }", rule));
    assert!(e.contains("does not take polygons"), "{e}");
    let e = p.refused(
        "two",
        &with(&e1_on(4, TILES), "degree = 1 }", "degree = 2 }"),
    );
    assert!(e.contains("order 1 only"), "{e}");
}

#[test]
fn element_modules_have_several_dofs_per_face() {
    let takes = "[capabilities]\nmax_order = 4\n";
    let p = Project::new()
        .module("test.nodal", "element", takes)
        .module("test.nodal_perms", "element", takes)
        .module("test.nodal_silent", "element", takes);
    for (cell, degree) in [("tet", 4), ("hex", 3)] {
        let on = |more: &str| {
            let t = with(
                &e1_on(2, ""),
                "cell = \"quad\"",
                &format!("cell = \"{cell}\""),
            );
            let t = with(&t, "shape = \"square\"", "shape = \"cube\"");
            let t = with(
                &t,
                "\"bottom\", \"top\"]",
                "\"bottom\", \"top\", \"front\", \"back\"]",
            );
            let t = with(
                &t,
                "2*pi^2*sin(pi*x)*sin(pi*y)",
                "3*pi^2*sin(pi*x)*sin(pi*y)*sin(pi*z)",
            );
            let t = with(
                &t,
                "{ expr = \"sin(pi*x)*sin(pi*y)\" }",
                "{ expr = \"sin(pi*x)*sin(pi*y)*sin(pi*z)\" }",
            );
            with(&t, "degree = 1 }", &format!("degree = {degree}{more} }}"))
        };
        let kernel = errors(&p, &format!("{cell}_kernel"), &on(""));
        // From the points of the dofs, or from the order the module gives.
        for id in ["test.nodal", "test.nodal_perms"] {
            let own = on(&format!(", element = \"{id}@^0.1\""));
            let x = errors(&p, &format!("{cell}_{id}"), &own);
            for k in [0, 1] {
                assert!(
                    (x[k] - kernel[k]).abs() < 1e-7 * kernel[k],
                    "{x:?} and {kernel:?}"
                );
            }
        }
        let own = ", element = \"test.nodal_silent@^0.1\"";
        let e = p.refused(&format!("{cell}_silent"), &on(own));
        assert!(e.contains("face_perms"), "{e}");
    }
}

/// A square where everything is constant in space.
const POINT: &str = r#"schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "square"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 2 }
[fields.u]
space = { degree = 1 }
units = "1"
[linalg.default]
use = "fem.ref.direct@^1"
"#;

#[test]
fn an_integrator_leaves_newton_to_the_kernel() {
    let asks = "[requires.services]\n\"core.nonlinear.solve\" = \"^1\"\n\
                \"core.assemble.action\" = \"^1\"\n";
    let p = Project::new().module("test.newton", "time_integrator", asks);
    let of = |slot: &str| {
        format!(
            "{POINT}[equations]\nweak_form = \"dt(u)*v*dx + u^3*v*dx = 0\"\n\
             [initial.u]\nvalue = 1\n[time]\nend = 1\ndt0 = 0.25\n[time_integrator]\n{slot}"
        )
    };
    p.run(
        "bdf",
        &of("use = \"fem.ref.bdf@^1\"\nparams = { order = 1 }\n"),
    );
    p.run(
        "own",
        &of("use = \"test.newton@^0.1\"\nparams = { newton = true }\n"),
    );
    let (a, b) = (p.field("bdf", "u"), p.field("own", "u"));
    let mut u = 1.0f64;
    for _ in 0..4 {
        // u1 + dt u1^3 = u0.
        let old = u;
        for _ in 0..20 {
            u -= (u + 0.25 * u.powi(3) - old) / (1.0 + 0.75 * u * u);
        }
    }
    assert!(a.len() == 9 && b.len() == 9);
    let near = |x: &[f64]| x.iter().all(|x| (x - u).abs() < 1e-9);
    assert!(near(&a) && near(&b), "{u}: {a:?} and {b:?}");

    // It has to say what the step is.
    let slot = "use = \"test.newton@^0.1\"\nparams = { newton = true, terms = false }\n";
    let e = p.refused("bare", &of(slot));
    assert!(e.contains("needs terms"), "{e}");
}

/// The values of `u` at every output of a run, one number for each.
fn outputs(p: &Project, run: &str) -> Vec<f64> {
    let path = p.path().join(format!("runs/{run}/results.h5"));
    let names = fem_pxf::hdf5::names(&path).unwrap();
    let alloc = fem_shm::Allocator::new(std::sync::Arc::new(fem_shm::NoopHook));
    let mut own: Vec<&String> = names.iter().filter(|n| n.starts_with("u_0")).collect();
    own.sort();
    let one = |n: &&String| {
        let o = fem_pxf::hdf5::read_named(&path, Some(n), &alloc).unwrap();
        let v: Vec<f64> = o.array("values").unwrap().to_vec().unwrap();
        assert!(v.iter().all(|x| (x - v[0]).abs() < 1e-12), "{n}: {v:?}");
        v[0]
    };
    own.iter().map(one).collect()
}

/// One unknown in time, with outputs between the steps.
fn between(form: &str, start: &str, integrator: &str) -> String {
    format!(
        "{POINT}[equations]\nweak_form = \"{form}\"\n[initial.u]\n{start}\n\
         [time]\nend = 1\ndt0 = 0.25\n[time_integrator]\n{integrator}\n\
         [output]\ntimes = {{ every = 0.1 }}\noff_grid = \"interpolate\"\n"
    )
}

fn assert_near(got: &[f64], want: impl Fn(f64) -> f64, tol: f64) {
    assert_eq!(got.len(), 11, "{got:?}");
    for (k, u) in got.iter().enumerate() {
        let want = want(0.1 * k as f64);
        assert!((u - want).abs() < tol, "output {k}: {u}, not {want}");
    }
}

/// `output.interpolate` without a table of its own: the reference module,
/// with the rates of the state when it has them (D-145).
#[test]
fn outputs_between_steps_are_cubic() {
    let p = Project::new();
    // u = t^2, which Newmark's method and a cubic both give exactly.
    let second = between(
        "dt2(u)*v*dx = 2*v*dx",
        "value = 0\nrate = 0",
        "use = \"fem.ref.newmark@^1\"",
    );
    p.run("second", &second);
    assert_near(&outputs(&p, "second"), |t| t * t, 1e-12);

    // Backward Euler has no rates. Its steps for u' = 2 t are 0.25 n (n + 1)
    // / 4, a parabola through the steps: from the third step on the slopes
    // are those of the parabola.
    let first = between(
        "dt(u)*v*dx = 2*t*v*dx",
        "value = 0",
        "use = \"fem.ref.bdf@^1\"\nparams = { order = 1, output = \"grid\" }",
    );
    p.run("first", &first);
    let got = outputs(&p, "first");
    let steps = |t: f64| t * (t + 0.25);
    assert_eq!(got.len(), 11);
    for k in [0, 6, 7, 8, 9, 10] {
        let want = steps(0.1 * k as f64);
        assert!((got[k] - want).abs() < 1e-12, "{k}: {} {want}", got[k]);
    }
    // The first step has only its ends: the line between them.
    assert!((got[1] - 0.4 * steps(0.25)).abs() < 1e-12, "{got:?}");

    // A run that goes on from a checkpoint has one state, and then two.
    let kept = format!("{first}[checkpoint]\nevery = {{ every_steps = 2 }}\n");
    p.run("kept", &kept);
    let o = p.fem("rest", &kept, &["--resume", "kept"]);
    assert!(o.status.success(), "{}", support::text(&o));
    assert!((p.field("rest", "u")[0] - steps(1.0)).abs() < 1e-12);
}

/// Who answers the hook: the module of `[hooks.output.interpolate]`, then
/// the integrator, then the reference module.
#[test]
fn a_module_of_choice_gives_the_outputs_between_steps() {
    let hook = "[[provides.hook]]\nname = \"output.interpolate\"\nstates = 3\n";
    let services = "[requires.services]\n\"core.nonlinear.solve\" = \"^1\"\n\
                    \"core.assemble.action\" = \"^1\"\n";
    let p = Project::new()
        .module("test.marks", "provider", hook)
        .module("test.plain", "provider", "")
        .module(
            "test.steps",
            "time_integrator",
            &format!("{services}{hook}"),
        );
    let form = "dt(u)*v*dx = v*dx";
    let bdf = "use = \"fem.ref.bdf@^1\"\nparams = { order = 1, output = \"grid\" }";
    let own = "use = \"test.steps@^0.1\"\nparams = { newton = true }";
    let with_table = |integrator: &str, table: &str| {
        let t = between(form, "value = 0", integrator);
        format!("{t}[hooks.output.interpolate]\n{table}\n")
    };
    // The test modules answer with the number of states they got.
    let marks = |t: f64| match (10.0 * t).round() as i64 {
        k if k % 5 == 0 => 0.1 * k as f64, // a step ends here
        1 | 2 => 2.0,
        _ => 3.0,
    };
    p.run("chosen", &with_table(bdf, "use = \"test.marks@^0.1\""));
    assert_near(&outputs(&p, "chosen"), marks, 1e-12);
    p.run("integrator", &between(form, "value = 0", own));
    assert_near(&outputs(&p, "integrator"), marks, 1e-12);
    p.run("over", &with_table(own, "use = \"fem.ref.interp@^1\""));
    assert_near(&outputs(&p, "over"), |t| t, 1e-12);

    // A module that fails gives way to the next one.
    let falls = "use = \"test.marks@^0.1\"\nparams = { fail = true }\n\
                 fallback = \"fem.ref.interp@^1\"";
    p.run("falls", &with_table(bdf, falls));
    assert_near(&outputs(&p, "falls"), |t| t, 1e-12);

    let bad = with_table(bdf, "use = \"test.marks@^0.1\"\nparams = { nan = true }");
    let e = p.refused("nan", &bad);
    assert!(
        e.contains("step.nonfinite") && e.contains("test.marks"),
        "{e}"
    );
    let e = p.refused("none", &with_table(bdf, "use = \"test.plain@^0.1\""));
    assert!(e.contains("plan.hook_missing"), "{e}");
    assert!(
        e.contains("test.plain") && e.contains("output.interpolate"),
        "{e}"
    );
    // The kernel uses one answer.
    let two = "use = [\"fem.ref.interp@^1\", \"test.marks@^0.1\"]";
    let e = p.refused("two", &with_table(bdf, two));
    assert!(e.contains("plan.hook_ambiguous"), "{e}");
    assert!(e.contains("test.marks") && e.contains("fallback"), "{e}");
    // Without outputs between steps nothing asks.
    let idle = with_table(bdf, "use = \"test.marks@^0.1\"");
    let idle = with(&idle, "off_grid = \"interpolate\"\n", "");
    let o = p.check(&idle);
    let said = support::text(&o);
    assert!(
        said.contains("plan.unused_key") && said.contains("hooks"),
        "{said}"
    );

    // Finding them.
    let list = p.cli(&["modules", "list", "--hook", "output.interpolate"]);
    for id in ["test.marks", "test.steps", "fem.ref.interp"] {
        assert!(list.contains(id), "{list}");
    }
    assert!(!list.contains("test.plain"), "{list}");
    let show = p.cli(&["modules", "show", "fem.ref.interp"]);
    assert!(show.contains("[hooks.output.interpolate]"), "{show}");
    let keys = p.cli(&["keys", "hooks"]);
    for w in [
        "output.interpolate",
        "answer",
        "values: Vector[]",
        "u: Vector",
    ] {
        assert!(keys.contains(w), "no {w} in {keys}");
    }
    let marks = p.path().join("modules/test.marks");
    let c = p
        .command(&["conform", marks.to_str().unwrap(), "--level", "strict"])
        .output();
    let said = support::text(&c.unwrap());
    assert!(said.contains("pass conform.hook.001"), "{said}");
    assert!(said.contains("fail conform.hook.002"), "{said}");
}

#[test]
fn elements_evaluate_fields_themselves() {
    let says = |more: &str| {
        format!(
            "[capabilities]\nfamilies = [\"P\"]\ncell_types = [\"quad\"]\nmax_order = 2\n\
             evaluate = true\n{more}"
        )
    };
    let p = Project::new()
        .module("test.nodal", "element", &says(""))
        .module("test.nodal_wrong", "element", &says(""));
    let of = |element: &str| {
        let space = format!("components = 2, degree = 2{element} }}");
        let t = with(&e1_on(3, ""), "degree = 1 }", &space);
        let t = with(&t, "= f*v*dx", "= dot(f, v)*dx");
        let t = with(&t, "\"2*pi^2*sin(pi*x)*sin(pi*y)\"", "[\"x\", \"1 + y\"]");
        let t = with(&t, "value = 0\n", "value = [0, 0]\n");
        with(&t, "\"sin(pi*x)*sin(pi*y)\"", "[\"0\", \"0\"]")
    };
    let nodes = |id: &str| {
        let own = format!(", element = \"{id}@^0.1\"");
        p.run(id, &of(&own));
        p.field(id, "u_nodes")
    };
    p.run("kernel", &of(""));
    let kernel = p.field("kernel", "u_nodes");
    assert!(kernel.len() == 32 && kernel.iter().any(|x| x.abs() > 0.01));
    let near = |x: &[f64], by: f64| {
        let mut both = x.iter().zip(&kernel);
        both.all(|(x, k)| (x - by * k).abs() < 1e-9)
    };
    assert!(near(&nodes("test.nodal"), 1.0));
    // Asked for: this one says twice the values.
    assert!(near(&nodes("test.nodal_wrong"), 2.0));

    // The conformance tests compare it with the table.
    let conform = |id: &str| {
        let m = format!("modules/{id}");
        let mut c = p.command(&["conform", &m, "--level", "strict"]);
        support::text(&c.output().unwrap())
    };
    let said = conform("test.nodal");
    assert!(said.contains("pass conform.element.009"), "{said}");
    let said = conform("test.nodal_wrong");
    assert!(said.contains("fail conform.element.009"), "{said}");
}

#[test]
fn a_mesh_file_is_counted_before_the_run() {
    let p = Project::new();
    let e3 = support::root().join("examples/E03_cooks_membrane/problem.toml");
    let e3 = e3.to_str().unwrap();
    let said = p.cli(&["check", e3]);
    assert!(said.contains("for 701 cells and"), "{said}");
    // As many unknowns as the run then has, but for the holes in Euler's
    // formula.
    let run = p.cli(&["run", e3]);
    let number = |text: &str, before: &str| -> f64 {
        let at = text
            .find(before)
            .unwrap_or_else(|| panic!("no {before:?} in {text}"));
        let n = text[..at].split_whitespace().last().unwrap();
        n.parse().unwrap()
    };
    let (guess, real) = (number(&said, " unknowns"), number(&run, " unknowns"));
    assert!((guess / real - 1.0).abs() < 0.05, "{guess} and {real}");
}

/// `[expect] where` picks the points that the errors count (E8), and a
/// place outside the mesh is not an error of zero.
#[test]
fn errors_are_measured_only_where_the_problem_says() {
    let p = Project::new();
    let e1 = example("E01_poisson/problem.toml");
    let with = |place: &str| format!("{e1}\n[expect]\nwhere = {{ expr = \"{place}\" }}\n");
    let errors = |r: &Value| r["stats"]["convergence"][0]["values"]["error.l2.u"].as_f64();
    let all = errors(&p.run("all", &e1)).unwrap();
    let half = errors(&p.run("half", &with("0.5 - x"))).unwrap();
    // The solution and the mesh are the same on both sides of the middle.
    assert!(
        (half * 2f64.sqrt() / all - 1.0).abs() < 0.05,
        "{half} of {all}"
    );
    let said = p.refused("none", &with("-1 - x"));
    assert!(said.contains("nowhere positive"), "{said}");
}
