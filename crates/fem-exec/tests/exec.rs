//! fem-exec end to end: problem files through every phase, with the test
//! module as mesher, linalg (T1 and T0) and backward-Euler integrator.

use std::path::{Path, PathBuf};

use fem_exec::{PlanOptions, Status};

const BIN: &str = env!("CARGO_BIN_EXE_fem-exec-test-module");

const BE_SERVICES: &[&str] = &[
    "core.constraints.apply",
    "core.assemble.combination",
    "core.assemble.action",
    "core.assemble.force",
    "core.vector.combine",
    "core.linalg.solve",
    "core.assemble.term",
    "core.output.emit",
    "core.form.eval",
];

fn module(root: &Path, id: &str, ty: &str, tier: &str, requires: &[&str], extra: &str) {
    let dir = root.join("modules").join(id);
    std::fs::create_dir_all(&dir).unwrap();
    let mut t = format!(
        "manifest_version = 1\n[module]\nid = \"{id}\"\nversion = \"0.1.0\"\ntype = \"{ty}\"\nlicense = \"Apache-2.0\"\n\n[interface]\nimplements = [\"{ty}/1\"]\n\n"
    );
    if tier == "T0" {
        t += &format!(
            "[[entry.driver]]\ntier = \"T0\"\ncommand = [\"{BIN}\", \"t0\", \"{{dir}}\"]\n\n"
        );
    } else {
        t += &format!("[[entry.driver]]\ntier = \"T1\"\ncommand = [\"{BIN}\", \"t1\"]\n\n");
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
        let root = tmp.path().to_path_buf();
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
        module(&root, "test.be", "time_integrator", "T1", BE_SERVICES, "");
        Project { _tmp: tmp, root }
    }

    fn problem(&self, name: &str, text: &str) -> PathBuf {
        let p = self.root.join(name);
        std::fs::write(&p, text).unwrap();
        p
    }

    fn opts(&self, p: &Path) -> PlanOptions {
        let mut o = PlanOptions::new(p);
        o.dev = true;
        o.isolated = true;
        o
    }
}

const POISSON: &str = r#"
schema = "fem.problem/1.0"

[geometry]
nx = 4
ny = 2

[mesher]
use = "test.mesher@^0.1"

# The tests below read values by the number of their node.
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

fn results(dir: &Path) -> Vec<(String, Vec<f64>)> {
    let path = dir.join("results.h5");
    let names = fem_pxf::hdf5::names(&path).unwrap();
    let a = fem_shm::Allocator::new(std::sync::Arc::new(fem_shm::NoopHook));
    names
        .iter()
        .map(|n| {
            let o = fem_pxf::hdf5::read_named(&path, Some(n), &a).unwrap();
            (
                n.clone(),
                o.array("values").unwrap().to_vec::<f64>().unwrap(),
            )
        })
        .collect()
}

#[test]
fn poisson_runs_and_is_exact() {
    let p = Project::new();
    let f = p.problem("poisson.toml", POISSON);
    let out = fem_exec::run(p.opts(&f));
    assert_eq!(out.status, Status::Ok, "{}", out.render());
    let dir = out.run_dir.clone().unwrap();
    for f in [
        "problem.toml",
        "plan.json",
        "run.json",
        "report.json",
        "results.h5",
    ] {
        assert!(dir.join(f).exists(), "{f}");
    }
    let r = results(&dir);
    assert_eq!(r.len(), 1);
    // Q1 on a 4 x 2 grid is nodally exact: u = x (1 - x) / 2.
    let u = &r[0].1;
    assert_eq!(u.len(), 15);
    for j in 0..3 {
        for i in 0..5 {
            let x = i as f64 / 4.0;
            let want = x * (1.0 - x) / 2.0;
            assert!(
                (u[j * 5 + i] - want).abs() < 1e-12,
                "{} vs {want}",
                u[j * 5 + i]
            );
        }
    }
    let rec: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("run.json")).unwrap()).unwrap();
    assert_eq!(rec["status"], "ok");
    assert_eq!(rec["exit_code"], 0);
    assert!(rec["calls"].as_array().unwrap().len() >= 3);
}

#[test]
fn poisson_with_a_t0_solver() {
    let p = Project::new();
    let f = p.problem(
        "poisson.toml",
        &POISSON.replace("test.direct@", "test.direct0@"),
    );
    let out = fem_exec::run(p.opts(&f));
    assert_eq!(out.status, Status::Ok, "{}", out.render());
    let r = results(out.run_dir.as_ref().unwrap());
    assert!((r[0].1[2] - 0.125).abs() < 1e-12);
}

#[test]
fn check_is_a_dry_run() {
    let p = Project::new();
    let f = p.problem("poisson.toml", POISSON);
    let out = fem_exec::check(p.opts(&f));
    assert_eq!(out.status, Status::Planned, "{}", out.render());
    let dir = out.run_dir.unwrap();
    assert!(dir.join("plan.json").exists());
    assert!(!dir.join("results.h5").exists());
    let rec: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("run.json")).unwrap()).unwrap();
    assert_eq!(rec["dry_run"], true);
    assert_eq!(rec["status"], "planned");
    assert!(rec["calls"].as_array().unwrap().is_empty(), "no module ran");
    let plan = out.plan.unwrap();
    assert_eq!(plan["stages"].as_array().unwrap().len(), 10);
}

const HEAT: &str = r#"
schema = "fem.problem/1.0"

[geometry]
nx = 3
ny = 2

[mesher]
use = "test.mesher@^0.1"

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
value = { expr = "t", units = "1" }

[initial.u]
value = 0

[time]
end = "1 s"
dt0 = "0.25 s"

[output]
times = { every = "0.5 s" }

[time_integrator]
use = "test.be@^0.1"

[linalg.default]
use = "test.direct@^0.1"
"#;

#[test]
fn heat_time_loop() {
    let p = Project::new();
    let f = p.problem("heat.toml", HEAT);
    let out = fem_exec::run(p.opts(&f));
    assert_eq!(out.status, Status::Ok, "{}", out.render());
    assert_eq!(out.steps, 4);
    let r = results(out.run_dir.as_ref().unwrap());
    assert_eq!(r.len(), 3, "t = 0, 0.5, 1");
    // u_t - lap u = 1 with u = t on the sides and u(0) = 0: u = t exactly,
    // and backward Euler with Q1 reproduces it.
    for ((_, u), t) in r.iter().zip([0.0, 0.5, 1.0]) {
        for v in u {
            assert!((v - t).abs() < 1e-10, "{v} vs {t}");
        }
    }
}

/// A heat problem with a non-trivial solution, many outputs kept in the
/// store until the report, so a small budget has something to spill.
fn heat_many() -> String {
    HEAT.replace("nx = 3\nny = 2", "nx = 12\nny = 6")
        .replace("value = { expr = \"t\", units = \"1\" }", "value = 0")
        .replace("dt0 = \"0.25 s\"", "dt0 = \"0.01 s\"")
        .replace("every = \"0.5 s\"", "every = \"0.01 s\"")
}

fn record(dir: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(dir.join("run.json")).unwrap()).unwrap()
}

/// A term given as text, an output the integrator hands over itself and an
/// expression evaluated by the kernel.
#[test]
fn an_integrator_may_use_terms_outputs_and_expressions() {
    let p = Project::new();
    let plain = fem_exec::run(p.opts(&p.problem("a.toml", HEAT)));
    let more = HEAT.replace(
        "use = \"test.be@^0.1\"",
        "use = \"test.be@^0.1\"\nparams = { more_services = true }",
    );
    let more = fem_exec::run(p.opts(&p.problem("b.toml", &more)));
    assert_eq!(more.status, Status::Ok, "{}", more.render());
    let (a, b) = (
        results(plain.run_dir.as_ref().unwrap()),
        results(more.run_dir.as_ref().unwrap()),
    );
    // One more output in each of the 4 steps.
    assert_eq!(b.len(), a.len() + 4);
    let (x, y) = (&a.last().unwrap().1, &b.last().unwrap().1);
    assert!(x.iter().zip(y).all(|(x, y)| (x - y).abs() < 1e-13));
}

#[test]
fn tiny_budget_spills_and_gives_identical_results() {
    let p = Project::new();
    let f = p.problem("heat.toml", &heat_many());
    let full = fem_exec::run(p.opts(&f));
    assert_eq!(full.status, Status::Ok, "{}", full.render());
    let want = results(full.run_dir.as_ref().unwrap());
    assert_eq!(want.len(), 101);
    let peak = record(full.run_dir.as_ref().unwrap())["memory"]["peak"]
        .as_u64()
        .unwrap();
    // Shrink the budget below the first run's peak until the run spills.
    let mut spilled_run = None;
    for pct in [90u64, 80, 70, 60, 50, 40, 30] {
        let mut o = p.opts(&f);
        o.mem = Some(peak * pct / 100);
        let out = fem_exec::run(o);
        if out.status != Status::Ok {
            break;
        }
        let rec = record(out.run_dir.as_ref().unwrap());
        if rec["memory"]["spilled"].as_u64().unwrap_or(0) > 0 {
            spilled_run = Some(out);
            break;
        }
    }
    let out = spilled_run.expect("some budget below the peak spills and still runs");
    let got = results(out.run_dir.as_ref().unwrap());
    assert_eq!(got.len(), want.len());
    for ((n1, a), (n2, b)) in want.iter().zip(&got) {
        assert_eq!(n1, n2);
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{n1} differs"
        );
    }
    // The interior heats up: the solution is not trivial.
    assert!(want.last().unwrap().1.iter().any(|v| *v > 0.01));
}

fn report(dir: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap()
}

/// What is needed last spills first (D-079): old outputs wait for the
/// report, the mesh the writer gets goes into every output. By age alone
/// the mesh, one of the first objects, would go before most outputs.
#[test]
fn spilling_follows_the_next_use_in_the_graph() {
    let p = Project::new();
    module(&p.root, "test.writer", "writer", "T1", &[], "");
    let text = heat_many() + "\n[[writer]]\nuse = \"test.writer@^0.1\"\n";
    let f = p.problem("heat.toml", &text);
    let full = fem_exec::run(p.opts(&f));
    assert_eq!(full.status, Status::Ok, "{}", full.render());
    let peak = record(full.run_dir.as_ref().unwrap())["memory"]["peak"].as_u64();
    let mut o = p.opts(&f);
    o.mem = peak.map(|p| p * 7 / 10);
    let out = fem_exec::run(o);
    assert_eq!(out.status, Status::Ok, "{}", out.render());
    let r = report(out.run_dir.as_ref().unwrap());
    let spills = r["memory"]["spills"].as_array().unwrap();
    let spills: Vec<&str> = spills.iter().map(|s| s.as_str().unwrap()).collect();
    assert!(spills.len() > 10, "{spills:?}");
    assert!(!spills.contains(&"mesh_vtk"), "{spills:?}");
    // Among outputs the older goes first.
    let numbers = spills.iter().map(|s| s.rsplit('_').next().unwrap());
    assert!(numbers.is_sorted(), "{spills:?}");
}

/// The graph in plan.json is what runs: every box shows up in the report,
/// with the cores plan.json grants it.
#[test]
fn the_graph_of_the_plan_is_what_runs() {
    let p = Project::new();
    let mut o = p.opts(&p.problem("heat.toml", HEAT));
    o.threads = Some(2);
    let out = fem_exec::run(o);
    assert_eq!(out.status, Status::Ok, "{}", out.render());
    let (plan, r) = (out.plan.unwrap(), report(out.run_dir.as_ref().unwrap()));
    assert_eq!(plan["plan_version"], 2);
    let key = |v: &serde_json::Value| (v["id"].clone(), v["name"].clone(), v["cores"].clone());
    let want: Vec<_> = plan["grants"]["stages"]
        .as_array()
        .unwrap()
        .iter()
        .map(key)
        .collect();
    let stages = r["stages"].as_array().unwrap();
    let got: Vec<_> = stages.iter().map(key).collect();
    assert_eq!(want, got);
    let of = |n: &str| stages.iter().find(|s| s["name"] == n).unwrap();
    assert_eq!(of("generate")["runs"], 1);
    assert_eq!(of("step")["runs"], 4);
    assert_eq!(of("step")["id"].as_str().unwrap().matches('.').count(), 1);
    // The two outputs after the first one.
    assert_eq!(stages.last().unwrap()["name"], "report");
    let out: Vec<_> = stages.iter().filter(|s| s["name"] == "output").collect();
    assert_eq!((&out[0]["runs"], &out[1]["runs"]), (&1.into(), &2.into()));
    // Constraints and kernels need the space only: they share the cores.
    assert_eq!(of("constraints")["cores"], 1);
    assert_eq!(of("kernels")["cores"], 1);
    assert_eq!(of("plans")["cores"], 2);
}

/// Too small a budget for the stored matrices of a time problem: they are
/// applied matrix-free instead (D-089), with the same result.
#[test]
fn matrices_that_do_not_fit_the_budget_are_applied_matrix_free() {
    let p = Project::new();
    let f = p.problem("heat.toml", &heat_many());
    let full = fem_exec::run(p.opts(&f));
    assert_eq!(full.status, Status::Ok, "{}", full.render());
    let stats_of = |out: &fem_exec::Outcome| -> serde_json::Value {
        let report = out.run_dir.as_ref().unwrap().join("report.json");
        let r: serde_json::Value = serde_json::from_slice(&std::fs::read(report).unwrap()).unwrap();
        r["stats"].clone()
    };
    let stats = stats_of(&full);
    assert_eq!(stats["stored_matrices"], true);
    // What the solve reserves without the scratch of its kernels: just too
    // little for everything, enough without M and K.
    let (n, nnz) = (
        stats["dofs"].as_u64().unwrap(),
        stats["nnz"].as_u64().unwrap(),
    );
    let mut o = p.opts(&f);
    o.mem = Some(nnz * 8 * 2 + n * 8 * 8 + 2 * nnz * 12);
    let small = fem_exec::run(o);
    assert_eq!(small.status, Status::Ok, "{}", small.render());
    let dir = small.run_dir.as_ref().unwrap();
    assert_eq!(stats_of(&small)["stored_matrices"], false);
    let (want, got) = (results(full.run_dir.as_ref().unwrap()), results(dir));
    assert_eq!(want.len(), got.len());
    for ((n1, a), (n2, b)) in want.iter().zip(&got) {
        assert_eq!(n1, n2);
        assert!(
            a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12),
            "{n1} differs"
        );
    }
    assert!(want.last().unwrap().1.iter().any(|v| *v > 0.01));
}

#[test]
fn one_and_four_threads_agree_bit_for_bit() {
    let p = Project::new();
    let f = p.problem("heat.toml", &heat_many());
    let mut runs = Vec::new();
    for t in [1usize, 4] {
        let mut o = p.opts(&f);
        o.threads = Some(t);
        o.deterministic = true;
        let out = fem_exec::run(o);
        assert_eq!(out.status, Status::Ok, "{}", out.render());
        runs.push(results(out.run_dir.as_ref().unwrap()));
    }
    for ((n, a), (_, b)) in runs[0].iter().zip(&runs[1]) {
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{n} differs"
        );
    }
}

fn fails_with(text: &str, code: &str, words: &str) {
    let p = Project::new();
    let f = p.problem("bad.toml", text);
    let out = fem_exec::check(p.opts(&f));
    assert_eq!(out.status, Status::PlanFailed, "{}", out.render());
    let r = out.render();
    assert!(r.contains(code), "{code} missing in:\n{r}");
    assert!(r.contains(words), "{words:?} missing in:\n{r}");
}

#[test]
fn plan_errors_say_what_is_wrong() {
    // No solver.
    fails_with(
        &POISSON.replace("[linalg.default]\nuse = \"test.direct@^0.1\"\n", ""),
        "plan.module_missing",
        "[linalg.default]",
    );
    // A module that is not installed.
    fails_with(
        &POISSON.replace("test.direct@", "test.nothere@"),
        "plan.module_missing",
        "test.nothere",
    );
    // A transient problem without initial values.
    fails_with(
        &HEAT.replace("[initial.u]\nvalue = 0\n", ""),
        "plan.",
        "initial",
    );
    // A unit mismatch between the terms of the weak form.
    fails_with(
        &POISSON.replace("f = \"1 m^-2\"", "f = \"1 s\""),
        "units",
        "",
    );
}

/// The keys of `[nonlinear]` reach Newton (D-128), and a wrong one is
/// shown where it stands.
#[test]
fn nonlinear_settings() {
    let nonlinear = POISSON.replace(
        "inner(grad(u), grad(v))*dx = f*v*dx",
        "(1 + u^2)*inner(grad(u), grad(v))*dx = 40*f*v*dx",
    );
    let run = |keys: &str| {
        let p = Project::new();
        let f = p.problem("n.toml", &format!("{nonlinear}\n[nonlinear]\n{keys}\n"));
        (fem_exec::run(p.opts(&f)), p)
    };
    let iterations = |keys: &str| {
        let (out, _project) = run(keys);
        assert_eq!(out.status, Status::Ok, "{}", out.render());
        let r = report(out.run_dir.as_ref().unwrap());
        r["stats"]["newton_iterations"].as_u64().unwrap()
    };
    let full = iterations("");
    let loose = iterations("rtol = 1e-2");
    assert!(loose < full, "{loose} {full}");
    assert_eq!(iterations("rtol = 1e-300\natol = 1e6"), 0);
    let (out, _) = run("max_iterations = 1");
    assert_eq!(out.status, Status::KernelFailed, "{}", out.render());
    assert!(out.render().contains("nonlinear.not_converged"));
    let plan = run("atol = 0.5\nrtol = 0.5").0.plan.unwrap();
    assert_eq!(
        plan["nonlinear"],
        serde_json::json!({
            "rtol": 0.5, "atol": 0.5, "max_iterations": 25,
            "line_search": false, "jacobian_every": 1,
        })
    );
    for (keys, words) in [
        ("rtol = 0", "rtol"),
        ("rtol = -1e-3", "rtol"),
        ("atol = -1.0", "atol"),
        ("max_iterations = 0", "max_iterations"),
        ("max_iter = 5", "max_iter"),
    ] {
        let (out, _) = run(keys);
        assert_eq!(out.status, Status::PlanFailed, "{keys}");
        let r = out.render();
        let line = nonlinear.lines().count() + 3;
        assert!(
            r.contains(words) && r.contains(&format!("n.toml:{line}:")),
            "{r}"
        );
    }
    fails_with(
        &format!("{HEAT}\n[nonlinear]\nrtol = 1e-8\n"),
        "plan.unused_key",
        "stationary",
    );
}

/// A solver may only ask for inputs the kernel has (D-025).
#[test]
fn unknown_solver_inputs_are_plan_errors() {
    let p = Project::new();
    let caps = "[capabilities]\naux_ports = [\"dof_coords\", \"magic\"]\n";
    module(&p.root, "test.direct", "linalg", "T1", &[], caps);
    let out = fem_exec::check(p.opts(&p.problem("a.toml", POISSON)));
    assert_eq!(out.status, Status::PlanFailed);
    let r = out.render();
    assert!(r.contains("magic") && r.contains("near_nullspace"), "{r}");
}

/// Dev mode may run modules nobody checked; every result says so (D-023).
#[test]
fn unchecked_modules_mark_the_results() {
    let p = Project::new();
    let f = p.problem("p.toml", &heat_many());
    let mut opts = p.opts(&f);
    opts.dev = false;
    assert_eq!(fem_exec::run(opts).status, Status::PlanFailed);
    let out = fem_exec::run(p.opts(&f));
    assert_eq!(out.status, Status::Ok, "{}", out.render());
    assert!(out.unverified.iter().any(|m| m.contains("test.be")));
    let dir = out.run_dir.unwrap();
    let r = record(&dir);
    assert_eq!(r["modules_tested"], false);
    let outputs = r["outputs"].as_array().unwrap();
    assert!(!outputs.is_empty() && outputs.iter().all(|o| o["modules_tested"] == false));
    assert_eq!(report(&dir)["modules_tested"], false);
    let mark = fem_pxf::hdf5::marked(&dir.join("results.h5"), "modules_tested");
    assert_eq!(mark.unwrap().as_deref(), Some("false"));
}

/// `[eigen]` is checked before anything runs (D-126).
#[test]
fn eigen_tables_are_checked() {
    let form = POISSON
        .lines()
        .find(|l| l.starts_with("weak_form"))
        .unwrap();
    let eigen = |table: &str, slot: &str| {
        let text = POISSON
            .replace("[equations]", "[eigen]")
            .replace(form, table);
        format!("{text}\n{slot}")
    };
    const A: &str = "a = \"inner(grad(u), grad(v))*dx\"";
    const B: &str = "b = \"u*v*dx\"";
    const SLOT: &str = "[linalg.eigen]\nuse = \"test.eigen@^0.1\"\n";
    let both = format!("{A}\n{B}");
    let bad = |text: &str, code: &str, words: &str| {
        let p = Project::new();
        module(
            &p.root,
            "test.eigen",
            "linalg",
            "T1",
            &[],
            "[capabilities]\nops = [\"eigen\"]\neigen_which = [\"smallest\", \"target\"]\n",
        );
        let out = fem_exec::check(p.opts(&p.problem("bad.toml", text)));
        let r = out.render();
        if code.is_empty() {
            return assert_eq!(out.status, Status::Planned, "{r}");
        }
        assert_eq!(out.status, Status::PlanFailed, "{r}");
        assert!(
            r.contains(code) && r.contains(words),
            "{code}, {words}:\n{r}"
        );
    };
    bad(&eigen(&both, SLOT), "", "");
    let target = "which = \"target\"\ntarget = \"3 m^-2\"";
    bad(&eigen(&format!("{both}\n{target}"), SLOT), "", "");
    // No eigen slot, or a module that cannot do it.
    bad(&eigen(&both, ""), "plan.module_missing", "[linalg.eigen]");
    bad(
        &eigen(&both, &SLOT.replace("test.eigen", "test.direct")),
        "plan.problem",
        "does not solve eigenvalue problems",
    );
    bad(
        &eigen(&format!("{both}\nwhich = \"largest\""), SLOT),
        "plan.problem",
        "does not support which",
    );
    // A form that is missing, unknown or not bilinear.
    bad(&eigen(A, SLOT), "schema.", "`b` is missing in [eigen]");
    let unknown = format!("{A}\nb = \"rho*u*v*dx\"");
    bad(&eigen(&unknown, SLOT), "form.unknown_symbol", "rho");
    let source = format!("{A}\nb = \"u*v*dx - v*dx\"");
    bad(
        &eigen(&source, SLOT),
        "plan.problem",
        "linear in the unknown",
    );
    // A target without the choice, or in another unit than K over M.
    bad(
        &eigen(&format!("{both}\ntarget = 3"), SLOT),
        "plan.bad_value",
        "only used with",
    );
    let wrong = format!("{both}\n{}", target.replace("m^-2", "s"));
    bad(&eigen(&wrong, SLOT), "units.mismatch", "the target is in s");
    // Two statements of the problem, or parameters in two places.
    let twice = format!("{both}\n\n[equations]\n{form}");
    bad(&eigen(&twice, SLOT), "plan.problem", "not both");
    let slot = format!("{SLOT}params = {{ nev = 3 }}\n");
    bad(&eigen(&both, &slot), "plan.problem", "[eigen] table");
}

/// Two scalar fields and a vector field, each with its own space, solved
/// as one system.
const COUPLED: &str = r#"
schema = "fem.problem/1.0"

[geometry]
nx = 4
ny = 2

[mesher]
use = "test.mesher@^0.1"

[fields.p]
space = { degree = 1 }
units = "1"

[fields.w]
space = { degree = 2, components = 2 }
units = "1"

[coefficients]
f = "2 m^-2"
g = { expr = ["0", "2"], units = "m^-2" }

[equations.weak_form]
p = "inner(grad(p), grad(v))*dx = f*v*dx"
w = "inner(grad(w), grad(v))*dx = inner(g, v)*dx"

[[bc]]
field = "p"
on = ["left", "right"]
value = 0

[[bc]]
field = "w"
on = ["left", "right"]
value = { expr = ["x", "0"], units = "1" }

[linalg.default]
use = "test.direct@^0.1"

[expect.exact]
p = { expr = "x*(1 - x)", units = "1" }
w = { expr = ["x", "x*(1 - x)"], units = "1" }

[expect]
"error.l2.w" = { value = 0, atol = 1e-10 }
"error.grad.w" = { value = 0, atol = 1e-10 }
"max.w[0]" = { value = "1", atol = 1e-10 }
"max.w[1]" = { value = "0.25", atol = 1e-10 }
"max.abs.w" = { value = "1", atol = 1e-10 }
"max.p" = { value = "0.25", atol = 1e-10 }
"newton.iterations" = { value = 1, atol = 0 }
"#;

#[test]
fn several_fields_make_one_system() {
    let p = Project::new();
    let f = p.problem("coupled.toml", COUPLED);
    let out = fem_exec::run(p.opts(&f));
    assert_eq!(out.status, Status::Ok, "{}", out.render());
    let r = results(out.run_dir.as_ref().unwrap());
    let names: Vec<&str> = r.iter().map(|r| r.0.as_str()).collect();
    assert_eq!(names, ["p_000000", "w_000000"]);
    assert_eq!(r[1].1.len(), 2 * 9 * 5);
}

#[test]
fn load_steps_follow_a_changing_boundary_value() {
    let p = Project::new();
    let text = POISSON.replace("value = 0\n", "value = { expr = \"t\", units = \"1\" }\n")
        + "\n[time]\nend = \"1 s\"\ndt0 = \"0.25 s\"\n[output]\ntimes = { every = \"0.5 s\" }\n";
    let f = p.problem("steps.toml", &text);
    let out = fem_exec::run(p.opts(&f));
    assert_eq!(out.status, Status::Ok, "{}", out.render());
    assert_eq!(out.steps, 4);
    let r = results(out.run_dir.as_ref().unwrap());
    assert_eq!(r.len(), 3);
    assert!((r[2].1[2] - 1.125).abs() < 1e-12, "{}", r[2].1[2]);
}

#[test]
fn an_interrupted_run_resumes_to_the_same_result() {
    interrupt_and_resume(&heat_many());
}

/// What only the module knows goes into the checkpoint as well (D-035):
/// this integrator's steps depend on how many it took.
#[test]
fn a_resumed_module_has_its_state_back() {
    let counting = "use = \"test.be@^0.1\"\nparams = { counting = true }";
    let run = interrupt_and_resume(&heat_many().replace("use = \"test.be@^0.1\"", counting));
    let calls = run["calls"].as_array().unwrap().clone();
    let at = |m: &str| calls.iter().position(|c| c["method"] == m).unwrap();
    assert!(at("run:init") < at("restore") && at("restore") < at("run:step"));
}

/// Gives the run.json of the resumed run.
fn interrupt_and_resume(problem: &str) -> serde_json::Value {
    use std::sync::atomic::{AtomicU8, Ordering};
    let p = Project::new();
    let text = problem.to_string() + "\n[checkpoint]\nevery = { every_steps = 10 }\n";
    let f = p.problem("heat.toml", &text);
    let full = fem_exec::run(p.opts(&f));
    assert_eq!(full.status, Status::Ok, "{}", full.render());

    // Ctrl-C after the first checkpoint.
    let mut o = p.opts(&f);
    o.runs_dir = Some(p.root.join("cut"));
    let cancel = std::sync::Arc::new(AtomicU8::new(0));
    o.cancel = Some(cancel.clone());
    let cut = std::thread::spawn(move || {
        let s = fem_exec::Session::open(o).map_err(|e| e.render()).unwrap();
        s.run()
    });
    let started = || -> Option<bool> {
        let run = std::fs::read_dir(p.root.join("cut")).ok()?.next()?.ok()?;
        let cp = std::fs::read_dir(run.path().join("checkpoints"))
            .ok()?
            .next();
        Some(cp.is_some())
    };
    while !cut.is_finished() && started() != Some(true) {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    cancel.store(1, Ordering::Relaxed);
    let cut = cut.join().unwrap();
    assert_eq!(cut.status, Status::Interrupted, "{}", cut.render());
    assert!(
        (10..100).contains(&cut.steps),
        "stopped at step {}",
        cut.steps
    );

    let mut o = p.opts(&f);
    o.runs_dir = Some(p.root.join("cut"));
    o.resume = Some(PathBuf::new());
    let rest = fem_exec::run(o);
    assert_eq!(rest.status, Status::Ok, "{}", rest.render());
    assert_eq!(rest.steps, full.steps);
    let want = results(full.run_dir.as_ref().unwrap());
    let got = results(rest.run_dir.as_ref().unwrap());
    assert_eq!(want.len(), got.len());
    for ((n, a), (m, b)) in want.iter().zip(&got) {
        assert_eq!(n, m);
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{n}"
        );
    }
    record(rest.run_dir.as_ref().unwrap())
}

/// Diffusion with a full, unsymmetric matrix. With u given at the left and
/// right and no flux through the other sides, u = x - (k10/k11) y.
fn anisotropic(kappa: &str) -> String {
    POISSON
        .replace("f = \"1 m^-2\"", kappa)
        .replace(
            "inner(grad(u), grad(v))*dx = f*v*dx",
            "dot(dot(kappa, grad(u)), grad(v))*dx = 0",
        )
        .replace("units = \"1\"", "units = \"m\"")
        .replace(
            "value = 0",
            "value = { expr = \"x - 0.25*y\", units = \"m\" }",
        )
        + r#"
[expect]
"error.l2" = { value = "0 m^2", atol = "1e-12 m^2" }

[expect.exact]
u = { expr = "x - 0.25*y", units = "m" }
"#
}

#[test]
fn a_matrix_is_a_list_of_rows() {
    let p = Project::new();
    for (k, kappa) in [
        r#"kappa = { expr = [["2.0", "0.125"], ["0.5", "2.0"]], units = "W*m^-1*K^-1" }"#,
        r#"kappa = [["2 Pa", "0.125 Pa"], ["0.5 Pa", "2 Pa"]]"#,
        "kappa = [[2, 0.125], [0.5, 2]]",
    ]
    .iter()
    .enumerate()
    {
        let f = p.problem(&format!("k{k}.toml"), &anisotropic(kappa));
        let out = fem_exec::run(p.opts(&f));
        assert_eq!(out.status, Status::Ok, "{kappa}: {}", out.render());
    }
}

#[test]
fn topology_is_declared_and_counts_in_the_budget() {
    let p = Project::new();
    let f = p.problem("poisson.toml", POISSON);
    let out = fem_exec::run(p.opts(&f));
    assert_eq!(out.status, Status::Ok, "{}", out.render());
    let stats = &report(out.run_dir.as_ref().unwrap())["stats"];
    assert_eq!(stats["undeclared_topology"], serde_json::json!([]));
    // A budget the mesh fits and its topology does not.
    let mut o = p.opts(&f);
    o.mem = Some(1500);
    let out = fem_exec::run(o);
    assert_eq!(out.status, Status::OutOfMemory);
    let text = out.render();
    assert!(text.contains("the mesh topology needs up to"), "{text}");
}

#[test]
fn output_fields_must_exist() {
    let p = Project::new();
    let text = format!("{POISSON}\n[output]\nfields = [\"u\", \"w\"]\n");
    let out = fem_exec::check(p.opts(&p.problem("fields.toml", &text)));
    assert_eq!(out.status, Status::PlanFailed);
    let text = out.render();
    assert!(text.contains("`w` is not a field"), "{text}");
}

#[test]
fn lists_that_do_not_fit_are_plan_errors() {
    let p = Project::new();
    for (k, (kappa, why)) in [
        (
            r#"kappa = { expr = [["2.0", "0.5"], ["0.5"]] }"#,
            "row 2 has 1 entries",
        ),
        (
            r#"kappa = [["2 Pa", "1 N"], ["0 Pa", "2 Pa"]]"#,
            "row 1, column 2",
        ),
        (r#"kappa = ["2 Pa", "2 m"]"#, "entry 2 is in m"),
        // A vector where the form needs a matrix.
        ("kappa = [2, 0.5]", "kappa"),
        ("kappa = [[1, 0, 0], [0, 1, 0]]", "dot"),
    ]
    .iter()
    .enumerate()
    {
        let f = p.problem(&format!("bad{k}.toml"), &anisotropic(kappa));
        let out = fem_exec::check(p.opts(&f));
        assert_eq!(out.status, Status::PlanFailed, "{kappa}");
        let text = out.render();
        assert!(text.contains(why), "{kappa}: {text}");
    }
}
