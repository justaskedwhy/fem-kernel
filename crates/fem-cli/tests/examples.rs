//! The standard examples through the real `fem run`, with the reference
//! modules built and laid out as they ship. Each example checks itself
//! (`[expect]`), so a zero exit code means its known answer was found.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

mod support;
use support::{copy_dir, modules, root, text};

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

/// Runs every problem file of an example's folder; gives the projects they
/// ran in, by file name.
fn example(folder: &str) -> Vec<(String, tempfile::TempDir)> {
    let dir = root().join("examples").join(folder);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("the example's folder")
        .map(|e| e.expect("an entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no problem file in {folder}");
    let mut ran = Vec::new();
    for f in files {
        let (o, project) = fem(&f, &["--out", "r"]);
        let t = text(&o);
        assert!(o.status.success(), "{}:\n{t}", f.display());
        assert!(
            t.contains("expect pass"),
            "{} checks nothing:\n{t}",
            f.display()
        );
        let name = f.file_name().expect("a file").to_string_lossy();
        ran.push((name.into_owned(), project));
    }
    ran
}

#[test]
fn e01_poisson() {
    example("E01_poisson");
}

#[test]
fn e02_poisson_3d() {
    example("E02_poisson_3d");
}

#[test]
fn e03_cooks_membrane() {
    example("E03_cooks_membrane");
}

/// E3 with CG and multigrid: the kernel tells the module the rigid-body
/// modes (D-025), and a copy of the module that does not ask for them
/// needs many more iterations.
#[test]
fn e03_with_rigid_body_modes_in_multigrid() {
    let dir = tempfile::tempdir().unwrap();
    copy_dir(&root().join("examples/E03_cooks_membrane"), dir.path());
    let f = dir.path().join("cg.toml");
    let slot = "schema = \"fem.problem/1.0\"\ninclude = [\"problem.toml\"]\n[linalg.default]\n\
                use = \"fem.ref.cg_amg@^1\"\nparams = { method = \"cg\", preconditioner = \"amg\" }\n";
    std::fs::write(&f, slot).unwrap();
    let plain = dir.path().join("modules");
    copy_dir(modules(), &plain);
    let ports = "aux_ports = [\"near_nullspace\", \"field_split\"]\n";
    let mut cut = 0;
    for e in std::fs::read_dir(&plain).unwrap().map(Result::unwrap) {
        let m = e.path().join("fem-module.toml");
        let old = std::fs::read_to_string(&m).unwrap();
        if old.contains(ports) {
            std::fs::write(&m, old.replace(ports, "")).unwrap();
            cut += 1;
        }
    }
    assert_eq!(cut, 1);
    let iterations = |modules: &Path| {
        let project = tempfile::tempdir().unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_fem"))
            .env("FEM_BUILTIN_MODULES", modules)
            .arg("run")
            .arg(&f)
            .args(["--out", "r", "--project"])
            .arg(project.path())
            .output()
            .expect("fem runs");
        assert!(o.status.success(), "{}", text(&o));
        let r = std::fs::read(project.path().join("runs/r/report.json")).unwrap();
        let r: serde_json::Value = serde_json::from_slice(&r).unwrap();
        r["linalg"]["default"]["iterations"].as_u64().unwrap()
    };
    let (told, not) = (iterations(modules()), iterations(&plain));
    println!("CG iterations: {told} with the modes, {not} without");
    assert!(
        told > 0 && 2 * told < not,
        "{told} with the modes, {not} without"
    );
}

#[test]
fn e04_stokes() {
    example("E04_stokes");
}

#[test]
fn e07_elastic_wave() {
    example("E07_elastic_wave");
}

#[test]
fn e08_advection_diffusion() {
    example("E08_advection_diffusion");
}

#[test]
fn e09_nonlinear_diffusion() {
    example("E09_nonlinear_diffusion");
}

#[test]
fn e10_neo_hookean() {
    example("E10_neo_hookean");
}

#[test]
fn e11_thermoelasticity() {
    example("E11_thermoelasticity");
}

#[test]
fn e13_laplace_eigenvalues() {
    example("E13_laplace_eigenvalues");
}

/// The two eigenvalues closest to a target, 10 pi^2 twice.
#[test]
fn e13_with_a_target() {
    let file = root().join("examples/E13_laplace_eigenvalues/problem.toml");
    let whole = std::fs::read_to_string(file).unwrap();
    let (problem, _) = whole.split_once("[expect.exact]").unwrap();
    let target = "nev = 2\nwhich = \"target\"\ntarget = 100";
    let mut t = problem.replace("nev = 10", target);
    assert!(t.contains(target));
    t += "[expect]\n";
    for k in 0..2 {
        let v = 10.0 * PI * PI;
        t += &format!("\"eigen.value[{k}]\" = {{ value = {v}, rtol = 1e-2 }}\n");
    }
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("target.toml");
    std::fs::write(&file, t).unwrap();
    let (o, _project) = fem(&file, &[]);
    let t = text(&o);
    assert!(o.status.success() && t.contains("expect pass"), "{t}");
}

#[test]
fn e15_adaptive_l_shape() {
    example("E15_adaptive_l_shape");
}

#[test]
fn e16_sphere() {
    example("E16_sphere");
}

#[test]
fn e18_flux_and_robin() {
    example("E18_flux_and_robin");
}

#[test]
fn e19_vibrating_cantilever() {
    example("E19_vibrating_cantilever");
}

#[test]
fn e14_dg_poisson() {
    example("E14_dg_poisson");
}

/// E6 also writes files: one for each output time, that `fem view` finds and
/// that hold what the VTKHDF format asks for.
#[test]
fn e06_heat_with_vtkhdf_files() {
    for (name, project) in example("E06_heat") {
        let run = project.path().join("runs/r");
        let files = fem_tools::view_files(&run).expect("files to view");
        assert_eq!(files.len(), 5, "{name}: {files:?}");
        for (k, f) in files.iter().enumerate() {
            let t = 0.025 * k as f64;
            check_vtkhdf(f, t, (-2.0 * PI * PI * t).exp())
                .unwrap_or_else(|e| panic!("{name}, {}: {e}", f.display()));
        }
    }
}

/// The groups, attributes and sizes of an unstructured grid in VTKHDF, with
/// `u` at its nodes and `top` as the largest value.
fn check_vtkhdf(file: &Path, time: f64, top: f64) -> hdf5::Result<()> {
    let h = hdf5::File::open(file)?;
    let root = h.group("VTKHDF")?;
    let version = root.attr("Version")?.read_raw::<i64>()?;
    assert_eq!(version.len(), 2);
    let kind = root.attr("Type")?;
    let kind = kind.read_scalar::<hdf5::types::FixedAscii<16>>()?;
    assert_eq!(kind.as_str(), "UnstructuredGrid");
    let size = |n: &str| Ok::<_, hdf5::Error>(root.dataset(n)?.read_raw::<i64>()?[0] as usize);
    let (points, cells) = (size("NumberOfPoints")?, size("NumberOfCells")?);
    assert_eq!((points, cells), (81, 64));
    // Links into results.h5 included.
    assert_eq!(root.dataset("Points")?.shape(), [points, 3]);
    let conn = root.dataset("Connectivity")?.read_raw::<i64>()?;
    assert_eq!(conn.len(), size("NumberOfConnectivityIds")?);
    assert!(conn.iter().all(|&c| (0..points as i64).contains(&c)));
    let offsets = root.dataset("Offsets")?.read_raw::<i64>()?;
    assert_eq!(offsets.len(), cells + 1);
    assert_eq!(offsets[cells] as usize, conn.len());
    // 9 = VTK_QUAD.
    let types = root.dataset("Types")?.read_raw::<u8>()?;
    assert_eq!(types, vec![9; cells]);
    let u = root.dataset("PointData/u")?.read_raw::<f64>()?;
    assert_eq!(u.len(), points);
    let max = u.iter().copied().fold(f64::MIN, f64::max);
    assert!((max - top).abs() < 5e-3, "{max} vs {top} at t = {time}");
    let t = root.dataset("FieldData/TimeValue")?.read_raw::<f64>()?;
    assert!((t[0] - time).abs() < 1e-12, "{t:?} vs {time}");
    Ok(())
}

/// A quadrature module named in the problem file replaces the kernel's rules.
#[test]
fn e01_with_the_gauss_module() {
    let f = root().join("examples/E01_poisson/problem.toml");
    let args = [
        "--set",
        "fields.u.space.quadrature=fem.ref.gauss@^1",
        "--set",
        "expect.convergence.levels=4",
        "--out",
        "r",
    ];
    let (o, p) = fem(&f, &args);
    assert!(o.status.success(), "{}", text(&o));
    let rec = std::fs::read_to_string(p.path().join("runs/r/run.json")).expect("run.json");
    assert!(rec.contains("fem.ref.gauss@"), "the module was not called");
}

/// A run goes on from the checkpoint of an earlier one and ends with the
/// same answer, in a folder of its own.
#[test]
fn resume_goes_on_from_the_last_checkpoint() {
    let f = root().join("examples/E07_elastic_wave/central_difference.toml");
    let every = ["--set", "checkpoint.every.every_steps=100"];
    let (o, p) = fem(&f, &[&every[..], &["--out", "a"]].concat());
    assert!(o.status.success(), "{}", text(&o));
    let project = p.path().to_str().expect("UTF-8");
    for (out, resume) in [("b", vec!["--resume", "a"]), ("c", vec!["--resume"])] {
        let args = [&every[..], &["--out", out], &resume].concat();
        let o = Command::new(env!("CARGO_BIN_EXE_fem"))
            .env("FEM_BUILTIN_MODULES", modules())
            .arg("run")
            .arg(&f)
            .args(["--project", project])
            .args(args)
            .output()
            .expect("fem runs");
        assert!(o.status.success(), "{}", text(&o));
        let rec = |r: &str| -> serde_json::Value {
            let f = p.path().join("runs").join(r).join("run.json");
            serde_json::from_slice(&std::fs::read(f).expect("run.json")).expect("JSON")
        };
        assert_eq!(rec(out)["steps"], rec("a")["steps"]);
        assert_eq!(rec(out)["expect"], rec("a")["expect"]);
        // Only the 50 steps after step 200 were computed.
        let calls = |r: &serde_json::Value| {
            let all = r["module_calls"].as_array().expect("module_calls");
            let of = |m: &str| m.starts_with("fem.ref.newmark@");
            let one = all.iter().find(|m| m["module"].as_str().is_some_and(of));
            one.expect("the integrator")["calls"].as_i64().unwrap()
        };
        // And a few calls that begin and end the module, or save its state.
        let (whole, rest) = (calls(&rec("a")), calls(&rec(out)));
        assert!((250..=258).contains(&whole), "{whole}");
        assert!((50..=58).contains(&rest), "{rest}");
    }
}

/// Ctrl-C, then `--resume`: bit for bit what a run without a break gives,
/// with the integrators that keep a history (D-102).
#[test]
fn an_interrupted_run_goes_on_where_it_stopped() {
    let modules = modules();
    for (name, form, initial, integrator) in [
        (
            "bdf2",
            "dt(u)*v*dx + inner(grad(u), grad(v))*dx = 0",
            "",
            "use = \"fem.ref.bdf@^1\"\nparams = { order = 2, adaptive = true, atol = 1e-6 }",
        ),
        (
            "newmark",
            "dt2(u)*v*dx + inner(grad(u), grad(v))*dx = 0",
            "rate = 0",
            "use = \"fem.ref.newmark@^1\"",
        ),
    ] {
        let project = tempfile::tempdir().expect("a folder");
        let f = project.path().join("problem.toml");
        let problem = format!(
            r#"
schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "square"
[mesher]
use = "fem.ref.box_mesher@^1"
params = {{ cells = 12, cell = "quad" }}
[fields.u]
space = {{ degree = 2 }}
units = "1"
[equations]
weak_form = "{form}"
[[bc]]
field = "u"
on = ["left", "right", "bottom", "top"]
value = 0
[initial.u]
value = {{ expr = "sin(pi*x)*sin(pi*y)" }}
{initial}
[time]
end = 0.4
dt0 = 0.002
[time_integrator]
{integrator}
[output]
times = {{ every = 0.02 }}
[checkpoint]
every = {{ every_steps = 5 }}
[linalg.default]
use = "fem.ref.direct@^1"
"#
        );
        std::fs::write(&f, problem).expect("written");
        let run = |out: &str, resume: &[&str]| {
            let mut c = Command::new(env!("CARGO_BIN_EXE_fem"));
            c.env("FEM_BUILTIN_MODULES", modules)
                .args(["run", "--out", out, "--project"])
                .arg(project.path())
                .arg(&f)
                .args(resume);
            c
        };
        let folder = |r: &str| project.path().join("runs").join(r);
        let rec = |r: &str| -> serde_json::Value {
            let text = std::fs::read(folder(r).join("run.json")).expect("run.json");
            serde_json::from_slice(&text).expect("JSON")
        };
        let whole = run("whole", &[]).output().expect("fem runs");
        assert!(whole.status.success(), "{name}: {}", text(&whole));

        let mut cut = run("cut", &[]).spawn().expect("fem runs");
        let begun = || {
            let mut dirs = std::fs::read_dir(folder("cut").join("checkpoints")).ok()?;
            dirs.next()
        };
        while begun().is_none() && cut.try_wait().expect("a child").is_none() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let int = Command::new("kill")
            .args(["-INT", &cut.id().to_string()])
            .status();
        assert!(int.expect("kill runs").success());
        assert_eq!(cut.wait().expect("a child").code(), Some(130), "{name}");
        let steps = |r: &str| rec(r)["steps"].as_u64().expect("steps");
        assert!(steps("cut") > 4 && steps("cut") < steps("whole"), "{name}");

        let rest = run("rest", &["--resume", "cut"]).output();
        let rest = rest.expect("fem runs");
        assert!(rest.status.success(), "{name}: {}", text(&rest));
        assert_eq!(steps("rest"), steps("whole"), "{name}");
        // Only built-in modules: the modules are tested (D-023).
        assert_eq!(rec("rest")["modules_tested"], true, "{name}");
        // Names, times and hashes of every output.
        assert_eq!(rec("rest")["outputs"], rec("whole")["outputs"], "{name}");
    }
}

/// The bytes of every dataset of a file, by path.
fn datasets(g: &hdf5::Group, into: &mut BTreeMap<String, Vec<u64>>) {
    for d in g.datasets().expect("datasets") {
        let numbers = d.dtype().expect("a type").is::<f64>();
        let bits = match numbers {
            true => d
                .read_raw::<f64>()
                .map(|v| v.iter().map(|x| x.to_bits()).collect()),
            false => d
                .read_raw::<i64>()
                .map(|v| v.iter().map(|&x| x as u64).collect()),
        };
        into.insert(d.name(), bits.unwrap_or_default());
    }
    for g in g.groups().expect("groups") {
        datasets(&g, into);
    }
}

/// Whole runs on 1 and on 16 threads write the same numbers to the last bit
/// (D-137): large deformations, a mixed space, time steps, coupled fields,
/// eigenvalues, interior facets and a curved mesh.
#[test]
fn runs_are_bit_identical_across_threads() {
    for problem in [
        "E03_cooks_membrane/problem.toml",
        "E04_stokes/problem.toml",
        "E07_elastic_wave/problem.toml",
        "E10_neo_hookean/problem.toml",
        "E11_thermoelasticity/problem.toml",
        "E13_laplace_eigenvalues/p1_tri.toml",
        "E14_dg_poisson/p2.toml",
        "E16_sphere/p2.toml",
    ] {
        let file = root().join("examples").join(problem);
        let on = |threads: &str| {
            let (o, project) = fem(&file, &["--out", "r", "--threads", threads]);
            assert!(o.status.success(), "{problem}:\n{}", text(&o));
            let h5 = project.path().join("runs/r/results.h5");
            let mut all = BTreeMap::new();
            datasets(&hdf5::File::open(h5).expect("results.h5"), &mut all);
            all
        };
        let (one, many) = (on("1"), on("16"));
        assert!(one.values().any(|v| v.len() > 16), "{problem}: no results");
        assert!(one.keys().eq(many.keys()), "{problem}");
        for (name, bits) in &one {
            assert!(*bits == many[name], "{problem}: {name} differs");
        }
    }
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

/// JSON with every part on one line that fits there.
fn compact(v: &Value, depth: usize, out: &mut String) {
    let line = v.to_string();
    if line.len() + 2 * depth <= 110 {
        *out += &line;
        return;
    }
    let pad = "  ".repeat(depth + 1);
    let (open, close, items): (_, _, Vec<(String, &Value)>) = match v {
        Value::Array(l) => ('[', ']', l.iter().map(|x| (String::new(), x)).collect()),
        Value::Object(m) => {
            let all = m.iter().map(|(k, x)| (format!("\"{k}\": "), x));
            ('{', '}', all.collect())
        }
        _ => {
            *out += &line;
            return;
        }
    };
    out.push(open);
    for (k, (key, x)) in items.iter().enumerate() {
        *out += if k == 0 { "\n" } else { ",\n" };
        *out += &(pad.clone() + key);
        compact(x, depth + 1, out);
    }
    *out += &format!("\n{}{close}", "  ".repeat(depth));
}

/// Leaves out what a build or a machine decides: hashes and folders.
fn neutral(v: &mut Value) {
    match v {
        Value::Object(m) => {
            m.retain(|k, _| !k.contains("hash") && k != "root");
            m.values_mut().for_each(neutral);
        }
        Value::Array(l) => l.iter_mut().for_each(neutral),
        Value::String(s) if s.starts_with('/') => *s = "(a path)".into(),
        _ => {}
    }
}

#[test]
fn e20_layered_wall() {
    example("E20_layered_wall");
}

#[test]
fn e21_damped_slab() {
    example("E21_damped_slab");
}

/// P2 displacements alone passed the only check of the example about locking
/// (review 11, item 5).
#[test]
fn the_coarse_mesh_of_e3_tells_locking() {
    let dir = tempfile::tempdir().unwrap();
    copy_dir(&root().join("examples/E03_cooks_membrane"), dir.path());
    let mixed = std::fs::read_to_string(dir.path().join("nearly_incompressible.toml")).unwrap();
    let alone = mixed
        .replace("- p*div(v)*dx", "+ lambda*div(u)*div(v)*dx")
        .replace(
            "-q*div(u)*dx - p*q/lambda*dx",
            "p*q*dx + lambda*div(u)*q*dx",
        );
    std::fs::write(dir.path().join("nearly_incompressible.toml"), alone).unwrap();
    let run = |file: &str| {
        let o = Command::new(env!("CARGO_BIN_EXE_fem"))
            .env("FEM_BUILTIN_MODULES", modules())
            .args(["run", "--project"])
            .arg(dir.path())
            .arg(dir.path().join(file))
            .output()
            .unwrap();
        (o.status.code(), text(&o))
    };
    assert_eq!(run("nearly_incompressible.toml").0, Some(0));
    let (code, said) = run("nearly_incompressible_coarse.toml");
    assert_eq!(code, Some(5), "{said}");
}

/// The plan of every example is the one in `snapshots/plans`: what runs, in
/// which order, with which operators and settings.
#[test]
fn golden_plans() {
    let kept = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/snapshots/plans");
    let bless = std::env::var_os("FEM_BLESS").is_some();
    let mut seen = Vec::new();
    let mut wrong = String::new();
    let folders = std::fs::read_dir(root().join("examples")).unwrap();
    for f in folders.flat_map(|d| std::fs::read_dir(d.unwrap().path()).into_iter().flatten()) {
        let f = f.unwrap().path();
        if f.extension().is_none_or(|x| x != "toml") {
            continue;
        }
        let project = tempfile::tempdir().unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_fem"))
            .env("FEM_BUILTIN_MODULES", modules())
            .arg("check")
            .arg(&f)
            .arg("--project")
            .arg(project.path())
            .args(["--threads", "4", "--mem", "4 GiB"])
            .output()
            .unwrap();
        assert!(o.status.success(), "{}:\n{}", f.display(), text(&o));
        let run = std::fs::read_dir(project.path().join(".fem/check")).unwrap();
        let plan = run.last().unwrap().unwrap().path().join("plan.json");
        let mut plan: Value = serde_json::from_slice(&std::fs::read(plan).unwrap()).unwrap();
        neutral(&mut plan);
        let mut new = String::new();
        compact(&plan, 0, &mut new);
        new.push('\n');
        let folder = f.parent().unwrap().file_name().unwrap().to_string_lossy();
        let name = format!("{folder}-{}.json", f.file_stem().unwrap().to_string_lossy());
        let file = kept.join(&name);
        seen.push(name.clone());
        if bless {
            std::fs::create_dir_all(&kept).unwrap();
            std::fs::write(&file, &new).unwrap();
            continue;
        }
        let old = std::fs::read_to_string(&file).unwrap_or_default();
        if old != new {
            let at = old.lines().zip(new.lines()).position(|(a, b)| a != b);
            let at = at.unwrap_or(old.lines().count().min(new.lines().count()));
            let line = |t: &str| t.lines().nth(at).unwrap_or("(the end)").to_string();
            let (new, old) = (line(&new), line(&old));
            wrong += &format!("{name}:{} is\n  {new}\nand was\n  {old}\n", at + 1);
        }
    }
    assert!(
        wrong.is_empty(),
        "{wrong}If that is meant: FEM_BLESS=1 cargo test -p fem-cli --test examples golden_plans"
    );
    // No plan of an example that is gone.
    let mut there: Vec<String> = std::fs::read_dir(&kept)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    there.sort();
    seen.sort();
    assert_eq!(there, seen);
}
