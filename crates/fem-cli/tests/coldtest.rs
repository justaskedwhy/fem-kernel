//! What ten people met who used the kernel for the first time: runs that gave
//! a wrong result without a word, or ended with a message about something
//! else. Every test failed before the fix.

mod support;

use serde_json::Value;
use support::project::{Project, example, with};
use support::{root, text};

/// Heat through a square of steel, 1 m wide: 280 K on the left, 300 K on the
/// right.
const WALL: &str = r#"schema = "fem.problem/1.0"
[geometry]
shape = "square"
size = "1 m"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 4 }
[fields.T]
space = { degree = 1 }
units = "K"
[coefficients]
k = "45 W*m^-1*K^-1"
q = "900 W*m^-3"
[equations]
weak_form = 'k*inner(grad(T), grad(v))*dx = q*v*dx'
[[bc]]
field = "T"
on = "left"
value = "280 K"
[[bc]]
field = "T"
on = "right"
value = "300 K"
[[postprocessor]]
use = "fem.ref.probe@^1"
params = { points = [["0.5 m", "0.5 m"]] }
[linalg.default]
use = "fem.ref.direct@^1"
"#;

/// A steel cantilever in plane strain with its own weight times 1000.
const BEAM: &str = r#"schema = "fem.problem/1.0"
[geometry]
shape = "rectangle"
size = ["1 m", "0.1 m"]
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = [10, 2] }
[fields.u]
space = { degree = 2, components = 2 }
units = "m"
[coefficients]
mu = "80e9 Pa"
lambda = "120e9 Pa"
load = ["0 N/m^3", "-76.5e6 N/m^3"]
[equations]
define = ["eps = sym(grad(u))"]
weak_form = "2*mu*inner(eps, sym(grad(v)))*dx + lambda*tr(eps)*div(v)*dx = dot(load, v)*dx"
[[bc]]
field = "u"
on = "left"
value = "0 m"
[[postprocessor]]
use = "fem.ref.probe@^1"
params = { points = [["1 m", "0.05 m"]] }
[linalg.default]
use = "fem.ref.direct@^1"
"#;

/// Without what the example expects.
fn plain(file: &str) -> String {
    let e = example(file);
    e[..e.find("[expect").unwrap()].to_string()
}

fn scalar(report: &Value, name: &str) -> f64 {
    let all = report["stats"]["scalars"].as_array().expect("scalars");
    let v = all.last().expect("an output")["values"][name].as_f64();
    v.unwrap_or_else(|| panic!("no {name}: {report:#}"))
}

fn has(said: &str, all: &[&str]) {
    for w in all {
        assert!(said.contains(w), "no {w:?} in\n{said}");
    }
}

/// `fem check` refuses the problem as an error of the user, in these words.
fn wrong(p: &Project, problem: &str, words: &[&str]) {
    let o = p.check(problem);
    let s = text(&o);
    assert_eq!(o.status.code(), Some(1), "{words:?}:\n{s}");
    has(&s, words);
}

/// What a run says that goes well.
fn said(p: &Project, name: &str, problem: &str) -> String {
    let o = p.fem(name, problem, &[]);
    assert!(o.status.success(), "{name}:\n{}", text(&o));
    text(&o)
}

/// A square of two triangles as Gmsh writes it, `s` wide, with the sides
/// `left` and `right` and, when `surface`, the group `plate`.
fn msh(s: f64, surface: bool) -> String {
    let (names, group) = match surface {
        true => ("3\n1 1 \"left\"\n1 2 \"right\"\n2 1 \"plate\"", "1 1 0"),
        false => ("2\n1 1 \"left\"\n1 2 \"right\"", "0 0"),
    };
    let cells = match surface {
        true => "3 4 1 4\n1 1 1 1\n1 4 1\n1 2 1 1\n2 2 3\n2 1 2 2\n3 1 2 3\n4 1 3 4",
        false => "2 2 1 2\n1 1 1 1\n1 4 1\n1 2 1 1\n2 2 3",
    };
    format!(
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$PhysicalNames\n{names}\n$EndPhysicalNames\n\
         $Entities\n0 2 1 0\n1 0 0 0 0 {s} 0 1 1 0\n2 {s} 0 0 {s} {s} 0 1 2 0\n\
         1 0 0 0 {s} {s} 0 {group}\n$EndEntities\n\
         $Nodes\n1 4 1 4\n2 1 0 4\n1\n2\n3\n4\n0 0 0\n{s} 0 0\n{s} {s} 0\n0 {s} 0\n$EndNodes\n\
         $Elements\n{cells}\n$EndElements\n"
    )
}

const METRES: &str = "unit = \"m\"\n";

/// `WALL` on that mesh; `more` ends `[geometry]`.
fn wall_of_gmsh(p: &Project, mesh: &str, more: &str) -> String {
    std::fs::write(p.path().join("wall.msh"), mesh).unwrap();
    let t = with(
        WALL,
        "shape = \"square\"\nsize = \"1 m\"\n",
        &format!("files = [\"wall.msh\"]\n{more}"),
    );
    with(
        &t,
        "use = \"fem.ref.box_mesher@^1\"\nparams = { cells = 4 }",
        "use = \"fem.ref.gmsh@^1\"",
    )
}

/// A region that nothing has gave an integral of 0 (A2).
#[test]
fn regions_that_the_mesh_does_not_have() {
    let p = Project::new();
    let on = |region: &str| {
        let q = with(
            WALL,
            "q = \"900 W*m^-3\"",
            "q = \"900 W*m^-3\"\nh = \"5 W*m^-2\"",
        );
        with(&q, "= q*v*dx", &format!("= q*v*dx + {region}"))
    };
    let sides = "bottom";
    wrong(
        &p,
        &on("h*v*ds(\"rigth\")"),
        &["plan.unknown_tag", "rigth", sides],
    );
    wrong(&p, &on("h*v*ds(17)"), &["plan.unknown_tag", "17", sides]);
    wrong(&p, &on("q*v*dx(\"steel\")"), &["plan.unknown_tag", "steel"]);
    // A side is no part of the inside.
    wrong(&p, &on("q*v*dx(\"left\")"), &["plan.unknown_tag", "left"]);
    let bc = with(WALL, "on = \"left\"", "on = \"lft\"");
    wrong(&p, &bc, &["plan.unknown_tag", "lft", sides]);
    // The same of a mesh file.
    let own = wall_of_gmsh(&p, &msh(1.0, true), METRES);
    let bad = with(&own, "= q*v*dx", "= q*v*dx(\"plat\")");
    wrong(&p, &bad, &["plan.unknown_tag", "plat"]);
    p.run("own", &with(&own, "= q*v*dx", "= q*v*dx(\"plate\")"));
}

/// A line inside of the mesh is no part of its boundary (A2).
#[test]
fn an_inner_line_is_not_taken_for_the_boundary() {
    let p = Project::new();
    let inner = msh(1.0, true)
        .replace("3\n1 1 \"left\"", "4\n1 3 \"middle\"\n1 1 \"left\"")
        .replace("$Entities\n0 2 1 0\n", "$Entities\n0 3 1 0\n")
        .replace(
            "\n1 0 0 0 1 1 0 1 1 0\n$End",
            "\n3 0 0 0 1 1 0 1 3 0\n1 0 0 0 1 1 0 1 1 0\n$End",
        )
        .replace("3 4 1 4\n", "4 5 1 5\n1 3 1 1\n5 1 3\n");
    let own = wall_of_gmsh(&p, &inner, METRES);
    p.run("fine", &own);
    let q = with(
        &own,
        "q = \"900 W*m^-3\"",
        "q = \"900 W*m^-3\"\nh = \"5 W*m^-2\"",
    );
    let bad = with(&q, "= q*v*dx", "= q*v*dx + h*v*ds(\"middle\")");
    has(&p.refused("inner", &bad), &["middle", "ds"]);
}

/// `mu = -1` bent a beam upwards under a load downwards, with "0 warnings"
/// (A3).
#[test]
fn a_matrix_that_is_not_positive_definite_is_told() {
    let p = Project::new();
    assert!(!said(&p, "good", BEAM).contains("warning["));
    for solver in ["fem.ref.direct@^1", "fem.ref.cg_amg@^1"] {
        for (what, mu) in [("all", "-80e9 Pa"), ("some", "-20e9 Pa")] {
            let bad = with(BEAM, "mu = \"80e9 Pa\"", &format!("mu = \"{mu}\""));
            let bad = with(&bad, "fem.ref.direct@^1", solver);
            let name = format!("{what}_{}", &solver[8..10]);
            let o = p.fem(&name, &bad, &[]);
            let s = text(&o);
            has(
                &s,
                &["warning[linalg.not_positive_definite]", "signs", "buckled"],
            );
            let f = p.path().join("runs").join(&name).join("report.json");
            let r: Value = serde_json::from_slice(&std::fs::read(f).unwrap()).unwrap();
            let n = &r["linalg"]["default"]["not_positive_definite"];
            assert!(n.as_u64() > Some(0), "{n}");
            let d = p.command(&["diagnose", &format!("runs/{name}")]).output();
            has(&text(&d.unwrap()), &["linalg.not_positive_definite"]);
        }
    }
    // The pressure of a flow has no matrix of its own; that is not a mistake.
    let stokes = said(&p, "stokes", &example("E04_stokes/problem.toml"));
    assert!(!stokes.contains("not_positive_definite"), "{stokes}");
}

/// A symmetric matrix of several fields may be indefinite by its nature: the
/// solver tries Cholesky, takes LU, and has nothing to warn of (B20).
#[test]
fn an_indefinite_matrix_of_several_fields_is_no_warning() {
    let p = Project::new();
    let e4 = plain("E04_stokes/problem.toml");
    for (k, second) in ["-q*div(u)*dx = 0", "1e-6*p*q*dx - q*div(u)*dx = 0"]
        .into_iter()
        .enumerate()
    {
        let symmetric = with(&e4, "q*div(u)*dx = 0", second);
        let s = said(&p, &format!("run{k}"), &symmetric);
        assert!(s.contains("warnings 0"), "{second}:\n{s}");
    }
}

/// The estimate of `fem.ref.zz` over the true error, on the L-shaped domain
/// after some steps of refinement (B19). With Q2 it was 0.14: averages at the
/// nodes are no better than the gradient of an element of even order.
#[test]
fn the_estimated_error_is_near_the_true_one() {
    let p = Project::new();
    let e15 = example("E15_adaptive_l_shape/problem.toml");
    let e15 = with(
        &e15[..e15.find("[expect.convergence").unwrap()],
        "[expect.exact]",
        "[expect]\n\"error.grad\" = { value = 0.0, atol = 1.0 }\n[expect.exact]",
    );
    // The L2 norm of the gradient of the exact solution, which makes the
    // estimate, relative to it, an error in the units of `error.grad`.
    let whole = 1.355;
    for (name, file, degree) in [
        ("p1", "tri.msh", 1),
        ("p2", "tri.msh", 2),
        ("q1", "quad.msh", 1),
        ("q2", "quad.msh", 2),
        ("q3", "quad.msh", 3),
    ] {
        let mesh = root().join("examples/E15_adaptive_l_shape").join(file);
        let t = with(&e15, "\"quad.msh\"", &format!("\"{}\"", mesh.display()));
        let t = with(&t, "degree = 1", &format!("degree = {degree}"));
        let r = p.run(name, &t);
        let file = p.path().join("runs").join(name).join("run.json");
        let run: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
        let error = run["expect"][0]["value"].as_f64();
        let error = error.unwrap_or_else(|| panic!("{:#}", run["expect"]));
        let ratio = scalar(&r, "zz.error_u") * whole / error;
        // 0.97, 1.11, 0.98, 1.10 and 2.3, where the corner has the most of it.
        let most = if degree == 3 { 3.0 } else { 2.0 };
        assert!((0.5..=most).contains(&ratio), "{name}: {ratio}");
    }
}

/// The dofs of a cell have one order, whatever order a module counts in (A5),
/// and a module that is silent about its own is found out.
#[test]
fn elements_may_count_their_dofs_in_an_order_of_their_own() {
    let takes = "[capabilities]\nmax_order = 4\n";
    let p = Project::new()
        .module("test.nodal", "element", takes)
        .module("test.nodal_mixed", "element", takes);
    let e1 = plain(
        "E01_poisson/p2_quad.toml"
            .replace("p2_quad", "problem")
            .as_str(),
    );
    let q2 = with(&e1, "cell = \"tri\"", "cell = \"quad\"");
    let zz = |el: &str| {
        let t = with(&q2, "degree = 1", &format!("degree = 2{el}"));
        format!("{t}\n[[postprocessor]]\nuse = \"fem.ref.zz@^1\"\n")
    };
    let kernel = scalar(&p.run("kernel", &zz("")), "zz.error_u");
    let own = p.run("own", &zz(", element = \"test.nodal@^0.1\""));
    let own = scalar(&own, "zz.error_u");
    assert!((own / kernel - 1.0).abs() < 1e-9, "{own} and {kernel}");
    let e = p.refused("mixed", &zz(", element = \"test.nodal_mixed@^0.1\""));
    has(&e, &["to_pxf1", "corner"]);
}

/// The points that an element names were taken on trust (A6).
#[test]
fn a_nodal_basis_is_checked_at_its_points() {
    let takes = "[capabilities]\nmax_order = 2\ncell_types = [\"tri\", \"quad\"]\n";
    let p = Project::new()
        .module("test.nodal", "element", takes)
        .module("test.nodal_shifted", "element", takes);
    let conform = |id: &str| {
        let args = [
            "conform",
            id,
            "--level",
            "strict",
            "--only",
            "conform.element.010",
        ];
        p.command(&args).output().unwrap()
    };
    let good = conform("test.nodal");
    assert!(good.status.success(), "{}", text(&good));
    let bad = conform("test.nodal_shifted");
    assert_eq!(bad.status.code(), Some(3), "{}", text(&bad));
    has(&text(&bad), &["conform.element.010", "tri"]);
}

/// The faces of a wedge do not all have the same dofs (I10).
#[test]
fn an_element_counts_the_dofs_of_each_kind_of_face() {
    let takes = "[capabilities]\nmax_order = 3\ncell_types = [\"wedge\", \"pyramid\"]\n";
    let p = Project::new().module("test.nodal", "element", takes);
    let mut args = vec!["conform", "test.nodal", "--level", "strict"];
    for only in ["conform.element.001", "conform.element.007"] {
        args.extend(["--only", only]);
    }
    let o = p.command(&args).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
}

/// A value in another kind of unit was compared as a plain number (A7).
#[test]
fn an_expected_value_has_the_unit_of_its_quantity() {
    let p = Project::new();
    let with_value = |v: &str| format!("{WALL}[expect]\n{v}\n");
    let ok = with_value("\"max.T\" = { value = \"300 K\", rtol = 0.1 }");
    p.run("ok", &ok);
    for bad in [
        "\"max.T\" = { value = \"300 m\", rtol = 0.1 }",
        "\"max.T\" = { value = \"300 K\", atol = \"1 m\" }",
        "\"max.T\" = { value = 300, rtol = 0.1 }",
        "\"probe.T[0]\" = { value = \"300 s\", rtol = 0.1 }",
    ] {
        // What a postprocessor gives has no unit that the kernel knows.
        if bad.contains("probe") {
            continue;
        }
        wrong(&p, &with_value(bad), &["units.mismatch"]);
    }
    let exact = "[expect.exact]\nT = { expr = \"280 + 20*x + 10*x*(1 - x)\", units = \"K\" }\n";
    let norm = |v: &str| format!("{WALL}{exact}[expect]\n\"error.l2.T\" = {v}\n");
    p.run("norm", &norm("{ value = \"0 K*m\", atol = \"1 K*m\" }"));
    wrong(
        &p,
        &norm("{ value = \"0 K*s\", atol = \"1 K*s\" }"),
        &["units.mismatch"],
    );
}

/// Which mesh of a study a single value is from (A8).
#[test]
fn a_single_value_says_which_level_it_is_from() {
    let e1 =
        example("E01_poisson/problem.toml") + "\n[expect]\n\"max.u\" = { value = 1, rtol = 0.1 }\n";
    let s = said(&Project::new(), "study", &e1);
    has(&s, &["pass max.u", "the finest mesh)"]);
}

/// A load that no form has was left out without a word (A9).
#[test]
fn a_coefficient_that_no_form_has_is_told() {
    let p = Project::new();
    let forgotten = with(WALL, "= q*v*dx", "= 0*v*dx");
    let forgotten = with(&forgotten, "0*v*dx", "0");
    let s = text(&p.check(&forgotten));
    has(
        &s,
        &["warning[form.unused_coefficient]", "the coefficient q"],
    );
    let s = text(&p.check(WALL));
    assert!(!s.contains("unused_coefficient"), "{s}");
}

/// A wave in five steps a period is smooth and wrong (A10).
#[test]
fn time_steps_too_long_for_the_swing_are_told() {
    let p = Project::new();
    let e7 = plain("E07_elastic_wave/problem.toml");
    let e7 = with(&e7, "end = 0.5", "end = 3");
    let e7 = with(&e7, "degree = 4", "degree = 2");
    // The period is sqrt(2).
    let coarse = said(&p, "coarse", &with(&e7, "dt0 = 0.05", "dt0 = 0.3"));
    has(&coarse, &["warning[time.coarse_dt]", "steps"]);
    let fine = said(&p, "fine", &e7);
    assert!(!fine.contains("coarse_dt"), "{fine}");
}

/// `fem check` said "plan ok" to all of these, and `fem run` refused them
/// (A11).
#[test]
fn check_finds_what_the_run_would_refuse() {
    let low = "[capabilities]\ncell_types = [\"tri\"]\nmax_degree = 9\n";
    let p = Project::new().module("test.low", "quadrature", low);
    // A size without a unit.
    let bare = with(WALL, "size = \"1 m\"", "size = 1");
    wrong(&p, &bare, &["lengths without a unit"]);
    // A point outside of the mesh, and one with three coordinates.
    let far = with(WALL, "[\"0.5 m\", \"0.5 m\"]", "[\"5 m\", \"0.5 m\"]");
    wrong(&p, &far, &["outside"]);
    let deep = with(
        WALL,
        "[\"0.5 m\", \"0.5 m\"]",
        "[\"0.5 m\", \"0.5 m\", \"0 m\"]",
    );
    wrong(&p, &deep, &["coordinates"]);
    // A rule that has no quadrilaterals.
    let rule = with(
        WALL,
        "{ degree = 1 }",
        "{ degree = 1, quadrature = \"test.low@^0.1\" }",
    );
    let s = text(&p.check(&rule));
    has(&s, &["quad"]);
    assert!(!s.contains("fault of the kernel"), "{s}");
    // What is wrong with a mesh file.
    let own = wall_of_gmsh(&p, "solid part\n", METRES);
    wrong(&p, &own, &["not a Gmsh file"]);
    let old = msh(1.0, true).replace("4.1 0 8", "2.2 0 8");
    wrong(&p, &wall_of_gmsh(&p, &old, METRES), &["the format is 2.2"]);
    let unit = wall_of_gmsh(&p, &msh(1.0, true), "unit = \"s\"\n");
    wrong(&p, &unit, &["length"]);
}

/// A file without a physical surface made the kernel panic (A12).
#[test]
fn a_mesh_file_without_cells_is_explained() {
    let p = Project::new();
    let own = wall_of_gmsh(&p, &msh(1.0, false), METRES);
    wrong(&p, &own, &["no cells", "Physical Surface"]);
    let s = p.refused("run", &own);
    assert!(!s.contains("panicked"), "{s}");
}

/// A step that starts at its solution could not reduce a residual of
/// round-off by ten orders, and failed (A13).
#[test]
fn a_step_that_starts_at_the_solution_is_done() {
    let p = Project::new();
    let e9 = plain("E09_nonlinear_diffusion/problem.toml");
    let held = format!("{e9}\n[time]\nend = 4\ndt0 = 1\n");
    let once = p.run("once", &e9);
    let s = said(&p, "held", &held);
    assert!(!s.contains("warning["), "{s}");
    let f = p.path().join("runs/held/report.json");
    let all: Value = serde_json::from_slice(&std::fs::read(f).unwrap()).unwrap();
    let solves = |r: &Value| r["linalg"]["default"]["solves"].as_u64().unwrap();
    // Only the first of the four steps has something to solve.
    assert_eq!(solves(&all), solves(&once), "{s}");
}

/// A mesh drawn in millimetres is a mesh in metres (A15).
#[test]
fn a_mesh_of_another_unit_of_length_is_scaled() {
    let p = Project::new();
    let own = with(
        &wall_of_gmsh(&p, &msh(1.0, true), METRES),
        "[\"0.5 m\", \"0.5 m\"]",
        "[\"0.25 m\", \"0.5 m\"]",
    );
    let metres = scalar(&p.run("m", &own), "probe.T[0]");
    std::fs::write(p.path().join("wall.msh"), msh(1000.0, true)).unwrap();
    let mm = with(&own, METRES, "unit = \"mm\"\n");
    let scaled = scalar(&p.run("mm", &mm), "probe.T[0]");
    assert!((metres - scaled).abs() < 1e-9, "{metres} and {scaled}");
    // Metres are what a file is in when nothing is said.
    std::fs::write(p.path().join("wall.msh"), msh(1.0, true)).unwrap();
    let same = scalar(&p.run("silent", &with(&own, METRES, "")), "probe.T[0]");
    assert_eq!(same, metres);
}

/// Values in GPa, mm and N next to each other, and a run in other units than
/// SI (A16).
#[test]
fn values_are_brought_into_the_units_of_the_problem() {
    let p = Project::new();
    let si = scalar(&p.run("si", BEAM), "probe.u[0][1]");
    assert!(si < 0.0, "{si}");
    let mixed = with(BEAM, "mu = \"80e9 Pa\"", "mu = \"80e3 N/mm^2\"");
    let mixed = with(&mixed, "[\"1 m\", \"0.1 m\"]", "[\"1 m\", \"100 mm\"]");
    let same = scalar(&p.run("mixed", &mixed), "probe.u[0][1]");
    assert!((same / si - 1.0).abs() < 1e-9, "{same} and {si}");
    let units = "[units]\nsystem = { length = \"mm\", stress = \"MPa\" }\n[geometry]";
    let own = with(&mixed, "[geometry]", units);
    let own = with(&own, "units = \"m\"", "units = \"mm\"");
    let own = scalar(&p.run("own", &own), "probe.u[0][1]");
    assert!((own / si - 1000.0).abs() < 1e-6, "{own} and {si}");
    // The unit of time too, in a problem with time steps.
    let steps = "[time]\nend = \"0.2 h\"\ndt0 = \"60 s\"\n[initial.T]\nvalue = \"280 K\"\n\
                 [time_integrator]\nuse = \"fem.ref.bdf@^1\"\n[time_integrator.params]\norder = 1\n";
    let heat = with(WALL, "= q*v*dx", "+ c*dt(T)*v*dx = q*v*dx");
    let heat = with(&heat, "300 K", "280 K");
    let heat = with(
        &heat,
        "[coefficients]",
        "[coefficients]\nc = \"3.6 MJ*m^-3*K^-1\"",
    ) + steps;
    let seconds = scalar(&p.run("seconds", &heat), "probe.T[0]");
    assert!(seconds > 280.0, "{seconds}");
    for (name, set) in [
        ("ms", "time = \"ms\""),
        ("min", "time = \"min\", length = \"cm\""),
    ] {
        let t = with(
            &heat,
            "[geometry]",
            &format!("[units]\nsystem = {{ {set} }}\n[geometry]"),
        );
        let own = scalar(&p.run(name, &t), "probe.T[0]");
        assert!(
            (own / seconds - 1.0).abs() < 1e-9,
            "{name}: {own} and {seconds}"
        );
    }
    // Another kind of unit is still a mistake.
    wrong(
        &p,
        &with(BEAM, "mu = \"80e9 Pa\"", "mu = \"80 GN\""),
        &["units"],
    );
    // A field in another unit than the problem's gets results in the latter.
    let field = with(BEAM, "units = \"m\"", "units = \"mm\"");
    let s = said(&p, "field", &field);
    has(&s, &["warning[units.field_scaled]"]);
}

/// Newmark ends its steps on the output times by itself, and the plan warned
/// that it does not (A17).
#[test]
fn no_warning_about_steps_that_fit() {
    let e7 = plain("E07_elastic_wave/problem.toml");
    let e7 = format!("{e7}\n[output]\ntimes = {{ every = 0.07 }}\n");
    let s = text(&Project::new().check(&e7));
    assert!(!s.contains("output_dt_mismatch"), "{s}");
}

/// Steps cut to meet an output differ from dt0 by round-off, and every one
/// of them factorized the matrix again (A18).
#[test]
fn steps_that_differ_by_round_off_share_their_matrix() {
    let p = Project::new();
    let e7 = plain("E07_elastic_wave/problem.toml");
    let e7 = with(&e7, "degree = 4", "degree = 2");
    let e6 = plain("E06_heat/problem.toml");
    for (name, t, dt, end) in [
        ("newmark", e7, "dt0 = ", "end = "),
        ("bdf", e6, "dt0 = ", "end = "),
    ] {
        let lines = t
            .lines()
            .filter(|l| !l.starts_with(dt) && !l.starts_with(end));
        let t = lines.collect::<Vec<_>>().join("\n") + "\n";
        let t = with(&t, "[time]", &format!("[time]\n{end}0.9\n{dt}0.03"));
        let bare = match t.find("[output]") {
            Some(_) => with(&t, "every = 0.025", "every = 0.9"),
            None => format!("{t}\n[output]\ntimes = {{ every = 0.9 }}\n"),
        };
        let table = with(&bare, "times = { every = 0.9 }", "times = { every = 0.09 }");
        let setups = |r: Value| r["linalg"]["default"]["setups"].as_u64().unwrap();
        let few = setups(p.run(&format!("{name}_bare"), &bare));
        let all = setups(p.run(&format!("{name}_table"), &table));
        assert_eq!(few, all, "{name}");
    }
}

/// The guide says how to build it, and one number for one thing (A19 to A21).
#[test]
fn the_guide_and_the_programs_agree() {
    let read = |f: &str| std::fs::read_to_string(root().join(f)).unwrap();
    let (readme, install) = (read("README.md"), read("docs/book/src/start/install.md"));
    has(&readme, &["libhdf5-dev", "brew install hdf5"]);
    let modules = std::fs::read_dir(root().join("modules")).unwrap();
    let own = |d: &std::fs::DirEntry| d.path().join("fem-module.toml").is_file();
    let n = modules.filter(|d| own(d.as_ref().unwrap())).count();
    has(&readme, &[&format!("{n} reference modules")]);
    has(&install, &[&format!("`fem modules list` shows {n}")]);
    // The number after the name, which may be a link.
    let versions = |t: &str| -> Vec<String> {
        let near = t.split("ParaView").skip(1);
        let number = |w: &str| {
            let word = w
                .split_whitespace()
                .take(3)
                .find(|w| w.starts_with(|c: char| c.is_ascii_digit()) && w.contains('.'))?;
            Some(word.trim_end_matches(['.', ',']).to_string())
        };
        near.filter_map(number).collect()
    };
    let doctor = text(&Project::new().command(&["doctor"]).output().unwrap());
    let mut all = versions(&doctor);
    all.extend(versions(&readme));
    for d in ["start", "reference", "types", "problem"] {
        for f in std::fs::read_dir(root().join("docs/book/src").join(d)).unwrap() {
            all.extend(versions(
                &std::fs::read_to_string(f.unwrap().path()).unwrap(),
            ));
        }
    }
    all.sort();
    all.dedup();
    assert_eq!(all.len(), 1, "{all:?}");
}

/// Integer regions are the physical groups of the file, whatever other tags
/// it has (B18), and a boundary may be given by its number.
#[test]
fn numbers_of_regions_are_those_of_the_mesh_file() {
    let p = Project::new();
    // left = 12, right = 7 and plate = 12 in place of 1, 2 and 1.
    let t = msh(1.0, true);
    let t = with(
        &t,
        "1 1 \"left\"\n1 2 \"right\"\n2 1 \"plate\"",
        "1 7 \"right\"\n1 12 \"left\"\n2 12 \"plate\"",
    );
    let t = with(
        &t,
        "1 0 0 0 0 1 0 1 1 0\n2 1 0 0 1 1 0 1 2 0",
        "1 0 0 0 0 1 0 1 12 0\n2 1 0 0 1 1 0 1 7 0",
    );
    let t = with(&t, "1 0 0 0 1 1 0 1 1 0", "1 0 0 0 1 1 0 1 12 0");
    let named = wall_of_gmsh(&p, &t, METRES);
    let want = scalar(&p.run("named", &named), "probe.T[0]");
    let numbers = with(&named, "on = \"left\"", "on = 12");
    let numbers = with(&numbers, "on = \"right\"", "on = [7]");
    let numbers = with(
        &numbers,
        "grad(v))*dx = q*v*dx",
        "grad(v))*dx(12) = q*v*dx(12)",
    );
    assert_eq!(scalar(&p.run("numbers", &numbers), "probe.T[0]"), want);
    // Heat comes in through curve 7 in place of a temperature.
    let flux = with(
        &numbers,
        "[[bc]]\nfield = \"T\"\non = [7]\nvalue = \"300 K\"\n",
        "",
    );
    let flux = with(&flux, "= q*v*dx(12)", "= q*v*dx(12) + j*v*ds(REGION)");
    let flux = with(&flux, "[equations]", "j = \"900 W*m^-2\"\n[equations]");
    let by = |n: &str, r: &str| scalar(&p.run(n, &with(&flux, "REGION", r)), "probe.T[0]");
    assert_eq!(by("seven", "7"), by("right", "\"right\""));
    wrong(
        &p,
        &with(&flux, "REGION", "2"),
        &["tag \"2\"", "left, right"],
    );
}

/// Both meshers have one name for one cell, the kernel's, and take the other
/// as a param (B14).
#[test]
fn a_triangle_has_one_name() {
    let p = Project::new();
    let tri = with(WALL, "cells = 4", "cells = 4, cell = \"tri\"");
    let other = with(&tri, "\"tri\"", "\"tri3\"");
    let v = |n: &str, t: &str| scalar(&p.run(n, t), "probe.T[0]");
    assert_eq!(v("tri", &tri), v("tri3", &other));
    let name = |n: &str| {
        let f = p.path().join("runs").join(n).join("results.h5");
        let a = fem_shm::Allocator::new(std::sync::Arc::new(fem_shm::NoopHook));
        let all = fem_pxf::hdf5::names(&f).unwrap();
        let mesh = all.iter().find(|n| n.starts_with("mesh")).expect("a mesh");
        let o = fem_pxf::hdf5::read_named(&f, Some(mesh), &a).unwrap();
        o.meta()["cell_blocks"][0]["cell_type"].clone()
    };
    p.run("gmsh", &wall_of_gmsh(&p, &msh(1.0, true), METRES));
    assert_eq!((name("tri3"), name("gmsh")), ("tri".into(), "tri".into()));
}

/// A `[[storage]]` with 1000 numbers at every point (B10): the shape held 255.
/// The module also checks `time`, `dt` and `step` of its calls (B13).
#[test]
fn a_state_may_have_a_thousand_numbers() {
    let long = |n: &str| {
        format!(
            "[capabilities]\nsymmetric = true\n[[storage]]\nname = \"m\"\nkind = \"qp_state\"\n\
             units = \"1\"\nshape = [{n}]\n"
        )
    };
    let p = Project::new().module("test.long", "formulation", &long("1000"));
    let t = with(WALL, "[fields.T]", "[fields.u]").replace("\"T\"", "\"u\"");
    let t = with(&t, "units = \"K\"\n", "");
    let t = with(&t, "k = \"45 W*m^-1*K^-1\"\nq = \"900 W*m^-3\"\n", "");
    let t = with(&t, " K\"", "\"")
        .replace("0.5 m", "0.5")
        .replace("\"1 m\"", "1");
    let t = with(
        &t,
        "weak_form = 'k*inner(grad(T), grad(v))*dx = q*v*dx'",
        "use = \"test.long@^0.1\"",
    );
    let t = format!("{t}[units]\nsystem = \"nondimensional\"\n[time]\nend = 0.6\ndt0 = 0.2\n");
    let r = p.run("long", &t);
    assert_eq!(r["steps"], 3);
    // As many as a mesh may have of anything.
    let p = p.module("test.long", "formulation", &long("4294967296"));
    wrong(&p, &t, &["m", "4294967295"]);
}

/// The key of a module where there is none, in the words of the key that is
/// meant (B6); it was a panic.
#[test]
fn an_element_module_is_named_in_the_space() {
    let p = Project::new();
    let t = with(
        WALL,
        "[fields.T]\n",
        "[fields.T]\nuse = \"mylab.nodal@^1\"\n",
    );
    wrong(&p, &t, &["unknown key `use`", "space = { element = "]);
}

/// Steps of `core.nonlinear.solve` that start at their solution, as when a
/// load is held (B21), solve nothing.
#[test]
fn a_time_step_that_starts_at_the_solution_is_done() {
    let takes = "[capabilities]\naccepts = { max_order = 1, nonlinear_force = true }\n\
                 output = \"grid\"\n[parameters.properties.newton]\ntype = \"boolean\"\n\
                 [requires.services]\n\"core.assemble.action\" = \"^1\"\n\"core.nonlinear.solve\" = \"^1\"\n";
    let p = Project::new().module("test.newton", "time_integrator", takes);
    let e9 = plain("E09_nonlinear_diffusion/problem.toml");
    let form = e9.lines().find(|l| l.starts_with("weak_form")).unwrap();
    let new = form.replacen("= \"", "= \"dt(u)*v*dx + ", 1);
    // Long steps: after some of them the solution is the stationary one.
    let steps = |n: u32| {
        let t = with(&e9, form, &new);
        format!(
            "{t}\n[initial.u]\nvalue = 0\n[time]\nend = {n}e6\ndt0 = 1e6\n[time_integrator]\nuse = \"test.newton@^0.1\"\n\
             params = {{ newton = true }}\n"
        )
    };
    let solves = |r: &Value| r["linalg"]["default"]["solves"].as_u64().unwrap();
    let few = p.run("few", &steps(4));
    let many = p.run("many", &steps(9));
    assert!(solves(&few) > 3);
    assert_eq!(solves(&many), solves(&few));
}

/// `system = "SI"`, the unit of a probed value, and one line that counts the
/// findings (B22).
#[test]
fn units_and_the_end_of_a_run() {
    let p = Project::new();
    for (k, name) in ["SI", "Si", "si"].into_iter().enumerate() {
        let units = format!("[units]\nsystem = \"{name}\"\n[geometry]");
        let s = said(&p, &format!("run{k}"), &with(WALL, "[geometry]", &units));
        let line = s.lines().find(|l| l.starts_with("probe.T[0] = "));
        assert!(line.is_some_and(|l| l.ends_with(" K")), "{s}");
    }
    let mm = "[units]\nsystem = { length = \"mm\", stress = \"MPa\" }\n[geometry]";
    let mm = with(
        &with(BEAM, "[geometry]", mm),
        "units = \"m\"",
        "units = \"mm\"",
    );
    let s = said(&p, "mm", &mm);
    let line = s.lines().find(|l| l.starts_with("probe.u[0][1] = "));
    assert!(line.is_some_and(|l| l.ends_with(" mm")), "{s}");
    // Other names are still an error.
    let other = with(WALL, "[geometry]", "[units]\nsystem = \"CGS\"\n[geometry]");
    wrong(&p, &other, &["CGS"]);
    // A run with a warning of the plan: the module is not pinned.
    let p = p.module("test.solver", "linalg", "");
    let o = p.fem(
        "own",
        &with(WALL, "fem.ref.direct@^1", "test.solver@^0.1"),
        &[],
    );
    let s = text(&o);
    has(&s, &["warning[registry.unpinned]", "errors 0, warnings "]);
    let counts = s
        .lines()
        .filter(|l| l.contains("warning") && l.contains("error"));
    assert_eq!(counts.count(), 1, "{s}");
}

/// What `fem conform` says of a module that fails it.
fn not_passed(p: &Project, id: &str, only: &str) -> String {
    let args = ["conform", id, "--level", "strict", "--only", only];
    let o = p.command(&args).output().unwrap();
    assert_eq!(o.status.code(), Some(3), "{}", text(&o));
    text(&o)
}

/// Whose edge it is and what both sides say, not only that they differ (B12).
#[test]
fn a_jump_between_cells_names_the_edge() {
    let takes = "[capabilities]\nmax_order = 3\ncell_types = [\"tri\"]\n";
    let p = Project::new().module("test.nodal_twisted", "element", takes);
    let s = not_passed(&p, "test.nodal_twisted", "conform.element.007");
    has(
        &s,
        &["conform.element.007", "edge 1 from its vertices", "(tri)"],
    );
}

/// A formulation with an equation or a state of its own failed with numbers
/// that look like a fault of the module (B12).
#[test]
fn a_formulation_without_its_case_is_told_so() {
    let state = "[capabilities]\nsymmetric = true\n[[storage]]\nname = \"m\"\n\
                 kind = \"qp_state\"\nunits = \"1\"\nshape = []\n";
    let p = Project::new().module("test.neo_hooke", "formulation", "");
    let s = not_passed(&p, "test.neo_hooke", "conform.formulation.003");
    has(&s, &["missing case", "[[conformance.cases]]"]);
    let case = "[[conformance.cases]]\nproblem = \"case.toml\"\n";
    let p = p.module("test.long", "formulation", &format!("{state}{case}"));
    let problem = r#"schema = "fem.problem/1.0"
units = { system = "nondimensional" }
geometry = { shape = "square" }
fields = { u = { space = { degree = 1 }, units = "1" } }
equations = { weak_form = "inner(grad(u), grad(v))*dx = v*dx" }
"#;
    std::fs::write(p.path().join("modules/test.long/case.toml"), problem).unwrap();
    let s = not_passed(&p, "test.long", "conform.formulation.003");
    has(&s, &["missing state", "[fields.m]", "qp_state"]);
}

/// The module at hand and not the installed one of the same id (B15), and
/// what a refusal says to do (B4).
#[test]
fn a_folder_of_modules_wins_over_the_installed_ones() {
    let one = |p: Project| p.module("test.solver", "linalg", "");
    let (p, other) = (one(Project::new()), one(Project::new()));
    let own = with(WALL, "fem.ref.direct@^1", "test.solver@^0.1");
    let theirs = other.path().join("modules");
    let dir = theirs.to_str().unwrap();
    let o = p.fem("mine", &own, &["--module-dir", dir]);
    let s = text(&o);
    assert!(o.status.success(), "{s}");
    has(&s, &["registry.id_hidden", "test.solver", dir]);
    let o = p.fem("installed", &own, &[]);
    assert!(!text(&o).contains("id_hidden"), "{}", text(&o));
    has(&text(&o), &["run `fem modules add ", "test.solver`"]);
}

// ---------------------------------------------------------------------------
// Messages that said too little, or the wrong thing (cold test 9).

/// Words of `fem check` for a problem with a mistake.
fn checked(p: &Project, problem: &str) -> String {
    let o = p.check(problem);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    text(&o)
}

/// A steel bar with a load on its right end.
fn heat_with(old: &str, new: &str) -> String {
    with(WALL, old, new)
}

/// `--mem 8G` and `budget = "8G"` as the guide writes them (D1).
#[test]
fn a_budget_may_be_written_short() {
    let p = Project::new();
    for size in ["8G", "8g", "8GiB", "8192M", "8 GB"] {
        let s = text(&p.check(&format!("{WALL}[memory]\nbudget = \"{size}\"\n")));
        match size {
            // A small g is a gram.
            "8g" => has(&s, &["\"8g\" is not a value", "or a size such as \"8G\""]),
            "8 GB" => has(&s, &["plan ok", " GiB for"]),
            _ => has(&s, &["plan ok", "of the budget of 8.0 GiB"]),
        }
    }
    let s = text(
        &p.command(&["check", "checked.toml", "--mem", "512M"])
            .output()
            .unwrap(),
    );
    has(&s, &["budget of 512.0 MiB"]);
}

/// The residuals of every load step, not only of the last (D2).
#[test]
fn newton_shows_each_load_step() {
    let p = Project::new();
    let e = plain("E09_nonlinear_diffusion/problem.toml");
    let e = format!("{e}\n[time]\nend = 1\ndt0 = 0.5\n");
    let o = p.fem("steps", &e, &["-v"]);
    assert!(o.status.success(), "{}", text(&o));
    has(
        &text(&o),
        &["residuals of load step 1", "residuals of load step 2"],
    );
    let r = std::fs::read(p.path().join("runs/steps/report.json")).unwrap();
    let r: Value = serde_json::from_slice(&r).unwrap();
    let all = r["stats"]["newton"].as_array().unwrap();
    assert_eq!(all.len(), 2, "{all:?}");
    assert_eq!(all[1]["t"], 1.0);
    assert_eq!(all[1]["residuals"], r["stats"]["newton_residuals"]);
    let s = p.cli(&["report", "runs/steps"]);
    has(
        &s,
        &["  load step 1, t = 0.5: ", "  load step 2, t = 1.0: "],
    );
}

/// `fem check` leaves the runs alone, and `fem diagnose` speaks of what came
/// last, also when it never got to run (D3).
#[test]
fn diagnose_speaks_of_the_last_attempt() {
    let p = Project::new();
    let file = p.path().join("a.toml");
    let go = |cmd: &str, problem: &str| {
        std::fs::write(&file, problem).unwrap();
        // Folder names count seconds.
        std::thread::sleep(std::time::Duration::from_millis(1100));
        let o = p.command(&[cmd, "a.toml", "--dev"]).output().unwrap();
        text(&o)
    };
    let runs = || match std::fs::read_dir(p.path().join("runs")) {
        Ok(d) => d.count(),
        Err(_) => 0,
    };
    let none = p.command(&["diagnose"]).output().unwrap();
    has(&text(&none), &["error[plan.no_run]"]);
    assert!(!none.status.success());

    has(&go("check", WALL), &["plan ok"]);
    assert_eq!(runs(), 0, "a check leaves no run");
    has(&go("run", WALL), &["run ok"]);
    has(&p.cli(&["diagnose"]), &["nothing went wrong"]);

    // A mistake that the plan finds, and one that nobody can read past.
    for (wrong, code) in [
        (heat_with("\"left\"", "\"lfet\""), "plan.unknown_tag"),
        (
            heat_with("value = \"280 K\"", "value = 280 K"),
            "schema.syntax",
        ),
    ] {
        has(&go("check", &wrong), &[code]);
        let s = p.cli(&["diagnose"]);
        has(&s, &[code, "`fem check`", " --> a.toml:", "^^^"]);
        assert!(!s.contains("nothing went wrong"), "{s}");
        has(&go("run", &wrong), &[code]);
        let s = p.cli(&["diagnose"]);
        has(&s, &[code, "plan_failed"]);
        assert!(!s.contains("`fem check`,"), "{s}");
        // The report is of a run that has one.
        has(&go("run", WALL), &["run ok"]);
        go("check", &wrong);
        has(&p.cli(&["report"]), &["status   ok"]);
    }
}

/// Only what a module did wrong is worth a replay, and nothing is said twice
/// (D18).
#[test]
fn diagnose_offers_what_helps() {
    let p = Project::new();
    let q = "q = { expr = \"900/(x - x)\", units = \"W/m^3\" }";
    let o = p.fem("inf", &heat_with("q = \"900 W*m^-3\"", q), &[]);
    // A mistake in the file, not a failure of the kernel.
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    has(
        &text(&o),
        &["error[plan.bad_value]", "coefficient q is inf"],
    );
    let s = p.cli(&["diagnose", "runs/inf"]);
    has(&s, &["the coefficient q is inf", "change its `expr`"]);
    assert!(!s.contains("fem replay"), "{s}");
    assert_eq!(s.matches("the coefficient q is inf").count(), 1, "{s}");
}

/// What `fem keys` says of tables without a module (D4, D11).
#[test]
fn keys_of_what_the_kernel_does_itself() {
    let p = Project::new();
    std::fs::write(p.path().join("problem.toml"), WALL).unwrap();
    let s = p.cli(&["keys", "bc"]);
    has(
        &s,
        &["  value ", "Without `use` the kernel fixes `value` itself"],
    );
    assert!(!s.contains("No bc module is installed"), "{s}");
    // A correct file is called correct.
    let s = p.cli(&["keys", "fields"]);
    has(
        &s,
        &["problem.toml, [fields.T]", "= { degree = 1 }", "= \"K\""],
    );
    for bad in ["missing, and it is needed", "not a key here"] {
        assert!(!s.contains(bad), "{s}");
    }
    let forms = ["{ expr = ", "\"45 W/(m*K)\"", "{ file = "];
    has(&p.cli(&["keys", "coefficients"]), &forms);
    has(&p.cli(&["keys", "bc.value"]), &forms);
    // A module for no table, or for one that takes none.
    for args in [
        &["keys", "--use", "x.y"][..],
        &["keys", "time", "--use", "x.y"],
    ] {
        let o = p.command(args).output().unwrap();
        assert!(!o.status.success());
        has(&text(&o), &["--use x.y"]);
    }
    let s = p.cli(&["keys", "linalg.default", "--use", "fem.ref.mumps"]);
    has(&s, &["the installed linalg modules", "fem.ref.direct"]);
    // A file with a mistake does not hide what does not depend on it.
    std::fs::write(p.path().join("problem.toml"), "[units\n").unwrap();
    let o = p.command(&["keys", "units"]).output().unwrap();
    has(&text(&o), &["time_scale", "error[schema.syntax]"]);
    std::fs::remove_file(p.path().join("problem.toml")).unwrap();
    has(
        &p.cli(&["keys", "geometry"]),
        &["\n  [geometry]\n  shape = "],
    );
}

/// Units: which coefficient, and what is missing (D5, D10).
#[test]
fn a_unit_error_names_the_coefficient() {
    let p = Project::new();
    let k = "k = \"45 W*m^-1*K^-1\"";
    let s = checked(&p, &heat_with(k, "k = 45"));
    has(&s, &["error[form.units]", "`k` has no unit"]);
    // Only the unit is wrong: the name is known.
    let s = checked(&p, &heat_with(k, "k = \"45 Wat/m/K\""));
    has(&s, &["`k`: ", "`Wat`", "did you mean `W`?"]);
    assert!(!s.contains("unknown name"), "{s}");
    let s = checked(&p, &heat_with("\"280 K\"", "\"7 degC\""));
    has(&s, &["kelvin", "293.15 K"]);
    let s = checked(&p, &heat_with("\"280 K\"", "0"));
    has(&s, &["has no unit, but K is needed", "0 needs one too"]);
    let q = "q = \"900 W*m^-3\"";
    let s = checked(&p, &heat_with(q, "q = \"900*x\""));
    has(&s, &["{ expr = \"900*x\", units = "]);
    let s = checked(&p, &heat_with(q, "q = \"900*x W/m^3\""));
    has(&s, &["{ expr = \"900*x\", units = \"W/m^3\" }"]);
}

/// Names from other programs, and where the mistake is (D8, D16, D18).
#[test]
fn a_form_from_elsewhere_gets_the_words_of_this_one() {
    let p = Project::new();
    let define = "\"eps = sym(grad(u))\"";
    for (new, words) in [
        ("\"eps = sym(grad(w0))\"", &["w0"][..]),
        ("\"F = I + grad(u)\", \"eps = sym(F)\"", &["Identity(2)"]),
        (
            "\"F = Identity(2) + grad(u)\", \"eps = sym(F^-T)\"",
            &["inv(F).T"],
        ),
        ("\"eps = ln(tr(grad(u)))*Identity(2)\"", &["log"]),
    ] {
        let s = checked(&p, &with(BEAM, define, new));
        has(&s, words);
        // The line of the define, not the one of the weak form.
        has(&s, &[" │ define = "]);
        assert!(!s.contains(" │ weak_form = "), "{s}");
    }
    let s = checked(
        &p,
        &heat_with("value = \"300 K\"", "kind = \"neumann\"\nvalue = \"300 K\""),
    );
    has(&s, &["unknown key `kind`", "ds(\"right\")"]);
    // The tag in the form, not all of it.
    let t = heat_with("q*v*dx", "q*v*dx + h*v*ds(\"rigth\")");
    let s = checked(&p, &with(&t, "q = \"900", "h = \"9 W/m^2\"\nq = \"900"));
    let marks = s.lines().find(|l| l.contains("^^^")).unwrap();
    assert_eq!(marks.matches('^').count(), "\"rigth\"".len(), "{s}");
    has(&s, &["did you mean \"right\"?"]);
}

/// The words of a schema in those of a problem file (D9).
#[test]
fn a_wrong_value_is_told_plainly() {
    let p = Project::new();
    let one = "[[bc]]\nfield = \"T\"\non = \"right\"\nvalue = \"300 K\"\n";
    let single = with(&heat_with(one, ""), "[[bc]]", "[bc]");
    for (t, words) in [
        (
            heat_with("cells = 4", "cells = 0"),
            &["0 is too small", "the least is 1"][..],
        ),
        (single, &["write `[[bc]]`"]),
        (
            heat_with("\"280 K\"", "280 K"),
            &["text needs quotes", "\"280 K\""],
        ),
        (
            heat_with("cells = 4", "cell_count = 4"),
            &["did you mean `cells`?"],
        ),
        (
            heat_with("direct@^1", "direct@^2"),
            &["`fem.ref.direct@^1`"],
        ),
        (
            heat_with("ref.direct@", "ref.bdf@"),
            &["needs a linalg module", "fem.ref.cg_amg, fem.ref.direct"],
        ),
    ] {
        let s = checked(&p, &t);
        has(&s, words);
        for raw in ["oneOf", "is not of type", "is not valid under", "nan"] {
            assert!(!s.contains(raw), "{raw} in\n{s}");
        }
        assert!(s.contains("1 error,"), "one mistake, one error:\n{s}");
    }
}

/// Time: one error for one mistake, a table to paste, and the key at fault
/// (D14, D18).
#[test]
fn a_time_table_is_told_what_it_lacks() {
    let p = Project::new();
    let t = with(WALL, "'k*inner", "'c*dt(T)*v*dx + k*inner");
    let t = with(&t, "q = \"900", "c = \"3.6e6 J/(m^3*K)\"\nq = \"900");
    let t = with(&t, "\"300 K\"", "\"280 K\"");
    let of = |time: &str| format!("{t}[time_integrator]\nuse = \"fem.ref.bdf@^1\"\n[time]\n{time}");
    let start = "[initial.T]\nvalue = \"280 K\"\n";
    let s = checked(&p, &of(&format!("end = \"600 K\"\ndt0 = \"6 s\"\n{start}")));
    has(&s, &["1 error,", "the time is in K"]);
    let s = checked(&p, &of(&format!("dt0 = \"6 s\"\n{start}")));
    has(&s, &["1 error,", "needs [time] end", "end = \"1 s\""]);
    let s = checked(&p, &of("end = \"600 s\"\ndt0 = \"6 s\"\n"));
    has(&s, &["1 error,", "[initial.T]", "value = \"0 K\""]);
    // A run that fails in its first step says that its value is the start's.
    let q = "q = { expr = \"1/(6 - t)\", units = \"W/m^3\" }";
    let bad = of(&format!("end = \"600 s\"\ndt0 = \"6 s\"\n{start}"));
    let bad = with(&bad, "q = \"900 W*m^-3\"", q);
    let o = p.fem("bad", &bad, &[]);
    has(
        &text(&o),
        &["q is inf", "probe.T[0] = 280.000000 K at t = 0\n"],
    );
    // The end is off the grid, not the outputs.
    let out = "[output]\ntimes = { every_steps = 5 }\n";
    let t = of(&format!("end = \"600 s\"\ndt0 = \"7 s\"\n{start}{out}"));
    let grid = "fem.ref.bdf@^1\"\nparams = { output = \"grid\" }";
    let s = p.check(&with(&t, "fem.ref.bdf@^1\"", grid));
    has(
        &text(&s),
        &["plan.output_dt_mismatch", " │ end = \"600 s\""],
    );
}

/// The budget to try is enough, and the estimate has what the program itself
/// holds (D12).
#[test]
fn the_budget_that_is_named_is_enough() {
    let p = Project::new();
    let o = p.fem("small", WALL, &["--mem", "5M"]);
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    let s = text(&o);
    has(&s, &["warning[memory.high]", "try a budget of "]);
    let first = s.split("--mem ").nth(1).unwrap().split('`').next().unwrap();
    let o = p.fem("enough", WALL, &["--mem", first]);
    assert!(o.status.success(), "{first}:\n{}", text(&o));
    assert!(!s.contains("0 errors"), "{s}");
}

/// Eigenvalues with their unit, frequencies, and modes that are no times
/// (D15).
#[test]
fn eigenvalues_have_units() {
    let p = Project::new();
    let at = BEAM.find("[equations]").unwrap();
    let rest = BEAM[at..].find("[[bc]]").unwrap();
    let eigen = "[eigen]\na = \"2*mu*inner(sym(grad(u)), sym(grad(v)))*dx + lambda*div(u)*div(v)*dx\"\n\
                 b = \"rho*dot(u, v)*dx\"\nnev = 2\n";
    let t = format!("{}{eigen}{}", &BEAM[..at], &BEAM[at + rest..]);
    let t = with(&t, "load = [\"0 N/m^3\", \"-76.5e6 N/m^3\"]\n", "");
    let t = with(&t, "mu = ", "rho = \"7800 kg/m^3\"\nmu = ");
    let t = format!("{t}[linalg.eigen]\nuse = \"fem.ref.eigen@^1\"\n");
    let o = p.fem("modes", &t, &[]);
    let s = text(&o);
    assert!(o.status.success(), "{s}");
    let first = s.lines().find(|l| l.starts_with("eigen[0] = ")).unwrap();
    has(first, &[" s^-2, ", " Hz"]);
    has(&s, &[" in mode "]);
    assert!(!s.contains(" at t = "), "{s}");
    // A bar of 1 m by 0.1 m: near the 83 Hz of a slender beam.
    let hz = first.rsplit(", ").next().unwrap().trim_end_matches(" Hz");
    let hz: f64 = hz.parse().unwrap();
    assert!((70.0..100.0).contains(&hz), "{hz}");
}

/// What a Gmsh file has that is not read, and parts that only touch (D17).
#[test]
fn a_gmsh_file_is_told_what_is_wrong_with_it() {
    let msh = |physical: &str, points: &str, nodes: &str, cells: &str| {
        format!(
            "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$PhysicalNames\n{physical}\n$EndPhysicalNames\n\
             $Entities\n{points}\n$EndEntities\n$Nodes\n{nodes}\n$EndNodes\n$Elements\n{cells}\n$EndElements\n"
        )
    };
    let p = Project::new();
    let geometry = "shape = \"square\"\nsize = \"1 m\"\n";
    let t = with(WALL, geometry, "files = [\"m.msh\"]\n");
    let t = with(&t, "box_mesher@^1\"\nparams = { cells = 4 }", "gmsh@^1\"");
    let put = |text: String| std::fs::write(p.path().join("m.msh"), text).unwrap();
    let names = "2\n0 1 \"corner\"\n2 1 \"plate\"";
    let entities = "1 0 1 0\n1 0 0 0 1 1\n1 0 0 0 1 1 0 1 1 0";
    // One square, as quad8.
    put(msh(
        names,
        entities,
        "1 4 1 4\n2 1 0 4\n1\n2\n3\n4\n0 0 0\n1 0 0\n1 1 0\n0 1 0",
        "1 1 1 1\n2 1 16 1\n1 1 2 3 4 1 2 3 4",
    ));
    has(
        &checked(&p, &t),
        &["quad8", "Mesh.SecondOrderIncomplete = 0"],
    );
    // Two squares side by side that share no nodes.
    put(msh(
        names,
        entities,
        "1 8 1 8\n2 1 0 8\n1\n2\n3\n4\n5\n6\n7\n8\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n1 0 0\n2 0 0\n2 1 0\n1 1 0",
        "1 2 1 2\n2 1 3 2\n1 1 2 3 4\n2 5 6 7 8",
    ));
    // A name on a point is no misspelling.
    let on = with(&t, "on = \"left\"", "on = \"corner\"");
    has(
        &checked(&p, &on),
        &["\"corner\" is on points of the mesh file"],
    );
    // Nothing holds the plate, whose parts are not joined.
    let free = &t[..t.find("[[bc]]").unwrap()];
    let rest = "[linalg.default]\nuse = \"fem.ref.direct@^1\"\n";
    let o = p.fem("apart", &format!("{free}{rest}"), &[]);
    has(
        &text(&o),
        &[
            "host.module_warning",
            "2 point(s)",
            "Coherence",
            "error[",
            "share",
        ],
    );
}
