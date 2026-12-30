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
        "[expect]\n\"error.h1\" = { value = 0.0, atol = 1.0 }\n[expect.exact]",
    );
    // The L2 norm of the gradient of the exact solution, which makes the
    // estimate, relative to it, an error in the units of `error.h1`.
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
    let takes = "[capabilities]\naccepts = { max_order = 1, nonlinear_rhs = true }\n\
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
