//! What used to give a wrong result, a wrong "ok" or a setting without an
//! effect: `fem check` and `fem run` on problems with one thing wrong, and
//! on problems that use the settings.

use serde_json::Value;

mod support;
use support::project::{Project, example, with};
use support::text;

fn e1() -> String {
    let e1 = example("E01_poisson/problem.toml");
    e1[..e1.find("[expect.convergence]").unwrap()].to_string()
}

/// `fem check` refuses the problem with this code, and says these words.
fn wrong(p: &Project, problem: &str, code: &str, words: &[&str]) {
    let o = p.check(problem);
    let s = text(&o);
    assert_eq!(o.status.code(), Some(1), "{words:?}:\n{s}");
    assert!(s.contains(&format!("[{code}]")), "no {code}:\n{s}");
    for w in words {
        assert!(s.contains(w), "no {w:?}:\n{s}");
    }
}

/// `fem check` accepts the problem and warns with these words.
fn warned(p: &Project, problem: &str, words: &[&str]) {
    let o = p.check(problem);
    let s = text(&o);
    assert!(o.status.success(), "{s}");
    assert!(s.contains("warning"), "{s}");
    for w in words {
        assert!(s.contains(w), "no {w:?}:\n{s}");
    }
}

#[test]
fn params_and_geometry_are_checked_while_planning() {
    let p = Project::new().module("test.loose", "bc", "");
    let e1 = e1();
    let bad = with(&e1, "cells = 4,", "cels = 4,");
    wrong(&p, &bad, "schema.unknown_key", &["mesher.params.cels", "did you mean `cells`"]);
    let bad = with(&e1, "cells = 4,", "cells = 0,");
    wrong(&p, &bad, "schema.invalid", &["mesher.params.cells"]);
    let bad = with(&e1, "shape = \"square\"", "shape = \"square\"\nsise = 2");
    wrong(&p, &bad, "schema.unknown_key", &["geometry.sise", "did you mean `size`"]);
    // A module without [parameters] cannot be checked, and that is said.
    let own = "use = \"test.loose@^0.1\"\nparams = { sclae = 2 }";
    warned(&p, &with(&e1, "value = 0", own), &["declares no [parameters]"]);
}

#[test]
fn boundary_conditions_are_checked_while_planning() {
    let p = Project::new();
    let e1 = e1();
    let bad = with(&e1, "field = \"u\"", "field = \"uu\"");
    wrong(&p, &bad, "plan.problem", &["bc[0].field", "did you mean `u`"]);
    let bad = with(&e1, "\"left\", \"right\"", "\"lfet\", \"right\"");
    wrong(&p, &bad, "plan.problem", &["bc[0].on[0]", "did you mean `left`"]);
    // Tags the geometry names itself.
    let own = "shape = \"square\"\ntags = { inlet = \"x = 0\" }";
    let bad = with(&e1, "shape = \"square\"", own);
    wrong(&p, &bad, "plan.problem", &["bc[0].on[0]", "inlet"]);
}

/// Heat with units everywhere.
const HEAT: &str = r#"
schema = "fem.problem/1.0"
[geometry]
shape = "square"
size = "1 m"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 2, cell = "quad" }
[fields.T]
space = { degree = 1 }
units = "K"
[coefficients]
a = "0.1 m^2*s^-1"
[equations]
weak_form = "dt(T)*v*dx + a*inner(grad(T), grad(v))*dx = 0"
[[bc]]
field = "T"
on = "left"
value = "300 K"
[initial.T]
value = "280 K"
[time]
end = "1 s"
dt0 = "0.25 s"
[time_integrator]
use = "fem.ref.bdf@^1"
[linalg.default]
use = "fem.ref.direct@^1"
"#;

#[test]
fn units_follow_the_check_setting() {
    let p = Project::new();
    p.run("good", HEAT);
    let parts = [
        ("value = \"280 K\"", "value = \"280 m\"", "initial.T.value"),
        ("value = \"300 K\"", "value = \"300 s\"", "bc[0].value"),
        ("end = \"1 s\"", "end = \"1 m\"", "time.end"),
        ("dt0 = \"0.25 s\"", "dt0 = \"0.25 K\"", "time.dt0"),
    ];
    for (old, new, at) in parts {
        let bad = with(HEAT, old, new);
        wrong(&p, &bad, "units.mismatch", &[at]);
        let warn = format!("{bad}\n[units]\ncheck = \"warn\"\n");
        warned(&p, &warn, &["units.mismatch", at]);
        let off = format!("{bad}\n[units]\ncheck = \"off\"\n");
        let o = p.check(&off);
        assert!(o.status.success() && !text(&o).contains("units.mismatch"), "{}", text(&o));
    }
    // Same dimension, another scale: the factor is in the message.
    let bad = with(HEAT, "value = \"300 K\"", "value = \"300 mK\"");
    wrong(&p, &bad, "units.mismatch", &["1000"]);
}

#[test]
fn modules_that_do_not_fit_are_refused_while_planning() {
    let sym = "[capabilities]\nmatrix_kinds = [\"spd\"]\n";
    let low = "[capabilities]\ncell_types = [\"tri\", \"quad\"]\nmax_degree = 1\n";
    let tets = "[capabilities]\ncell_types = [\"tet\"]\nmax_degree = 9\n";
    let whole = "[capabilities]\nassembles_global = true\n";
    let p = Project::new()
        .module("test.spd", "linalg", sym)
        .module("test.low", "quadrature", low)
        .module("test.tets", "quadrature", tets)
        .module("test.global", "formulation", whole);
    let e1 = e1();
    // The convection term makes the matrix unsymmetric.
    let skew = with(&e1, "grad(v))*dx = f", "grad(v))*dx + dx(u, 0)*v*dx = f");
    let skew = with(&skew, "fem.ref.direct@^1", "test.spd@^0.1");
    wrong(&p, &skew, "plan.port_mismatch", &["matrix_kinds", "not symmetric"]);
    let quad = |id: &str| with(&e1, "degree = 1 }", &format!("degree = 1, quadrature = \"{id}@^0.1\" }}"));
    wrong(&p, &quad("test.low"), "plan.port_mismatch", &["max_degree"]);
    wrong(&p, &quad("test.tets"), "plan.port_mismatch", &["works on tet cells"]);
    let form = "weak_form = \"inner(grad(u), grad(v))*dx = f*v*dx\"";
    let own = with(&e1, form, "use = \"test.global@^0.1\"");
    wrong(&p, &own, "plan.not_supported", &["assembles_global"]);
    let order = format!("{e1}\n[output]\nnode_ordering = \"gmsh\"\n[[writer]]\nuse = \"fem.ref.vtkhdf@^1\"\n");
    wrong(&p, &order, "plan.port_mismatch", &["output.node_ordering", "vtk"]);
    let retry = format!("{e1}\n[failure]\non_numerical = \"retry_smaller_dt\"\n");
    wrong(&p, &retry, "plan.problem", &["failure.on_numerical", "time_integrator"]);
    let idle = format!("{e1}\n[linalg.eigen]\nuse = \"fem.ref.eigen@^1\"\nparams = {{ tol = 1e-9 }}\n");
    warned(&p, &idle, &["linalg.eigen.params", "never runs"]);
}

#[test]
fn a_broken_module_is_replaced_by_its_fallback() {
    let p = Project::new()
        .module("test.broken_mesher", "mesher", "")
        .module("test.broken_bc", "bc", "")
        .module("test.broken_steps", "time_integrator", "")
        .module("test.bc", "bc", "")
        .module("test.broken_writer", "writer", "");
    let e6 = example("E06_heat/problem.toml");
    let e6 = with(&e6[..e6.find("[expect.convergence]").unwrap()], "degree = 4", "degree = 1");
    let good = p.run("good", &e6);
    let slot = |bad: &str, next: &str| format!("use = \"test.{bad}@^0.1\"\nfallback = \"{next}\"");
    let of = |s: &str| format!("use = \"{s}\"");
    let bad = with(&e6, &of("fem.ref.box_mesher@^1"), &slot("broken_mesher", "fem.ref.box_mesher@^1"));
    let bad = with(&bad, &of("fem.ref.bdf@^1"), &slot("broken_steps", "fem.ref.bdf@^1"));
    let bad = with(&bad, &of("fem.ref.vtkhdf@^1"), &slot("broken_writer", "fem.ref.vtkhdf@^1"));
    let r = p.run("bad", &bad);
    let warnings = r["warnings"].to_string();
    for m in ["broken_mesher", "broken_steps", "broken_writer"] {
        assert!(warnings.contains(&format!("test.{m}")), "{m}: {warnings}");
    }
    assert_eq!(warnings.matches("host.fallback").count(), 3, "{warnings}");
    assert_eq!(r["steps"], good["steps"]);
    let files = |r: &Value| r["files"].as_array().unwrap().len();
    assert_eq!(files(&r), files(&good));
    // Without a fallback the run stops.
    let none = with(&e6, &of("fem.ref.box_mesher@^1"), &of("test.broken_mesher@^0.1"));
    assert!(p.refused("none", &none).contains("broken on purpose"));
}

#[test]
fn bad_objects_of_modules_stop_the_run() {
    let all = "[capabilities]\ncell_types = [\"tri\"]\nmax_degree = 9\n";
    let p = Project::new()
        .module("test.light", "quadrature", all)
        .module("test.lossy", "mesh_transform", "[capabilities]\nkinds = [\"refine\"]\n");
    let e1 = e1();
    let light = with(&e1, "degree = 1 }", "degree = 1, quadrature = \"test.light@^0.1\" }");
    let o = p.fem("light", &light, &[]);
    let s = text(&o);
    assert!(!o.status.success(), "{s}");
    assert!(s.contains("the weights sum up to 0.4") && s.contains("0.5"), "{s}");
    // The bad rule is kept to look at.
    let kept = p.path().join("runs/light/bad");
    assert_eq!(std::fs::read_dir(kept).unwrap().count(), 1);

    let lossy = format!("{e1}\n[[mesh_transform]]\nuse = \"test.lossy@^0.1\"\n");
    assert!(p.refused("lossy", &lossy).contains("mesh.cellmap_missing"));
}

#[test]
fn a_failed_step_is_tried_with_half_of_it() {
    let p = Project::new().module("test.stiff", "time_integrator", STEPS);
    let own = "use = \"test.stiff@^0.1\"\nparams = { fail_above = 0.1 }";
    let bad = with(HEAT, "use = \"fem.ref.bdf@^1\"", own);
    let said = p.refused("stop", &bad);
    assert!(said.contains("linalg.not_converged"), "{said}");
    let retry = format!("{bad}\n[failure]\non_numerical = \"retry_smaller_dt\"\n");
    let r = p.run("retry", &retry);
    assert!(r["stats"]["retried_steps"].as_u64() >= Some(2), "{r}");
    // More often than allowed.
    let never = with(&retry, "fail_above = 0.1", "fail_above = 0");
    let never = with(&never, "[time]", "[time]\nmax_rejects = 3");
    let said = p.refused("never", &never);
    assert!(said.contains("step.rejected_too_often"), "{said}");
}

const STEPS: &str = r#"[requires.services]
"core.constraints.apply" = "^1"
"core.assemble.combination" = "^1"
"core.assemble.action" = "^1"
"core.assemble.rhs" = "^1"
"core.vector.combine" = "^1"
"core.linalg.solve" = "^1"
"#;

#[test]
fn newton_options_change_the_iterations_not_the_answer() {
    let p = Project::new();
    let e9 = example("E09_nonlinear_diffusion/problem.toml");
    let e9 = e9[..e9.find("[expect]").unwrap()].to_string();
    let run = |name: &str, options: &str| {
        let r = p.run(name, &format!("{e9}\n[nonlinear]\nrtol = 1e-10\n{options}\n"));
        let last = |r: &Value| r["stats"]["newton_iterations"].clone();
        (last(&r), p.field(name, "u"))
    };
    let (plain, u) = run("plain", "");
    for (name, options) in [("line", "line_search = true"), ("lazy", "jacobian_every = 3")] {
        let (its, v) = run(name, options);
        let e = u.iter().zip(&v).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(e < 1e-8, "{name}: {e}");
        if name == "lazy" {
            assert_ne!(its, plain, "every third matrix takes more iterations");
        }
    }
}

#[test]
fn renumbering_changes_the_order_of_the_unknowns_only() {
    let p = Project::new();
    let e1 = with(&e1(), "cells = 4", "cells = 12");
    let a = p.run("on", &e1);
    let b = p.run("off", &format!("{e1}\n[space]\nrenumber = false\n"));
    let c = p.run("demand", &with(&e1, "[mesher]", "[mesh]\ntopology = \"on_demand\"\n[mesher]"));
    let l2 = |r: &Value| r["expect"].clone();
    assert_eq!(l2(&a), l2(&b));
    assert_eq!(l2(&a), l2(&c));
    let (x, y) = (p.field("on", "u"), p.field("off", "u"));
    assert_eq!(x.len(), y.len());
    assert_ne!(x, y, "the order of the dofs");
    let (x, y) = (p.field("on", "u_nodes"), p.field("off", "u_nodes"));
    let e = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(e < 1e-12, "{e}");
}

#[test]
fn the_report_shows_what_ran() {
    let p = Project::new();
    let e1 = with(&e1(), "[expect.exact]", "[expect]\n\"error.l2\" = { value = 0, atol = 1 }\n[expect.exact]");
    p.run("one", &e1);
    let s = p.cli(&["report", "runs/one"]);
    for w in ["kernel   ", "problem  ", "hash ", "stages\n", "error.l2", "expect\n", "peak"] {
        assert!(s.contains(w), "no {w:?}:\n{s}");
    }
    assert!(!s.contains("kernel   -"), "{s}");
}

#[test]
fn a_wrong_config_file_has_a_place_and_a_suggestion() {
    let p = Project::new();
    let dir = p.path().join(".fem");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.toml"), "[runtime]\nthreds = 2\n").unwrap();
    wrong(&p, &e1(), "schema.unknown_key", &["config.toml:2:1", "did you mean `threads`"]);
}
