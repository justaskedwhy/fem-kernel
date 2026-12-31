//! Every module type and pipeline part through the real `fem run`: small
//! test modules next to the reference modules, on problems whose answer is
//! known or that also run without the module.

use std::path::Path;
use std::process::Command;

use serde_json::Value;

mod support;
use support::project::{Project, example, with};
use support::{modules, root, text};

/// Both runs measured the same on every level of their study.
fn same_errors(a: &Value, b: &Value, tol: f64) {
    let levels = |r: &Value| r["stats"]["convergence"].as_array().unwrap().clone();
    let (a, b) = (levels(a), levels(b));
    assert!(!a.is_empty() && a.len() == b.len());
    for (a, b) in a.iter().zip(&b) {
        for (k, x) in a["values"].as_object().unwrap() {
            let (x, y) = (x.as_f64().unwrap(), b["values"][k].as_f64().unwrap());
            assert!((x - y).abs() <= tol * x.abs(), "{k}: {x} and {y}");
        }
    }
}

const MIXED_SPACE: &str = "[capabilities]\ninterpolate = true\n";

#[test]
fn function_space_modules_rebuild_e1() {
    let p = Project::new()
        .module(
            "test.space",
            "function_space",
            "[capabilities]\ninterpolate = true\nprovides_geometry = true\n",
        )
        .module(
            "test.space_table",
            "function_space",
            &format!("{MIXED_SPACE}extraction = \"table\"\n"),
        )
        .module(
            "test.space_module",
            "function_space",
            &format!("{MIXED_SPACE}extraction = \"module\"\n"),
        );
    let e1 = example("E01_poisson/problem.toml");
    let kernel = p.run("kernel", &e1);
    for m in ["space", "space_table", "space_module"] {
        let space = format!("space = {{ degree = 1, function_space = \"test.{m}@^0.1\" }}");
        let r = p.run(m, &with(&e1, "space = { degree = 1 }", &space));
        same_errors(&kernel, &r, 1e-9);
    }
}

/// The tables a function_space module lists in its manifest are there before
/// the spaces are, and reach the module (D-077).
#[test]
fn function_space_modules_get_the_mesh_tables_they_name() {
    let caps = |list: &str| format!("[capabilities]\ntopology = [{list}]\n");
    let p = Project::new()
        .module(
            "test.space_edges",
            "function_space",
            // In 2D the last is a table of edges to themselves.
            &caps("\"cells_edges\", \"edges_vertices\", \"edges_cells\", \"facets_edges\""),
        )
        .module("test.space", "function_space", &caps("\"cells_corners\""));
    let e1 = example("E01_poisson/problem.toml");
    let use_module = |m: &str| {
        let space = format!("space = {{ degree = 1, function_space = \"{m}@^0.1\" }}");
        with(&e1, "space = { degree = 1 }", &space)
    };
    let kernel = p.run("kernel", &e1);
    let r = p.run("edges", &use_module("test.space_edges"));
    same_errors(&kernel, &r, 1e-9);
    assert_eq!(r["stats"]["undeclared_topology"], serde_json::json!([]));
    let said = p.refused("corners", &use_module("test.space"));
    assert!(said.contains("cells_corners"), "{said}");
    assert!(said.contains("host.manifest"), "{said}");
}

/// u = x t^2, which Newmark's average acceleration gives exactly.
const WAVE: &str = r#"
schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "square"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 3, cell = "quad" }
[fields.u]
space = { degree = 1 }
units = "1"
[coefficients]
f = { expr = "2*x" }
[equations]
weak_form = "dt2(u)*v*dx + inner(grad(u), grad(v))*dx = f*v*dx"
[[bc]]
field = "u"
on = ["left", "right"]
use_
[initial.u]
value = 0
rate = 0
[time]
end = 0.5
dt0 = 0.1
[time_integrator]
use = "fem.ref.newmark@^1"
[linalg.default]
use = "fem.ref.direct@^1"
[expect.exact]
u = { expr = "x*t^2" }
[expect]
"error.l2" = { value = 0, atol = 1e-8 }
"#;

/// Heat with u = x t + the solution of E6, so that the boundary moves.
fn heat() -> String {
    let e6 = example("E06_heat/problem.toml");
    let e6 = with(
        &e6,
        "dx = 0\"",
        "dx = f*v*dx\"\n[coefficients]\nf = { expr = \"x\" }",
    );
    with(
        &e6,
        "sin(pi*x)*sin(pi*y)\" }\n\n[expect.conv",
        "sin(pi*x)*sin(pi*y) + x*t\" }\n\n[expect.conv",
    )
}

#[test]
fn function_space_modules_interpolate_initial_values() {
    let caps = format!("{MIXED_SPACE}extraction = \"table\"\n");
    let p = Project::new().module("test.space_table", "function_space", &caps);
    let e6 = with(
        &example("E06_heat/problem.toml"),
        "degree = 4",
        "degree = 1",
    );
    let e6 = with(
        &e6,
        "rate = { value = 1.0, tol = 0.1 }",
        "rate = { value = 1.0, tol = 100 }",
    );
    let e6 = with(&e6, "[initial.u]", "[initial.u]\nmethod = \"interpolate\"");
    let kernel = p.run("kernel", &e6);
    let own = "degree = 1, function_space = \"test.space_table@^0.1\"";
    same_errors(&kernel, &p.run("own", &with(&e6, "degree = 1", own)), 1e-9);
}

#[test]
fn bc_modules_give_e1_and_moving_boundary_values() {
    let vary = "[capabilities]\ntime_dependent = true\n";
    let rates = format!("{vary}derivatives = 2\n");
    let p = Project::new()
        .module("test.bc", "bc", "")
        .module("test.bc_time", "bc", vary)
        .module("test.bc_rates", "bc", &rates);
    let use_ = |m: &str, params: &str| format!("use = \"test.{m}@^0.1\"\nparams = {{ {params} }}");
    let e1 = example("E01_poisson/problem.toml");
    let own = with(&e1, "value = 0", &use_("bc", "scale = 0"));
    same_errors(&p.run("e1", &e1), &p.run("e1_own", &own), 1e-12);

    let kernel = p.run(
        "e6",
        &with(&heat(), "value = 0", "value = { expr = \"x*t\" }"),
    );
    let own = with(&heat(), "value = 0", &use_("bc_time", "power = 1"));
    same_errors(&kernel, &p.run("e6_own", &own), 1e-9);

    // Newmark asks for the second derivative: the module's own, or the
    // kernel's difference of its values.
    for m in ["bc_time", "bc_rates"] {
        p.run(m, &with(WAVE, "use_", &use_(m, "power = 2")));
    }
    let both = "value = 0\nuse = \"test.bc@^0.1\"";
    let said = p.refused("both", &with(&e1, "value = 0", both));
    assert!(said.contains("not both"), "{said}");
}

/// u = sin(2 pi x) sin(pi y): periodic in x.
fn periodic() -> String {
    let e1 = example("E01_poisson/problem.toml");
    let e1 = e1.replace("2*pi^2*sin(pi*x)", "5*pi^2*sin(2*pi*x + 1)");
    let e1 = e1.replace("sin(pi*x)*sin(pi*y)\" }", "sin(2*pi*x + 1)*sin(pi*y)\" }");
    with(&e1, "\"left\", \"right\", ", "")
}

#[test]
fn periodic_sides() {
    let p = Project::new().module(
        "test.bc_periodic",
        "bc",
        "[capabilities]\nkinds = [\"periodic\"]\n",
    );
    let table = "[[constraint]]\nkind = \"periodic\"\npairs = [[\"left\", \"right\"]]\n";
    // The rates are those of the example.
    let kernel = p.run("table", &(periodic() + table));
    let own = "[[bc]]\nfield = \"u\"\non = \"right\"\nuse = \"test.bc_periodic@^0.1\"\n";
    same_errors(&kernel, &p.run("module", &(periodic() + own)), 1e-9);

    // Periodic in both directions: every corner is one dof.
    let both = periodic().replace("sin(pi*y)", "sin(2*pi*y)");
    let both = both.replace("5*pi^2", "(8*pi^2 + 1)");
    let both = with(
        &both,
        "[[bc]]\nfield = \"u\"\non = [\"bottom\", \"top\"]\nvalue = 0\n",
        "",
    );
    let both = with(&both, "cells = 4", "cells = 8");
    let both = with(&both, "*dx = f", "*dx + u*v*dx = f");
    let pairs = "pairs = [[\"left\", \"right\"], [\"bottom\", \"top\"]]";
    p.run(
        "both",
        &(both + &with(table, "pairs = [[\"left\", \"right\"]]", pairs)),
    );
}

#[test]
fn constraints_that_disagree_are_refused() {
    let p = Project::new();
    let table = "[[constraint]]\nkind = \"periodic\"\npairs = [[\"left\", \"right\"]]\n";
    let side = |on: &str, v: u8| format!("[[bc]]\nfield = \"u\"\non = \"{on}\"\nvalue = {v}\n");
    let text = periodic() + &side("left", 0) + &side("right", 1) + table;
    let said = p.refused("values", &text);
    assert!(said.contains("space.constraint_conflict"), "{said}");

    let said = p.refused("sides", &(periodic() + &with(table, "right", "top")));
    assert!(said.contains("matches"), "{said}");
    let said = p.refused(
        "linear",
        &(periodic() + "[[constraint]]\nkind = \"linear\"\n"),
    );
    assert!(said.contains("kind linear"), "{said}");
}

#[test]
fn form_transforms_rewrite_the_form() {
    let p = Project::new().module("test.scale", "form_transform", "");
    let e1 = example("E01_poisson/problem.toml");
    let slot = |params: &str| {
        format!("[[form_transform]]\nuse = \"test.scale@^0.1\"\nparams = {{ {params} }}\n")
    };
    // Half the load, doubled by the module, is E1.
    let half = with(&e1, "\"2*pi^2*", "\"pi^2*");
    let r = p.run("scaled", &(half + &slot("term = 1, factor = 2.0")));
    same_errors(&p.run("e1", &e1), &r, 1e-12);

    // What comes back is checked like the user's text.
    let bad = "term = 1, expr = { coef = \"f\" }";
    let said = p.refused("no_test", &(e1.clone() + &slot(bad)));
    assert!(said.contains("form.not_linear_in_test"), "{said}");
    let bad = "term = 1, expr = { op = \"mul\", args = [{ coef = \"g\" }, { test = \"v\" }] }";
    let said = p.refused("unknown", &(e1.clone() + &slot(bad)));
    assert!(said.contains("unknown coefficient 'g'"), "{said}");
    let m = with(&e1, "system = \"nondimensional\"", "system = \"si\"");
    let m = with(&m, "f = {", "f = { units = \"m^-2\",");
    let bad = "term = 1, expr = { test = \"v\" }";
    let said = p.refused("units", &(m + &slot(bad)));
    assert!(said.contains("form.units"), "{said}");
}

/// The folder of the reference evaluator's library.
fn reference_library() -> String {
    let out = Command::new(env!("CARGO"))
        .current_dir(root())
        .args(["build", "-p", "fem-reference-capi"])
        .output()
        .expect("cargo runs");
    assert!(out.status.success(), "{}", text(&out));
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).parent().unwrap();
    target.join("debug").display().to_string()
}

#[test]
fn form_compilers_are_checked_and_cached() {
    let caps = "[capabilities]\nmax_order = 2\nkernels = [\"cell\", \"facet\"]\n";
    let p = Project::new().module("test.compiler", "form_compiler", caps);
    let log = p.path().join("builds");
    let builds = || {
        let l = std::fs::read_to_string(&log).unwrap_or_default();
        l.lines().count()
    };
    let slot = |scale: f64| {
        format!(
            "[form_compiler]\nuse = \"test.compiler@^0.1\"\n\
             params = {{ scale = {scale:?}, reference = \"{}\", log = \"{}\" }}\n",
            reference_library(),
            log.display()
        )
    };
    let e1 = with(
        &example("E01_poisson/problem.toml"),
        "levels = 5",
        "levels = 3",
    );
    let kernel = p.run("e1", &e1);
    let r = p.run("e1_compiled", &(e1.clone() + &slot(1.0)));
    same_errors(&kernel, &r, 1e-12);
    // Load, residual and Jacobian, once for all levels.
    let made = builds();
    assert!((1..=4).contains(&made), "{made} builds");
    assert_eq!(r["stats"]["compiled_kernels"]["reference"], 0);
    // The next run finds them.
    p.run("e1_again", &(e1.clone() + &slot(1.0)));
    assert_eq!(builds(), made);

    // A kernel that is wrong is not used.
    let r = p.run("e1_wrong", &(e1.clone() + &slot(1.001)));
    same_errors(&kernel, &r, 1e-12);
    assert_eq!(r["stats"]["compiled_kernels"]["compiled"], 0);
    let warned = r["warnings"].to_string();
    assert!(warned.contains("form.compiler_fallback"), "{warned}");

    // One that turns wrong later is found by the checks of a strict run.
    let late = slot(1.001).replace("scale =", "right = 30, scale =");
    let own = with(&e1, "cells = 4", "cells = 64");
    let own = own[..own.find("[expect").unwrap()].to_string()
        + &late
        + "[diagnostics]\nvalidate = \"strict\"\n";
    let out = p.fem("late", &own, &[]);
    let said = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(said.contains("form.kernel_mismatch"), "{said}");
    let r = p.run("e1_strict", &with(&own, "right = 30", "right = 100000"));
    let seen = r["stats"]["compared_cells"].as_u64();
    assert!(seen.is_some_and(|n| n > 0), "{}", r["stats"]);

    let e4 = example("E04_stokes/problem.toml");
    let e4 = with(&e4, "levels = 4", "levels = 3");
    let e4 = with(&e4, "tol = 0.1", "tol = 0.3");
    let r = p.run("e4", &(e4.clone() + &slot(1.0)));
    assert_eq!(r["stats"]["compiled_kernels"]["reference"], 0);
    same_errors(&p.run("e4_kernel", &e4), &r, 1e-9);
}

#[test]
fn one_module_replaces_several_stages() {
    let span = |list: &str| format!("[span]\nreplaces = [{list}]\n");
    let p = Project::new()
        .module("test.whole", "monolithic", "")
        .module(
            "test.whole_files",
            "monolithic",
            &span(
                "\"mesh\", \"mesh_transform\", \"function_space\", \"local_forms\", \
                 \"assemble\", \"bc\", \"solve\", \"postprocess\", \"write\"",
            ),
        )
        .module(
            "test.whole_mid",
            "monolithic",
            &span("\"function_space\", \"local_forms\", \"assemble\", \"bc\", \"solve\""),
        );
    let e1 = example("E01_poisson/problem.toml");
    let e1 = with(&e1, "levels = 5", "levels = 4");
    let kernel = p.run("kernel", &e1);

    // The module's own mesh, refined by the kernel for the next levels;
    // then the kernel's mesh.
    let r = p.run(
        "whole",
        &(e1.clone() + "[monolithic]\nuse = \"test.whole@^0.1\"\n"),
    );
    same_errors(&kernel, &r, 0.02);
    let r = p.run(
        "mid",
        &(e1.clone() + "[[span]]\nuse = \"test.whole_mid@^0.1\"\n"),
    );
    same_errors(&kernel, &r, 0.02);
    let written = |name: &str| p.path().join("runs").join(name).join("output").exists();
    assert!(written("mid"));

    // Up to its own output.
    let file = p.path().join("mine");
    let files = format!(
        "[[span]]\nuse = \"test.whole_files@^0.1\"\nparams = {{ file = \"{}\" }}\n",
        file.display()
    );
    let r = p.run("files", &(e1.clone() + &files));
    same_errors(&kernel, &r, 0.02);
    assert!(file.exists() && !written("files"));

    // What comes out is checked.
    let wrong = |params: &str| {
        let t = format!("[monolithic]\nuse = \"test.whole@^0.1\"\nparams = {{ {params} }}\n");
        p.refused("wrong", &(e1.clone() + &t))
    };
    let e = wrong("rows = 3");
    assert!(e.contains("one per mesh node and component are 25"), "{e}");
    let e = wrong("ordering = \"nobody\"");
    assert!(e.contains("nobody"), "{e}");
    // An ordering the kernel does not have comes from a file (D-017).
    let corners = "[[1, 0, 0], [0, 1, 0], [0, 0, 0]]";
    let table = format!("{{\"ordering\": \"lastfirst\", \"cells\": {{\"tri3\": {corners}}}}}");
    std::fs::write(p.path().join("lastfirst.json"), table).unwrap();
    let own = "[monolithic]\nuse = \"test.whole@^0.1\"\nparams = { ordering = \"lastfirst\" }\n\
               [mesh]\nnode_orderings = [\"lastfirst.json\"]\n";
    let more = "[output]\ncompression = 9\n";
    let r = p.run("lastfirst", &(e1.clone() + own + more));
    same_errors(&kernel, &r, 0.02);
    let e = p.refused(
        "no_ordering",
        &(e1.clone() + "[output]\nnode_ordering = \"x\"\n"),
    );
    assert!(
        e.contains("gmsh, pxf-1") || e.contains("pxf-1, gmsh, vtk"),
        "{e}"
    );
    let e = p.refused(
        "no_file",
        &(e1.clone() + &own.replace("lastfirst.json", "x.json")),
    );
    assert!(e.contains("plan.file") && e.contains("x.json"), "{e}");
    // And so is the range.
    let range = |list: &str| {
        let t = format!("[[span]]\nuse = \"test.whole@^0.1\"\nreplaces = [{list}]\n");
        p.refused("range", &(e1.clone() + &t))
    };
    let e = range("\"function_space\", \"solve\"");
    assert!(e.contains("must follow each other"), "{e}");
    let e = range("\"mesh\", \"mesh_transform\", \"function_space\"");
    assert!(e.contains("only has the outputs mesh and solution"), "{e}");
    let twice =
        "[monolithic]\nuse = \"test.whole@^0.1\"\n[[span]]\nuse = \"test.whole_mid@^0.1\"\n";
    let e = p.refused("twice", &(e1.clone() + twice));
    assert!(
        e.contains("plan.span") && e.contains("the same stage"),
        "{e}"
    );
}

#[test]
fn a_module_with_its_own_time_loop_emits_its_states() {
    let emits = "[requires.services]\n\"core.output.emit\" = \"^1\"\n";
    let p = Project::new().module("test.whole", "monolithic", emits);
    let whole = "[monolithic]\nuse = \"test.whole@^0.1\"\nparams = { steps = 3 }\n";
    let own = with(WAVE, "use_\n", "value = 0\n");
    let own = with(&own, "x*t^2\" }", "x*t\" }") + whole;
    let own = with(&own, "end = 0.5", "end = 3");
    let r = p.run("steps", &own);
    let run = std::fs::read(p.path().join("runs/steps/run.json")).unwrap();
    let run: Value = serde_json::from_slice(&run).unwrap();
    let t: Vec<f64> = run["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["t"].as_f64().unwrap())
        .collect();
    assert_eq!(t, [1.0, 2.0, 3.0], "{r}");
    // Times inside the run, one after the other.
    for (emit, words) in [
        (
            "[1, 1]",
            "at t = 1 after one at t = 1: the times must increase",
        ),
        ("[2, 1]", "at t = 1 after one at t = 2"),
        ("[1, 4]", "at t = 4, outside of the run from 0 to 3"),
        ("[-1]", "outside of the run"),
    ] {
        let given = format!("steps = 3, emit = {emit}");
        let e = p.refused("emit", &with(&own, "steps = 3", &given));
        assert!(e.contains(words), "{emit}: {e}");
    }
}

#[test]
fn modules_ask_each_other_through_the_kernel() {
    let ask = |v: &str| {
        format!(
            "[requires.services]\n\"core.output.emit\" = \"^1\"\n\
             \"ext.test.provider.run.params\" = \"{v}\"\n"
        )
    };
    let gives =
        |name: &str| format!("[[provides.service]]\nname = \"{name}\"\nversion = \"1.2\"\n");
    let p = Project::new()
        .module("test.scale", "form_transform", &ask("^1.0"))
        .module("test.whole", "monolithic", &ask("^1.2"))
        .module("test.newer", "monolithic", &ask("^2"))
        // Any type can provide.
        .module(
            "test.provider",
            "postprocessor",
            &gives("ext.test.provider.run.params"),
        )
        .module(
            "test.thief",
            "writer",
            &gives("ext.test.provider.run.params"),
        );
    let provider = |params: &str| {
        format!("[[service_provider]]\nuse = \"test.provider@^0.1\"\nparams = {{ {params} }}\n")
    };
    let asks = "params = { ask = \"ext.test.provider.run.params\", term = 0 }\n";

    // While planning: twice the stiffness, half the solution.
    let e1 = example("E01_poisson/problem.toml");
    let e1 = &e1[..e1.find("[expect.").unwrap()];
    let transform = format!("[[form_transform]]\nuse = \"test.scale@^0.1\"\n{asks}");
    let half = "[expect]\n\"max.u\" = { value = 0.5, atol = 0.03 }\n";
    let half = format!("{transform}{}{half}", provider("factor = 2.0"));
    p.run(
        "plan",
        &with(&format!("{e1}{half}"), "cells = 4", "cells = 16"),
    );

    // While running.
    let own = with(WAVE, "use_\n", "value = 0\n");
    let own = with(&own, "x*t^2\" }", "x*t\" }");
    let own = with(&own, "end = 0.5", "end = 3");
    let whole = |m: &str| format!("{own}[monolithic]\nuse = \"test.{m}@^0.1\"\n{asks}");
    p.run("run", &(whole("whole") + &provider("steps = 3")));

    let e = p.refused("none", &whole("whole"));
    assert!(e.contains("plan.service_missing"), "{e}");
    assert!(e.contains("[[service_provider]]"), "{e}");
    let e = p.refused("newer", &(whole("newer") + &provider("steps = 3")));
    assert!(e.contains("^2") && e.contains("the run has 1.2"), "{e}");
    let thief = "[[service_provider]]\nuse = \"test.thief@^0.1\"\n";
    let e = p.refused("thief", &(whole("whole") + thief));
    assert!(e.contains("start with ext.test.thief."), "{e}");
}

#[test]
fn registered_cells_run_e1() {
    let cell = |name: &str, side: f64, corners: &str, edges: &str, more: &str| {
        format!(
            "[[provides.cell_type]]\nname = \"{name}\"\ndim = 2\nvertices = {}\n\
             entities = {{ edges = {edges} }}\n{more}\n",
            corners.replace('1', &side.to_string())
        )
    };
    let around = "[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]";
    let rows = "[[0, 0], [1, 0], [0, 1], [1, 1]]";
    let (ring, grid) = (
        "[[0, 1], [1, 2], [2, 3], [3, 0]]",
        "[[0, 1], [0, 2], [1, 3], [2, 3]]",
    );
    let own = "quadrature = \"test.big_rule@^0.1\"\nvtk_map = [0, 1, 3, 2]";
    let p = Project::new()
        .module(
            "test.cells",
            "mesh_transform",
            &cell("test.ring", 1.0, around, ring, ""),
        )
        .module(
            "test.cells_big",
            "mesh_transform",
            &cell("test.big", 2.0, rows, grid, own),
        )
        .module(
            "test.cells_open",
            "mesh_transform",
            &cell("test.open", 1.0, rows, "[[0, 1]]", ""),
        )
        .module("test.big", "element", "")
        .module(
            "test.big_rule",
            "quadrature",
            "[capabilities]\nmax_degree = 9\n",
        )
        .module("test.writer", "writer", "");
    let e1 = with(
        &example("E01_poisson/problem.toml"),
        "cell = \"tri\"",
        "cell = \"quad\"",
    );
    let e1 = with(&e1, "levels = 5", "levels = 3");
    let used = |m: &str, cell: &str, corners: &str| {
        format!(
            "[[cell_type]]\nuse = \"test.{m}@^0.1\"\n[[mesh_transform]]\n\
             use = \"test.{m}@^0.1\"\nparams = {{ cell = \"{cell}\", corners = {corners} }}\n"
        )
    };

    // A quad with another name and its corners in a ring: refined by the
    // reference module and written to the usual file.
    let ring = used("cells", "test.ring", "[0, 1, 3, 2]");
    for degree in [1, 2] {
        let space = |t: &str| {
            let t = with(
                t,
                "space = { degree = 1 }",
                &format!("space = {{ degree = {degree} }}"),
            );
            // Only that the numbers agree counts here.
            t.replace("tol = 0.1", "tol = 2.0")
        };
        let kernel = p.run(&format!("quad{degree}"), &space(&e1));
        let r = p.run(&format!("ring{degree}"), &(space(&e1) + &ring));
        same_errors(&kernel, &r, 1e-9);
    }

    // A cell the kernel has no polynomials and no quadrature for.
    let one = &e1[..e1.find("[expect.convergence]").unwrap()];
    let max = "[expect]\n\"error.l2\" = { value = 0.0, atol = 0.1 }\n";
    let big = used("cells_big", "test.big", "[0, 1, 2, 3]");
    let big = format!("{one}{max}{big}[[writer]]\nuse = \"test.writer@^0.1\"\n");
    let own = with(
        &big,
        "degree = 1 }",
        "degree = 1, element = \"test.big@^0.1\" }",
    );
    let error = |name: &str, problem: &str| -> f64 {
        p.run(name, problem);
        let r = std::fs::read(p.path().join("runs").join(name).join("run.json")).unwrap();
        let r: Value = serde_json::from_slice(&r).unwrap();
        r["expect"][0]["value"].as_f64().unwrap()
    };
    let near = error("near", &format!("{one}{max}"));
    let x = error("big", &own);
    assert!((x - near).abs() < 1e-3 * near, "{x} and {near}");
    let e = p.refused("no_element", &big);
    assert!(e.contains("it needs an element module"), "{e}");

    let e = p.refused(
        "open",
        &(e1.clone() + &used("cells_open", "test.open", "[0]")),
    );
    assert!(e.contains("mesh.refcell_invalid"), "{e}");
}

/// dt(u) = 1 + n on a square, where `n` counts the steps.
const COUNTER: &str = r#"
schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "square"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 2, cell = "quad" }
[fields.u]
space = { degree = 1 }
units = "1"
[fields.n]
kind = "qp_state"
space = { degree = 2 }
units = "1"
[equations]
weak_form = "dt(u)*v*dx = (1 + n)*v*dx"
[initial.u]
value = 0
[time]
end = 0.5
dt0 = 0.1
[time_integrator]
use = "fem.ref.bdf@^1"
params = { order = 1 }
[checkpoint]
every = { every_steps = 2 }
[linalg.default]
use = "fem.ref.direct@^1"
[expect.exact]
u = 1.5
[expect]
"error.l2" = { value = 0.0, atol = 1e-12 }
"#;

#[test]
fn a_module_keeps_state_at_the_quadrature_points() {
    let caps = "[capabilities]\nmax_order = 2\nkernels = [\"cell\"]\n";
    let p = Project::new().module("test.compiler", "form_compiler", caps);
    let slot = |scale: f64| {
        format!(
            "[form_compiler]\nuse = \"test.compiler@^0.1\"\n\
             params = {{ scale = {scale:?}, counts = \"n\", reference = \"{}\", log = \"{}\" }}\n",
            reference_library(),
            p.path().join("builds").display()
        )
    };
    let counted = COUNTER.to_string() + &slot(1.0);
    p.run("whole", &counted);
    // Steps 1 to 4 are in the checkpoint, the count too.
    let o = p.fem("rest", &counted, &["--resume", "whole"]);
    assert!(o.status.success(), "{}", text(&o));

    // Nobody writes it: it stays as it starts.
    let still = with(COUNTER, "u = 1.5", "u = 1.0") + "[initial.n]\nvalue = 1\n";
    p.run("still", &still);

    // The reference evaluator cannot stand in for a kernel that writes.
    let e = p.refused("wrong", &(COUNTER.to_string() + &slot(1.5)));
    assert!(e.contains("form.kernel_mismatch"), "{e}");
    let e = p.refused("facet", &with(&counted, "n)*v*dx", "n)*v*ds"));
    assert!(e.contains("has no values on facets"), "{e}");
    let e = p.refused(
        "output",
        &(counted.clone() + "[output]\nfields = [\"n\"]\n"),
    );
    assert!(e.contains("not written"), "{e}");
}

#[test]
fn modules_add_fields_to_the_problem() {
    let p = Project::new()
        .module("test.scale", "form_transform", "")
        .module(
            "test.keeps",
            "form_transform",
            "[[storage]]\nname = \"m\"\nkind = \"qp_state\"\nunits = \"1\"\n",
        );
    let e1 = example("E01_poisson/problem.toml");
    let slot = |id: &str, params: &str| {
        format!("[[form_transform]]\nuse = \"{id}@^0.1\"\nparams = {{ {params} }}\n")
    };
    let kernel = p.run("e1", &e1);

    // An unknown of the module's own: p = u, in an equation it adds.
    let aux = "storage = [{ name = \"p\", kind = \"aux\", units = \"1\", space = { degree = 1 } }], \
               factor = 1.0, terms = [\
               { measure = { kind = \"dx\" }, expr = { op = \"mul\", args = [{ trial = \"p\" }, { test = \"v_p\" }] } }, \
               { measure = { kind = \"dx\" }, expr = { op = \"mul\", args = [{ const = -1.0 }, { trial = \"u\" }, { test = \"v_p\" }] } }]";
    let measured = with(&e1, "quantity = \"error.l2\"", "quantity = \"error.l2.p\"");
    let measured = with(&measured, "\"error.grad\"", "\"error.grad.p\"");
    let exact = "u = { expr = \"sin(pi*x)*sin(pi*y)\" }";
    let measured = with(
        &measured,
        exact,
        &format!("{exact}\np = {{ expr = \"sin(pi*x)*sin(pi*y)\" }}"),
    );
    p.run("aux", &(measured + &slot("test.scale", aux)));

    // Numbers at the quadrature points, by a transform or a manifest; at
    // the points the kernel itself takes for this load.
    let ones = "storage = [{ name = \"n\", kind = \"qp_state\", units = \"1\", initial = 1.0, \
                space = { degree = 3 } }], term = 1, expr = { op = \"mul\", args = \
                [{ const = -1.0 }, { known = \"n\" }, { coef = \"f\" }, { test = \"v\" }] }";
    let r = p.run("ones", &(e1.clone() + &slot("test.scale", ones)));
    same_errors(&kernel, &r, 1e-12);
    let m = with(&e1, "f*v*dx", "m*v*dx");
    let start = "[initial.m]\nvalue = { expr = \"2*pi^2*sin(pi*x)*sin(pi*y)\" }\n";
    p.run(
        "manifest",
        &(m + start + &slot("test.keeps", "factor = 1.0")),
    );
}

/// An auxiliary unknown is solved for like any other and starts at 0.
#[test]
fn auxiliary_fields_join_the_system() {
    let p = Project::new();
    let two = |kind: &str, start: &str| {
        let t = with(
            COUNTER,
            "[fields.n]\nkind = \"qp_state\"",
            &format!("[fields.n]\n{kind}"),
        );
        let t = with(&t, "space = { degree = 2 }", "space = { degree = 1 }");
        let t = with(
            &t,
            "[equations]\nweak_form = \"dt(u)*v*dx = (1 + n)*v*dx\"",
            "[equations.weak_form]\nu = \"dt(u)*v*dx - n*v*dx = v*dx\"\nn = \"dt(n)*v*dx = v*dx\"",
        );
        // n = t, u = sum of dt (1 + t).
        let t = with(&t, "u = 1.5", "u = 0.65\nn = 0.5");
        let t = with(
            &t,
            "\"error.l2\" =",
            "\"error.l2.n\" = { value = 0.0, atol = 1e-12 }\n\"error.l2.u\" =",
        );
        t + start
    };
    p.run("unknown", &two("", "[initial.n]\nvalue = 0\n"));
    p.run("aux", &two("kind = \"aux\"", ""));
    let e = p.refused("no_start", &two("", ""));
    assert!(e.contains("initial.n"), "{e}");
}

#[test]
fn a_mixed_space_is_the_same_as_two_fields() {
    let p = Project::new();
    let e4 = example("E04_stokes/problem.toml");
    let e4 = with(&e4, "levels = 4", "levels = 3");
    let e4 = with(&e4, "tol = 0.1", "tol = 0.3");
    let two = "[fields.u]\nspace = { degree = 2, components = 2 }\nunits = \"1\"\n\n\
               [fields.p]\nspace = { degree = 1 }\nunits = \"1\"\n";
    let one = "[fields.up]\nspace = { mixed = [{ degree = 2, components = \"vector\" }, \
               { degree = 1 }] }\nunits = \"1\"\n";
    let mixed = with(&e4, two, one);
    let kernel = p.run("two", &e4);
    same_errors(&kernel, &p.run("mixed", &mixed), 1e-15);

    // Changed on the command line, the problem is written anew; its copy
    // in the run folder still runs.
    let o = p.fem("set", &mixed, &["--set", "meta.name=again"]);
    assert!(o.status.success(), "{}", text(&o));
    let copy = p.path().join("runs/set/problem.toml");
    let copy = std::fs::read_to_string(copy).unwrap();
    same_errors(&kernel, &p.run("copy", &copy), 1e-15);
}

/// Two distributed orders, one with a weight that changes in space, with an
/// integrator that takes them: u = t.
#[test]
fn an_integrator_gets_the_distributed_orders() {
    let services = [
        "assemble.force",
        "assemble.term",
        "assemble.combination",
        "vector.combine",
        "linalg.solve",
    ];
    let services: String = services
        .iter()
        .map(|s| format!("\"core.{s}\" = \"^1\"\n"))
        .collect();
    let takes = |accepts: &str| {
        format!("[requires.services]\n{services}[capabilities]\naccepts = {{ {accepts} }}\n")
    };
    let p = Project::new()
        .module(
            "test.spread",
            "time_integrator",
            &takes("max_order = 1, densities = true"),
        )
        .module("test.points", "time_integrator", &takes("max_order = 0.5"));
    let problem = r#"
schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "square"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 1, cell = "quad" }
# The test module gives a factor per node.
[space]
renumber = false
[fields.u]
space = { degree = 1 }
units = "1"
[coefficients]
phi = { of = "alpha", expr = "gamma(2 - alpha)" }
psi = { of = "alpha", expr = "gamma(2 - alpha)*(1 + dot(x, e))" }
e = [1, 1]
g = { expr = "3 + x + y" }
[equations]
weak_form = "dt(u)*v*dx + 2*dt_dist(u, phi, 0.5, 1)*v*dx + dt_dist(u, psi, 0, 1)*v*dx = g*v*dx"
[initial.u]
value = 0
[time]
end = 1
dt0 = 1
[time_integrator]
use = "test.spread@^0.1"
params = { c = [1, 2, 2, 3] }
[linalg.default]
use = "fem.ref.direct@^1"
[expect.exact]
u = 1
[expect]
"error.l2" = { value = 0.0, atol = 1e-12 }
"#;
    p.run("spread", problem);

    for (integrator, why) in [
        (
            "fem.ref.bdf@^1",
            "does not accept fractional or distributed-order terms",
        ),
        (
            "test.points@^0.1",
            "does not accept distributed orders whose weight does not depend on x",
        ),
    ] {
        let e = p.refused("classical", &with(problem, "test.spread@^0.1", integrator));
        assert!(e.contains(why), "{e}");
    }
    let e = p.refused(
        "of",
        &with(problem, "phi = { of = \"alpha\"", "phi = { of = \"beta\""),
    );
    assert!(e.contains("not of beta"), "{e}");
    let e = p.refused(
        "syntax",
        &with(problem, "\"gamma(2 - alpha)\"", "\"gama(2 - alpha)\""),
    );
    assert!(e.contains("gama"), "{e}");
}

/// A dataset of a run's results.h5.
fn result(p: &Project, run: &str, name: &str) -> Vec<f64> {
    let f = p.path().join("runs").join(run).join("results.h5");
    let f = hdf5::File::open(f).expect("results.h5");
    let d = f.dataset(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    d.read_raw::<f64>().expect("numbers")
}

#[test]
fn values_come_from_files() {
    let p = Project::new();
    // E6 goes on from the initial values of its first run.
    let e6 = example("E06_heat/problem.toml");
    let kernel = p.run("kernel", &e6);
    let expr = "value = { expr = \"sin(pi*x)*sin(pi*y)\" }";
    let file = "value = { file = \"runs/kernel/results.h5\", dataset = \"/objects/u_000000\" }";
    let r = p.run("start", &with(&e6, expr, file));
    same_errors(&kernel, &r, 1e-9);

    // Coefficients at the nodes and in the cells of the mesh. `k` has a
    // gradient; the initial values are at the nodes of a coarser element.
    let problem = r#"
schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "square"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 4, cell = "quad" }
[fields.u]
space = { degree = 2 }
units = "1"
[coefficients]
k = { expr = "1 + x + 2*y" }
q = { expr = "2 + (x - 0.5)/abs(x - 0.5)" }
g = [1, 2]
[equations]
weak_form = "dt(u)*v*dx + k*inner(grad(u), grad(v))*dx + dot(g, grad(v))*dx = q*v*dx + k*v*ds"
[initial.u]
value = { expr = "x - y" }
[time]
end = 0.2
dt0 = 0.1
[time_integrator]
use = "fem.ref.bdf@^1"
params = { order = 1 }
[linalg.default]
use = "fem.ref.direct@^1"
[[writer]]
use = "fem.ref.vtkhdf@^1"
"#;
    p.run("expr", problem);
    let points = result(&p, "expr", "/objects/mesh_vtk/points");
    let points: Vec<&[f64]> = points.chunks(3).collect();
    let cells = 16;
    let k: Vec<f64> = points.iter().map(|x| 1.0 + x[0] + 2.0 * x[1]).collect();
    let u: Vec<f64> = points.iter().map(|x| x[0] - x[1]).collect();
    let f = hdf5::File::open(p.path().join("runs/expr/results.h5")).unwrap();
    let conn = f
        .dataset("/objects/mesh_vtk/blocks/0/connectivity")
        .unwrap();
    let conn = conn.read_raw::<i32>().unwrap();
    let right = |c: &[i32]| c.iter().map(|&n| points[n as usize][0]).sum::<f64>() > 2.0;
    let q: Vec<f64> = conn
        .chunks(4)
        .map(|c| if right(c) { 3.0 } else { 1.0 })
        .collect();
    assert_eq!(q.len(), cells);
    let data = hdf5::File::create(p.path().join("data.h5")).unwrap();
    for (name, v) in [("k", &k), ("u", &u), ("q", &q)] {
        let d = data.new_dataset::<f64>().shape(v.len()).create(name);
        d.unwrap().write_raw(&v[..]).unwrap();
    }
    let d = data
        .new_dataset::<f64>()
        .shape((points.len(), 2))
        .create("w");
    d.unwrap()
        .write_raw(&[k.clone(), u.clone()].concat())
        .unwrap();
    let mut hole = k.clone();
    hole[3] = f64::NAN;
    let d = data.new_dataset::<f64>().shape(k.len()).create("hole");
    d.unwrap().write_raw(&hole).unwrap();
    data.close().unwrap();
    let from =
        |name: &str| format!("{{ file = \"data.h5\", dataset = \"/{name}\", units = \"1\" }}");
    let t = with(problem, "{ expr = \"1 + x + 2*y\" }", &from("k"));
    let t = with(&t, "{ expr = \"2 + (x - 0.5)/abs(x - 0.5)\" }", &from("q"));
    let t = with(&t, "{ expr = \"x - y\" }", &from("u"));
    let t = with(&with(&t, "g = [1, 2]\n", ""), "dot(g,", "dot(grad(k),");
    p.run("files", &t);
    let at = "value = { file";
    let by_node = with(&t, at, &format!("method = \"interpolate\"\n{at}"));
    p.run("by_node", &by_node);
    // The values of a run at the nodes say themselves where they belong.
    let pxf = "\"runs/expr/results.h5\", dataset = \"u_nodes_000000\"";
    p.run("nodes", &with(&t, "\"data.h5\", dataset = \"/u\"", pxf));
    for run in ["files", "by_node", "nodes"] {
        for step in ["u_000000", "u_000001"] {
            let name = format!("/objects/{step}/values");
            let (a, b) = (result(&p, "expr", &name), result(&p, run, &name));
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(&b) {
                assert!((a - b).abs() < 1e-10, "{run} {step}: {a} and {b}");
            }
        }
    }

    for (what, old, new, why) in [
        ("missing", "data.h5", "nothing.h5", "cannot read"),
        ("name", "\"/k\"", "\"/nope\"", "there is no dataset /nope"),
        ("mesh", "cells = 4", "cells = 5", "25 cells"),
        ("shape", "\"/u\"", "\"/w\"", "2 number(s) in a row"),
        (
            "gradient",
            "k*inner(grad(u)",
            "dot(grad(q), grad(v))*dx + k*inner(grad(u)",
            "no gradient",
        ),
        ("unit", "k*inner", "nope*inner", "nope"),
        (
            "hole",
            "\"/k\"",
            "\"/hole\"",
            "not all of its numbers are finite",
        ),
    ] {
        let e = p.refused(what, &with(&t, old, new));
        assert!(e.contains(why), "{what}: {e}");
    }
    // Planning looks at the header only.
    let hole = p.path().join("hole.toml");
    let o = Command::new(env!("CARGO_BIN_EXE_fem"))
        .env("FEM_BUILTIN_MODULES", modules())
        .args(["check", "--project"])
        .args([p.path(), &hole])
        .output()
        .expect("fem runs");
    assert!(o.status.success(), "{}", text(&o));
    let e = with(&e6, expr, &file.replace(" }", ", units = \"K\" }"));
    let e = p.refused("kelvin", &e);
    assert!(e.contains("the problem says K"), "{e}");
}

/// An example with its weak form replaced by a module.
fn formulated(text: &str, module: &str, params: &str) -> String {
    let start = text.find("[equations").expect("equations");
    let end = start
        + text[start..]
            .find("\n[[")
            .or(text[start..].find("\n[linalg"))
            .unwrap();
    let own = format!("[equations]\nuse = \"{module}@^0.1\"\nparams = {{ {params} }}\n");
    format!("{}{own}{}", &text[..start], &text[end..])
}

#[test]
fn formulation_modules_take_the_place_of_the_weak_form() {
    let caps = |c: &str| format!("[capabilities]\n{c}\n");
    let heat = "terms = [\"dt\", \"linear\"]\nsymmetric = true\nmax_cells = 5";
    let services = [
        "constraints.apply",
        "assemble.action",
        "assemble.jacobian",
        "assemble.combination",
        "vector.combine",
        "linalg.solve",
    ];
    let services = services.map(|s| format!("\"core.{s}\" = \"^1\"\n"));
    let services = format!("[requires.services]\n{}", services.concat());
    let p = Project::new()
        .module("test.neo_hooke", "formulation", "")
        .module("test.stokes", "formulation", &caps("facets = true"))
        .module(
            "test.dg",
            "formulation",
            &caps("facets = true\nneeds = [\"interior_facets\"]"),
        )
        .module("test.heat", "formulation", &caps(heat))
        .module(
            "test.heat_rest",
            "formulation",
            &caps("terms = [\"dt\", \"rest\"]\naction = true"),
        )
        .module(
            "test.heat_state",
            "formulation",
            &format!(
                "{}[[storage]]\nname = \"k\"\nkind = \"qp_state\"\nunits = \"1\"\n",
                caps("terms = [\"dt\", \"rest\"]")
            ),
        )
        .module("test.integrator", "time_integrator", &services);

    // The module's own tangent: Newton must also take as many steps.
    let e10 = example("E10_neo_hookean/problem.toml");
    let e10 = with(&e10, "levels = 4", "levels = 3");
    let e10 = with(&e10, "tol = 0.1", "tol = 0.3");
    let own = formulated(&e10, "test.neo_hooke", "");
    let (a, b) = (p.run("e10", &e10), p.run("e10_own", &own));
    same_errors(&a, &b, 1e-11);

    // Two fields, boundary facets.
    let e4 = example("E04_stokes/problem.toml");
    let e4 = with(&e4, "levels = 4", "levels = 3");
    let e4 = with(&e4, "tol = 0.1", "tol = 0.3");
    let own = formulated(&e4, "test.stokes", "");
    // The error is 3e-4, so this is rounding in the values of u.
    same_errors(&p.run("e4", &e4), &p.run("e4_own", &own), 1e-10);

    // Facets between cells.
    let e14 = example("E14_dg_poisson/problem.toml");
    let e14 = with(&e14, "levels = 4", "levels = 3");
    let e14 = with(&e14, "tol = 0.1", "tol = 0.3");
    let own = formulated(&e14, "test.dg", "");
    same_errors(&p.run("e14", &e14), &p.run("e14_own", &own), 1e-9);

    // Matrices of the time system, in blocks of 5 cells.
    let e6 = example("E06_heat/problem.toml");
    let e6 = with(&e6, "degree = 4", "degree = 2");
    let e6 = with(&e6, "levels = 4", "levels = 2");
    let e6 = with(&e6, "tol = 0.1", "tol = 0.3");
    let kernel = p.run("e6", &e6);
    let own = formulated(&e6, "test.heat", "");
    same_errors(&kernel, &p.run("e6_own", &own), 1e-11);

    // It reads what it keeps at the quadrature points.
    let own = formulated(&e6, "test.heat_state", "") + "[initial.k]\nvalue = 1\n";
    same_errors(&kernel, &p.run("state", &own), 1e-9);
    let e = p.refused("state_2", &with(&own, "value = 1\n", "value = 2\n"));
    assert!(e.contains("FAIL convergence"), "{e}");

    // `action`, through an integrator that never makes that matrix.
    let bdf = "use = \"fem.ref.bdf@^1\"\nparams = { order = 1 }";
    let by = "use = \"test.integrator@^0.1\"\nparams = { jacobian = true }";
    let act = |s: &str| with(&formulated(&e6, "test.heat_rest", s), bdf, by);
    same_errors(&kernel, &p.run("action", &act("")), 1e-9);
    let e = p.refused("half", &act("action = 0.5"));
    assert!(e.contains("FAIL convergence"), "{e}");
}

/// `assemble` (D-138): the module makes the global system, the kernel folds
/// the constraints in, runs Newton and the time steps.
#[test]
fn a_formulation_module_may_assemble_the_global_system() {
    let caps =
        |terms: &str| format!("[capabilities]\nassembles_global = true\nterms = [{terms}]\n");
    let p = Project::new()
        .module("test.global", "formulation", &caps("\"dt\", \"linear\""))
        .module("test.global_rest", "formulation", &caps("\"rest\""));
    // The matrices of a time problem.
    let e6 = example("E06_heat/problem.toml");
    let e6 = with(&e6, "degree = 4", "degree = 1");
    let e6 = with(&e6, "levels = 4", "levels = 2");
    let e6 = &e6[..e6.find("[expect.convergence]").unwrap()];
    let own = formulated(e6, "test.global", "");
    p.run("e6", e6);
    p.run("e6_own", &own);
    let same = |a: &str, b: &str| {
        let (a, b) = (p.field(a, "u"), p.field(b, "u"));
        assert!(a.len() == b.len() && !a.is_empty());
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-12, "{x} {y}");
        }
    };
    same("e6", "e6_own");

    // Residual and tangent, a coefficient, and boundary values that are not 0.
    let e1 = example("E01_poisson/problem.toml");
    let e1 = &e1[..e1.find("[expect.exact]").unwrap()];
    let e1 = with(e1, "cell = \"tri\"", "cell = \"quad\"");
    let e1 = with(
        &e1,
        "f = { expr = \"2*pi^2*sin(pi*x)*sin(pi*y)\" }",
        "f = 3",
    );
    let e1 = with(&e1, "value = 0", "value = { expr = \"1 + x*y\" }");
    let own = formulated(&e1, "test.global_rest", "");
    p.run("e1", &e1);
    p.run("e1_own", &own);
    same("e1", "e1_own");
    assert!(p.field("e1", "u").iter().any(|x| *x > 1.5));

    let wrong = formulated(&e1, "test.global_rest", "bad = \"entry\"");
    let e = p.refused("entry", &wrong);
    assert!(e.contains("couples the dofs 0 and"), "{e}");
}

#[test]
fn a_formulation_module_keeps_state_at_the_quadrature_points() {
    let state = "[[storage]]\nname = \"n\"\nkind = \"qp_state\"\nunits = \"1\"\n\
                 [[storage]]\nname = \"last\"\nkind = \"qp_state\"\nunits = \"1\"\nshape = [2]\n";
    let caps = |terms: &str| format!("[capabilities]\nterms = [{terms}]\n{state}");
    let p = Project::new()
        .module("test.counter", "formulation", &caps("\"dt\", \"rest\""))
        .module("test.heat_none", "formulation", &caps("\"dt\", \"linear\""));
    let own = with(
        COUNTER,
        "[fields.n]\nkind = \"qp_state\"\nspace = { degree = 2 }\nunits = \"1\"\n",
        "",
    );
    let slot = |id: &str, params: &str| {
        let slot = format!("use = \"{id}@^0.1\"\nparams = {{ {params} }}");
        with(&own, "weak_form = \"dt(u)*v*dx = (1 + n)*v*dx\"", &slot)
    };

    // Several Newton iterations in every step, each step counted once.
    let counted = slot("test.counter", "tangent = 0.5");
    let counted = with(&counted, "atol = 1e-12", "atol = 1e-6");
    let steps = |name: &str| {
        let r = p.path().join("runs").join(name).join("report.json");
        let r: Value = serde_json::from_slice(&std::fs::read(r).unwrap()).unwrap();
        r["steps"].as_u64().unwrap()
    };
    p.run("whole", &counted);
    assert_eq!(steps("whole"), 5);
    // Steps 1 to 4 are in the checkpoint, with what the module wrote.
    let o = p.fem("rest", &counted, &["--resume", "whole"]);
    assert!(o.status.success(), "{}", text(&o));

    // Newton is too slow with dt = 0.1, so that step is rejected; ten steps
    // half as long follow, and u = 0.05 (1 + 2 + ... + 10).
    let halved = with(&counted, "tangent = 0.5", "tangent = 1.0, step = 0.05");
    let halved = with(&halved, "order = 1", "order = 1, max_newton = 10");
    let halved = with(&halved, "u = 1.5", "u = 2.75");
    p.run("halved", &halved);
    assert_eq!(steps("halved"), 10);

    // A field it does not return keeps its values, n = 0 here.
    let e = p.refused("part", &slot("test.counter", "bad = \"state_part\""));
    assert!(e.contains("FAIL"), "{e}");
    for (what, says) in [
        ("state_nan", "not finite"),
        ("state_size", "the block needs"),
        ("state_name", "not a qp_state field of its [[storage]]"),
        ("state_twice", "last twice"),
        ("state_unit", "host.port_units"),
    ] {
        let e = p.refused("bad", &slot("test.counter", &format!("bad = \"{what}\"")));
        assert!(e.contains(says), "{what}: {e}");
    }

    // Without the term rest it never sees the solution.
    let o = p.fem("none", &slot("test.heat_none", ""), &[]);
    let said = text(&o);
    assert!(
        said.contains("plan.state_kept") && said.contains("n, last stays as it starts"),
        "{said}"
    );
}

#[test]
fn formulation_modules_are_checked() {
    let p = Project::new()
        .module(
            "test.heat",
            "formulation",
            "[capabilities]\nterms = [\"dt\", \"linear\"]\nsymmetric = true\n",
        )
        .module(
            "test.heat_what",
            "formulation",
            "[capabilities]\nterms = [\"mass\"]\n",
        );
    let e6 = example("E06_heat/problem.toml");
    let e6 = with(&e6, "degree = 4", "degree = 1");
    let bad = |what: &str| {
        let s = format!("bad = \"{what}\"");
        p.refused("bad", &formulated(&e6, "test.heat", &s))
    };
    for (what, says) in [
        ("no_matrix", "returned no matrices for the term"),
        ("nan", "not finite"),
        ("not_symmetric", "declares symmetric matrices"),
        ("size", "the block needs"),
    ] {
        let e = bad(what);
        assert!(e.contains(says), "{what}: {e}");
    }
    let e = p.refused("what", &formulated(&e6, "test.heat_what", ""));
    assert!(e.contains("mass is not a term"), "{e}");
    let both = "[equations]\nuse = \"test.heat@^0.1\"\n";
    let e = p.refused("both", &with(&e6, "[equations]\n", both));
    assert!(
        e.contains("either a weak_form or a formulation module"),
        "{e}"
    );
    let own = formulated(&e6, "test.heat", "");
    let none = with(&own, "use = \"test.heat@^0.1\"\nparams = {  }\n", "");
    let e = p.refused("none", &none);
    assert!(
        e.contains("either a weak_form or a formulation module"),
        "{e}"
    );
}

/// Flow through a channel 1 m high and long, in SI units. The velocity and
/// the pressure are in the spaces.
const CHANNEL: &str = r#"
schema = "fem.problem/1.0"
[units]
system = "si"
[geometry]
shape = "square"
size = "1 m"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 2, cell = "tri" }
FIELDS
[coefficients]
mu = { value = 1e-3, units = "Pa*s" }
[equations.weak_form]
u = "mu*inner(grad(u), grad(v))*dx - p*div(v)*dx = 0"
p = "q*div(u)*dx = 0"
[[bc]]
field = "u"
on = ["left", "bottom", "top"]
value = { expr = ["y*(1 - y)", "0"], units = "m/s" }
[linalg.default]
use = "fem.ref.direct@^1"
[expect.exact]
u = { expr = ["y*(1 - y)", "0"], units = "m/s" }
p = { expr = "2e-3*(1 - x)", units = "Pa" }
[expect.u]
quantity = "error.l2.u"
value = 0
atol = "1e-12 m^2/s"
[expect.p]
quantity = "error.l2.p"
value = 0
atol = "1e-12 Pa*m"
"#;

#[test]
fn the_parts_of_a_mixed_space_have_their_own_units() {
    let p = Project::new();
    let two = "[fields.u]\nspace = { degree = 2, components = 2 }\nunits = \"m/s\"\n\
               [fields.p]\nspace = { degree = 1 }\nunits = \"Pa\"\n";
    let mixed = |u: &str, p: &str, all: &str| {
        let parts = format!("{{ degree = 2, components = 2{u} }}, {{ degree = 1{p} }}");
        format!("[fields.up]\nspace = {{ mixed = [{parts}] }}\n{all}")
    };
    let (u, pa) = (", units = \"m/s\"", ", units = \"Pa\"");
    let with_fields = |f: &str| with(CHANNEL, "FIELDS", f);
    p.run("two", &with_fields(two));
    p.run("mixed", &with_fields(&mixed(u, pa, "")));
    // The field's unit is the one of the parts that have none.
    p.run("short", &with_fields(&mixed("", pa, "units = \"m/s\"\n")));
    let e = p.refused("same", &with_fields(&mixed("", "", "units = \"m/s\"\n")));
    assert!(e.contains("units"), "{e}");
}

/// Vector values and Piola maps would give wrong numbers (v1.1, D-135).
#[test]
fn elements_with_vector_values_are_refused() {
    let e1 = with(
        &example("E01_poisson/problem.toml"),
        "space = { degree = 1 }",
        "space = { degree = 1, element = \"test.flux@^0.1\" }",
    );
    let deferred = |s: &str| {
        assert!(s.contains("plan.not_supported"), "{s}");
        assert!(s.contains("not supported yet by the assembly"), "{s}");
    };
    // By the manifest, while planning: the module has not started.
    for (says, map) in [
        (
            "mapping = \"contravariant_piola\"",
            "contravariant_piola map",
        ),
        ("value_shapes = [\"vector\"]", "vector values"),
    ] {
        let p = Project::new().module("test.flux", "element", &format!("[capabilities]\n{says}\n"));
        let o = p.fem("said", &e1, &[]);
        assert_eq!(o.status.code(), Some(1), "{}", text(&o));
        deferred(&text(&o));
        assert!(text(&o).contains(map), "{}", text(&o));
        let run = std::fs::read(p.path().join("runs/said/run.json")).unwrap();
        let run: Value = serde_json::from_slice(&run).unwrap();
        let calls = run["calls"].as_array().expect("calls").to_vec();
        let own = |c: &&Value| c["module"].as_str().is_some_and(|m| m.starts_with("test."));
        assert_eq!(calls.iter().filter(own).count(), 0, "{calls:?}");
    }
    // A manifest that does not say it: by what the module answers, before
    // anything is assembled.
    let p = Project::new().module("test.flux", "element", "");
    let s = p.refused("silent", &e1);
    deferred(&s);
    assert!(s.contains("contravariant_piola map"), "{s}");
}

/// `auto` in the reference solvers: the method for symmetric positive
/// definite matrices first, the general one when it fails (D-135).
#[test]
fn solvers_choose_their_method_by_the_matrix() {
    let p = Project::new();
    let slot = |text: &str, set: &str| {
        let new = format!("[linalg.default]\nuse = {set}\n");
        with(
            text,
            "[linalg.default]\nuse = \"fem.ref.direct@^1\"\n",
            &new,
        )
    };
    let (direct, cg) = ("\"fem.ref.direct@^1\"", "\"fem.ref.cg_amg@^1\"");
    let used = |r: &Value| {
        let l = &r["linalg"]["default"];
        let m: Vec<String> = l["methods"].as_object().unwrap().keys().cloned().collect();
        (m, l["fell_back"].as_u64().unwrap())
    };

    let e1 = example("E01_poisson/problem.toml");
    let (m, back) = used(&p.run("e1", &e1));
    assert_eq!((m, back), (vec!["sparse Cholesky (faer)".to_string()], 0));
    let (m, back) = used(&p.run("e1_cg", &slot(&e1, cg)));
    assert!(m.iter().all(|m| m.starts_with("CG")) && back == 0, "{m:?}");

    // Symmetric with a positive diagonal, but shifted past the first
    // eigenvalue of the Laplacian: indefinite.
    let (shifted, _) = e1.split_once("[expect.exact]").unwrap();
    let form = "inner(grad(u), grad(v))*dx";
    let shifted = with(shifted, form, &format!("{form} - 50*u*v*dx"));
    let lu = |text: &str| slot(text, &format!("{direct}\nparams = {{ method = \"lu\" }}"));
    // The pressure of a nearly incompressible body has a negative diagonal,
    // which rules Cholesky out without an attempt.
    let mesh = "examples/E03_cooks_membrane/cook.msh";
    std::fs::copy(root().join(mesh), p.path().join("cook.msh")).unwrap();
    let cook = example("E03_cooks_membrane/nearly_incompressible.toml");
    for (name, text, tried) in [("shifted", &*shifted, 1), ("cook", &*cook, 0)] {
        let (m, back) = used(&p.run(name, text));
        assert_eq!((m, back), (vec!["sparse LU (faer)".to_string()], tried));
        let other = format!("{name}_lu");
        let (m, back) = used(&p.run(&other, &lu(text)));
        assert_eq!((m, back), (vec!["sparse LU (faer)".to_string()], 0));
        let u = "objects/u_000000/values";
        assert_eq!(result(&p, name, u), result(&p, &other, u));
    }
    let (m, back) = used(&p.run("shifted_cg", &slot(&shifted, cg)));
    assert!(
        m.iter().all(|m| m.starts_with("GMRES")) && back == 1,
        "{m:?}"
    );
}
