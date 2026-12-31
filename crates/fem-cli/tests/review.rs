//! What a second look at the kernel found: names that mislead, and answers
//! that are wrong without a word. Every test failed before the fix.

mod support;

use serde_json::Value;
use support::project::{Project, with};
use support::text;

/// `-div(grad(u)) = 1` on the unit square.
const SQUARE: &str = r#"schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "square"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 2 }
[fields.u]
space = { degree = 1 }
[coefficients]
f = 1
[equations]
weak_form = 'inner(grad(u), grad(v))*dx = f*v*dx'
[linalg.default]
use = "fem.ref.direct@^1"
[[bc]]
field = "u"
on = "left"
value = 0
"#;

/// `u = f` for a vector `u`: the answer is `f` where the elements hold it.
const VECTOR: &str = r#"schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "square"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 2 }
[fields.u]
space = { degree = 1, components = 2 }
[coefficients]
a = { expr = "x" }
g = [3, -4]
[equations]
weak_form = 'dot(u, v)*dx = a*dot(g, v)*dx'
[linalg.default]
use = "fem.ref.direct@^1"
"#;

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

fn file(p: &Project, name: &str, text: &str) {
    std::fs::write(p.path().join(name), text).unwrap();
}

/// The numbers of the last output of the probe.
fn scalar(report: &Value, name: &str) -> f64 {
    let all = report["stats"]["scalars"].as_array().expect("scalars");
    let v = all.last().expect("an output")["values"][format!("probe.{name}")].as_f64();
    v.unwrap_or_else(|| panic!("no {name}: {all:?}"))
}

const PROBE: &str = "[[postprocessor]]\nuse = \"fem.ref.probe@^1\"\nparams = { points = ";

fn probe(points: &str) -> String {
    format!("{PROBE}{points} }}\n")
}

#[test]
fn old_names_say_the_new_ones() {
    let p = Project::new();
    let form = "= f*v*dx'";
    wrong(
        &p,
        &with(SQUARE, form, "+ h*u*v*ds(\"right\") = f*v*dx'"),
        &["unknown name 'h'", "the size of a cell is `cell_size`"],
    );
    wrong(
        &p,
        &with(SQUARE, form, "= indicator(x, 0, 0.5)*v*dx'"),
        &["indicator", "between"],
    );
    let exact = "[expect.exact]\nu = 0\n[expect]\n\"error.h1\" = { value = 0, atol = 1 }\n";
    wrong(
        &p,
        &format!("{SQUARE}{exact}"),
        &["error.h1 is called error.grad now: write error.grad"],
    );
    wrong(
        &p,
        &format!("{SQUARE}[output]\noff_grid = \"snap\"\n"),
        &["\"snap\" is called \"nearest_step\" now"],
    );
}

#[test]
fn a_coefficient_cannot_take_a_name_of_the_form() {
    let p = Project::new();
    for (name, what) in [
        ("u", "an unknown of [fields]"),
        ("n", "the normal of the boundary"),
        ("x", "the position"),
        ("t", "the time"),
        ("cell_size", "the size of a cell"),
        ("exp", "a function"),
    ] {
        let named = format!("[coefficients]\n{name} = 2\n");
        let said =
            format!("`{name}` cannot be the name of a coefficient: in a weak form it is {what}");
        wrong(&p, &with(SQUARE, "[coefficients]\n", &named), &[&said]);
    }
}

#[test]
fn an_included_file_adds_its_tables() {
    let p = Project::new();
    file(
        &p,
        "base.toml",
        &format!("{SQUARE}{}", probe("[[0.0, 0.5], [1.0, 0.5]]")),
    );
    let more = "schema = \"fem.problem/1.0\"\ninclude = [\"base.toml\"]\n[coefficients]\nf = 0\n\
                [[bc]]\nfield = \"u\"\non = \"right\"\nvalue = 1\n";
    let r = p.run("both", more);
    assert_eq!((scalar(&r, "u[0]"), scalar(&r, "u[1]")), (0.0, 1.0));
    // What the file replaces is said, with both places.
    let o = p.check(more);
    assert!(o.status.success(), "{}", text(&o));
    has(
        &text(&o),
        &["coefficients.f: checked.toml:4 replaces base.toml:12"],
    );

    // The whole document, which means the same.
    let all = p.cli(&["check", "--expanded", "checked.toml"]);
    has(
        &all,
        &[
            "[[bc]]  # base.toml:17\nfield = \"u\"\non = \"left\"\n",
            "f = 0  # checked.toml:4\n",
            "[[bc]]  # checked.toml:5\nfield = \"u\"\non = \"right\"\n",
        ],
    );
    assert!(!all.contains("include"), "{all}");
    let r = p.run("whole", &all);
    assert_eq!(scalar(&r, "u[1]"), 1.0);

    // A mistake in an entry is shown where that entry is written.
    let o = p.check(&with(more, "field = \"u\"", "field = \"w\""));
    has(
        &text(&o),
        &["checked.toml:6:9", "w is not an unknown field"],
    );
    file(
        &p,
        "base.toml",
        &with(SQUARE, "field = \"u\"", "field = \"w\""),
    );
    let o = p.check(more);
    has(
        &text(&o),
        &[
            "base.toml:18:9",
            "w is not an unknown field",
            "base.toml is included by checked.toml:2",
        ],
    );
}

#[test]
fn a_file_included_twice_counts_once() {
    let p = Project::new();
    file(&p, "base.toml", SQUARE);
    file(
        &p,
        "a.toml",
        "include = [\"base.toml\"]\n[coefficients]\na = 1\n",
    );
    file(
        &p,
        "b.toml",
        "include = [\"base.toml\"]\n[coefficients]\nb = 1\n",
    );
    let top = "schema = \"fem.problem/1.0\"\ninclude = [\"a.toml\", \"b.toml\"]\n";
    said(&p, "twice", top);
    // Two files that say different things need a word of the first one.
    file(
        &p,
        "b.toml",
        "include = [\"base.toml\"]\n[coefficients]\na = 2\n",
    );
    wrong(
        &p,
        top,
        &["`coefficients.a` is set by both a.toml:3 and b.toml:3"],
    );
}

#[test]
fn two_conditions_on_one_side_are_refused() {
    let p = Project::new();
    let second = "[[bc]]\nfield = \"u\"\non = [\"top\", \"left\"]\nvalue = 5\n";
    wrong(
        &p,
        &format!("{SQUARE}{second}"),
        &[
            "error[space.constraint_conflict]",
            "u has a condition on left already, in the [[bc]] at checked.toml:17",
            "checked.toml:21",
        ],
    );
    // Across files too.
    file(&p, "base.toml", SQUARE);
    let top = format!("schema = \"fem.problem/1.0\"\ninclude = [\"base.toml\"]\n{second}");
    wrong(
        &p,
        &top,
        &["in the [[bc]] at base.toml:17", "checked.toml:3"],
    );
    // One component each is fine.
    let one = |c: u8| {
        format!("[[bc]]\nfield = \"u\"\non = \"left\"\nvalue = 0\nparams = {{ component = {c} }}\n")
    };
    said(&p, "each", &format!("{VECTOR}{}{}", one(0), one(1)));
    wrong(
        &p,
        &format!("{VECTOR}{}{}", one(1), one(1)),
        &["component 1 of u has a condition on left already"],
    );
}

#[test]
fn a_corner_with_two_values_warns() {
    let p = Project::new();
    let top = "[[bc]]\nfield = \"u\"\non = \"top\"\nvalue = 1\n";
    let corner = probe("[[0.0, 1.0]]");
    let s = said(&p, "corner", &format!("{SQUARE}{top}{corner}"));
    has(
        &s,
        &[
            "warning[bc.shared]",
            "two conditions meet at (0, 1): u is 0 there in the [[bc]] on left (corner.toml:17), \
             and 1 in the [[bc]] on top (corner.toml:21)",
            "the first one counts",
        ],
    );
    // Equal values say nothing.
    let same = with(top, "value = 1", "value = { expr = \"x\" }");
    let s = said(&p, "same", &format!("{SQUARE}{same}"));
    assert!(!s.contains("bc.shared"), "{s}");
}

#[test]
fn a_value_with_t_needs_time_steps() {
    let p = Project::new();
    let load = with(SQUARE, "f = 1", "f = { expr = \"t\" }");
    let no_time = "changes with t, but the problem has no [time]";
    wrong(
        &p,
        &load,
        &[&format!("this coefficient {no_time}"), "checked.toml:12"],
    );
    wrong(
        &p,
        &with(SQUARE, "value = 0", "value = { expr = \"y*t\" }"),
        &[&format!("this boundary value {no_time}")],
    );
    wrong(
        &p,
        &with(SQUARE, "f*v*dx'", "t*f*v*dx'"),
        &[&format!("this weak form {no_time}")],
    );
    wrong(
        &p,
        &format!("{load}[time]\nend = 1\n"),
        &["[time] has end but not dt0"],
    );
    wrong(
        &p,
        &format!("{load}[time]\ndt0 = 1\n"),
        &["[time] has dt0 but not end"],
    );
    said(&p, "steps", &format!("{load}[time]\nend = 1\ndt0 = 0.5\n"));
}

#[test]
fn components_are_said_once() {
    let p = Project::new();
    let two = with(VECTOR, "[coefficients]", "components = 3\n[coefficients]");
    wrong(&p, &two, &["u has 3 components here and 2 in its space"]);
    said(
        &p,
        "same",
        &with(VECTOR, "[coefficients]", "components = 2\n[coefficients]"),
    );
}

#[test]
fn max_says_which_number_of_a_vector() {
    let p = Project::new();
    let entry = |q: &str, v: f64| format!("\"{q}\" = {{ value = {v}, atol = 1e-9 }}\n");
    for q in ["max.u", "max"] {
        wrong(
            &p,
            &format!("{VECTOR}[expect]\n{}", entry(q, 0.0)),
            &["u is a vector", "max.u[0]", "max.abs.u"],
        );
    }
    let all = [
        ("max.u[0]", 3.0),
        ("max.u[1]", 0.0),
        ("min.u[1]", -4.0),
        ("max.abs.u", 5.0),
        ("max[0]", 3.0),
    ];
    let all: String = all.iter().map(|(q, v)| entry(q, *v)).collect();
    said(&p, "parts", &format!("{VECTOR}[expect]\n{all}"));
    wrong(
        &p,
        &format!("{VECTOR}[expect]\n{}", entry("max.u[2]", 0.0)),
        &["u has 2 components, [0] to [1]"],
    );
    wrong(
        &p,
        &format!("{SQUARE}[expect]\n{}", entry("max.u[0]", 0.0)),
        &["u is a scalar: write max.u"],
    );
}

/// `du/dt = 1` with `u = 0` at the start, in time units of any size.
fn ramp(start: &str, end: &str, dt0: &str) -> String {
    let time = format!("[time]\nstart = {start}\nend = {end}\ndt0 = {dt0}\n");
    let form = with(
        SQUARE,
        "inner(grad(u), grad(v))*dx = f*v*dx",
        "dt(u)*v*dx = f*v*dx",
    );
    let form = with(
        &form,
        "[[bc]]\nfield = \"u\"\non = \"left\"\nvalue = 0\n",
        "",
    );
    let integrator = "[time_integrator]\nuse = \"fem.ref.bdf@^1\"\nparams = { order = 1 }\n[initial.u]\nvalue = 0\n";
    format!("{form}{time}{integrator}")
}

#[test]
fn a_very_short_run_makes_all_its_steps() {
    let p = Project::new();
    let r = p.run("short", &ramp("0", "1e-12", "1e-13"));
    assert_eq!(r["steps"], 10, "{r:#}");
    // Late times are rounded; the steps still end on the end.
    let r = p.run("late", &ramp("1e6", "1000000.001", "1e-4"));
    assert_eq!(r["steps"], 10, "{r:#}");
    wrong(
        &p,
        &ramp("1e6", "1000000.0000000001", "1e-4"),
        &["the problem would make no step", "count the time from 0"],
    );
    wrong(
        &p,
        &ramp("0", "1", "1e-13"),
        &["dt0 = 0.0000000000001 is too small", "one and the same"],
    );
}

#[test]
fn small_values_at_the_start_are_compared_too() {
    let p = Project::new();
    let of = |initial: &str, bc: &str| {
        let t = ramp("0", "1", "0.5");
        let t = with(
            &t,
            "[initial.u]\nvalue = 0",
            &format!("[initial.u]\nvalue = {initial}"),
        );
        format!("{t}[[bc]]\nfield = \"u\"\non = \"left\"\nvalue = {bc}\n")
    };
    let at = |x: &str| format!("{{ expr = \"{x}\" }}");
    wrong(&p, &of("5e-10", "-3e-10"), &["but [initial] says"]);
    let s = p.refused("nano", &of(&at("1e-9*(1 + x)"), &at("2e-9*(1 + y)")));
    has(&s, &["does not match the boundary value"]);
    // Rounding is no difference: sin(pi) is 1e-16.
    let t = with(
        &of(&at("sin(pi*x)"), "0"),
        "on = \"left\"",
        "on = \"right\"",
    );
    said(&p, "round", &t);
}

/// A plate 2 wide and 1 high, two squares of two triangles each on the
/// surfaces 1 and 2, with the sides `left` and `right` in the groups given
/// for them, at the height `z`.
fn plate(left: i32, right: i32, second: bool, z: f64) -> String {
    let two = if second { "1 3" } else { "0" };
    let cells = match second {
        true => "2 2 2 2\n5 2 3 6\n6 2 6 5\n",
        false => "",
    };
    let (blocks, n) = if second { (4, 6) } else { (3, 4) };
    format!(
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n\
         $PhysicalNames\n3\n1 1 \"left\"\n1 2 \"right\"\n2 3 \"plate\"\n$EndPhysicalNames\n\
         $Entities\n0 2 2 0\n1 0 0 {z} 0 1 {z} 1 {left} 0\n2 2 0 {z} 2 1 {z} 1 {right} 0\n\
         1 0 0 {z} 1 1 {z} 1 3 0\n2 1 0 {z} 2 1 {z} {two} 0\n$EndEntities\n\
         $Nodes\n1 6 1 6\n2 1 0 6\n1\n2\n3\n4\n5\n6\n0 0 {z}\n1 0 {z}\n2 0 {z}\n0 1 {z}\n1 1 {z}\n2 1 {z}\n$EndNodes\n\
         $Elements\n{blocks} {n} 1 {n}\n1 1 1 1\n1 1 4\n1 2 1 1\n2 3 6\n2 1 2 2\n3 1 2 5\n4 1 5 4\n{cells}$EndElements\n"
    )
}

/// The problem of [`SQUARE`] on a mesh file.
fn on_file(name: &str) -> String {
    let p = with(
        SQUARE,
        "shape = \"square\"",
        &format!("files = [\"{name}\"]"),
    );
    with(
        &p,
        "use = \"fem.ref.box_mesher@^1\"\nparams = { cells = 2 }",
        "use = \"fem.ref.gmsh@^1\"",
    )
}

#[test]
fn a_line_for_each_tag() {
    let p = Project::new();
    let flux = with(SQUARE, "f*v*dx'", "f*v*dx + f*v*ds(\"right\")'");
    let o = p.check(&flux);
    has(
        &text(&o),
        &["left: 2 facets, length 1\n", "right: 2 facets, length 1\n"],
    );
    let s = said(&p, "tags", &flux);
    has(
        &s,
        &["left: 2 facets, length 1\n", "right: 2 facets, length 1\n"],
    );
    assert!(!s.contains("top:"), "{s}");

    file(&p, "plate.msh", &plate(1, 2, true, 0.0));
    let t = with(
        &on_file("plate.msh"),
        "f*v*dx'",
        "f*v*dx(\"plate\") + f*v*ds(\"right\")'",
    );
    let s = text(&p.check(&t));
    has(&s, &["plate: 4 cells\n", "left: 1 facet, length 1\n"]);
    let s = said(&p, "file", &t);
    has(
        &s,
        &["plate: 4 cells, area 2\n", "left: 1 facet, length 1\n"],
    );
}

#[test]
fn a_name_means_all_its_groups() {
    let p = Project::new();
    let one = with(&plate(1, 2, true, 0.0), "\"right\"", "\"left\"");
    file(&p, "two.msh", &one);
    let r = p.run(
        "both",
        &format!(
            "{}{}",
            on_file("two.msh"),
            probe("[[0.0, 0.5], [2.0, 0.5]]")
        ),
    );
    let ends = [scalar(&r, "u[0]"), scalar(&r, "u[1]")];
    assert!(ends.iter().all(|u| u.abs() < 1e-12), "{ends:?}");
    let s = text(&p.check(&on_file("two.msh")));
    has(&s, &["left: 2 facets, length 2\n"]);
}

#[test]
fn a_reversed_curve_keeps_its_group() {
    let p = Project::new();
    file(&p, "back.msh", &plate(-1, 2, true, 0.0));
    said(&p, "back", &on_file("back.msh"));
}

#[test]
fn a_mesh_of_cells_that_repeat_is_refused() {
    let p = Project::new();
    let m = plate(1, 2, true, 0.0);
    let m = with(&m, "\n4 6 1 6\n", "\n4 7 1 7\n");
    let m = with(&m, "2 2 2 2\n", "2 2 2 3\n7 5 1 2\n");
    file(&p, "twice.msh", &m);
    let s = p.refused("twice", &on_file("twice.msh"));
    has(&s, &["mesh.repeated_cell", "cell 2 is cell 0 once more"]);
    // A mistake in the user's file, not in the kernel (I19).
    let o = p.fem("twice", &on_file("twice.msh"), &[]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    // Three cells at one side.
    let m = with(&m, "7 5 1 2\n", "7 1 2 6\n");
    file(&p, "three.msh", &m);
    let s = p.refused("three", &on_file("three.msh"));
    has(&s, &["mesh.shared_facet", "at most two cells can"]);
}

#[test]
fn a_part_that_gmsh_left_out_is_named() {
    let p = Project::new();
    file(&p, "half.msh", &plate(1, 2, false, 0.0));
    let mut m = plate(1, 2, false, 0.0);
    // The right side belongs to the half that is not there.
    m = with(&m, "3 4 1 4\n", "2 3 1 3\n");
    m = with(&m, "1 2 1 1\n2 3 6\n", "");
    file(&p, "half.msh", &m);
    let s = said(&p, "half", &on_file("half.msh"));
    has(
        &s,
        &[
            "module: fem.ref.gmsh",
            "surface 2 is in no physical group and has no cells",
        ],
    );
}

#[test]
fn a_flat_mesh_is_a_mesh_in_the_plane() {
    let p = Project::new();
    file(&p, "zero.msh", &plate(1, 2, true, 1e-17));
    let points = probe("[[2.0, 0.5]]");
    let s = said(&p, "zero", &format!("{}{points}", on_file("zero.msh")));
    assert!(!s.contains("all points have"), "{s}");
    file(&p, "high.msh", &plate(1, 2, true, 1.0));
    let s = said(&p, "high", &on_file("high.msh"));
    has(&s, &["module: fem.ref.gmsh", "all points have z = 1"]);
}

#[test]
fn the_quadrature_degree_is_said_and_can_be_set() {
    let p = Project::new();
    let of = |t: &str| text(&p.check(t));
    has(&of(SQUARE), &["quadrature of dx for u: degree 2\n"]);
    let load = with(SQUARE, "f = 1", "f = { expr = \"exp(x)\" }");
    has(&of(&load), &["quadrature of dx for u: degree 3\n"]);
    // `x` in the form counts like the same factor as a coefficient.
    let e = with(SQUARE, "f = 1", "f = 1\ne = [1, 0]");
    let inside = with(&e, "f*v*dx'", "exp(3*dot(x, e))*v*dx'");
    let beside = with(SQUARE, "f = 1", "f = { expr = \"exp(3*x)\" }");
    let at = probe("[[1.0, 0.5]]");
    let u = |name: &str, t: &str| scalar(&p.run(name, &format!("{t}{at}")), "u[0]");
    let (a, b) = (u("inside", &inside), u("beside", &beside));
    assert!((a - b).abs() < 1e-12 * b, "{a} {b}");
    let set = with(
        &beside,
        "[equations]",
        "[equations]\nquadrature_degree = 12",
    );
    has(&of(&set), &["quadrature of dx for u: degree 12\n"]);
    let c = u("set", &set);
    assert!((c - b).abs() > 1e-6 * b, "{c} {b}");
}

/// An HDF5 file with one dataset.
fn numbers(p: &Project, name: &str, values: &[f64]) {
    let f = hdf5::File::create(p.path().join(name)).unwrap();
    let d = f.new_dataset::<f64>().shape(values.len()).create("a");
    d.unwrap().write_raw(values).unwrap();
}

#[test]
fn the_rows_of_a_file_say_what_they_belong_to() {
    let p = Project::new();
    let from = |more: &str| {
        let c = format!("f = {{ file = \"a.h5\", dataset = \"a\", units = \"1\"{more} }}");
        let form = with(SQUARE, "inner(grad(u), grad(v))*dx", "u*v*dx");
        let form = with(
            &form,
            "[[bc]]\nfield = \"u\"\non = \"left\"\nvalue = 0\n",
            "",
        );
        with(&form, "f = 1", &c) + &probe("[[0.0, 0.0], [1.0, 1.0]]")
    };
    numbers(&p, "a.h5", &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0]);
    let r = p.run("nodes", &from(""));
    assert!((scalar(&r, "u[1]") - 5.0).abs() < 1e-9);
    let log = std::fs::read_to_string(p.path().join("runs/nodes/log.jsonl")).unwrap();
    has(&log, &["9 rows, read as one for each node of the mesh"]);
    let r = p.run("named", &from(", location = \"node\""));
    assert!((scalar(&r, "u[1]") - 5.0).abs() < 1e-9);
    // Nine rows are not the four cells.
    let o = p.fem("cells", &from(", location = \"cell\""), &[]);
    assert!(!o.status.success());
    has(&text(&o), &["9 rows, but the mesh has 9 nodes and 4 cells"]);
    // Values per dof are not guessed.
    let fine = |more| with(&from(more), "degree = 1", "degree = 2");
    numbers(&p, "a.h5", &[2.0; 25]);
    let o = p.fem("dofs", &fine(""), &[]);
    assert!(!o.status.success());
    has(&text(&o), &["location = \"dof\""]);
    let r = p.run("dof", &fine(", location = \"dof\""));
    assert!((scalar(&r, "u[0]") - 2.0).abs() < 1e-9);
}

#[test]
fn a_file_with_as_many_nodes_as_cells_asks() {
    let p = Project::new();
    // A square with two points inside: six nodes and six triangles.
    let msh = "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n\
        $PhysicalNames\n2\n1 1 \"left\"\n2 3 \"plate\"\n$EndPhysicalNames\n\
        $Entities\n0 1 1 0\n1 0 0 0 0 1 0 1 1 0\n1 0 0 0 1 1 0 1 3 0\n$EndEntities\n\
        $Nodes\n1 6 1 6\n2 1 0 6\n1\n2\n3\n4\n5\n6\n\
        0 0 0\n1 0 0\n1 1 0\n0 1 0\n0.3 0.5 0\n0.7 0.5 0\n$EndNodes\n\
        $Elements\n2 7 1 7\n1 1 1 1\n1 1 4\n\
        2 1 2 6\n2 1 5 4\n3 1 2 5\n4 2 6 5\n5 2 3 6\n6 3 4 6\n7 4 5 6\n$EndElements\n";
    file(&p, "a.msh", msh);
    numbers(&p, "a.h5", &[1.0; 6]);
    let form = with(
        &on_file("a.msh"),
        "f = 1",
        "f = { file = \"a.h5\", dataset = \"a\", units = \"1\" }",
    );
    let o = p.fem("asks", &form, &[]);
    assert!(!o.status.success());
    has(
        &text(&o),
        &[
            "as many nodes as cells",
            "location = \"node\" or location = \"cell\"",
        ],
    );
    said(
        &p,
        "says",
        &with(
            &form,
            "units = \"1\" }",
            "units = \"1\", location = \"cell\" }",
        ),
    );
}

#[test]
fn what_the_picture_leaves_out_is_said() {
    let p = Project::new();
    let fine = with(SQUARE, "degree = 1", "degree = 3");
    let s = said(&p, "fine", &fine);
    has(&s, &["the ParaView file shows u at the mesh nodes only"]);
    let s = said(&p, "same", SQUARE);
    assert!(!s.contains("mesh nodes only"), "{s}");
}

#[test]
fn the_probe_warns_on_the_side_of_a_broken_field() {
    let p = Project::new();
    let dg = with(
        SQUARE,
        "degree = 1",
        "degree = 1, element = \"fem.ref.lagrange_dg@^1\"",
    );
    let dg = with(&dg, "inner(grad(u), grad(v))*dx", "u*v*dx");
    let dg = with(&dg, "[[bc]]\nfield = \"u\"\non = \"left\"\nvalue = 0\n", "");
    let s = said(&p, "side", &format!("{dg}{}", probe("[[0.5, 0.25]]")));
    has(
        &s,
        &[
            "points[0] is on the side of the cells 0 and 1",
            "u may have a value in each",
        ],
    );
    let s = said(&p, "inside", &format!("{dg}{}", probe("[[0.3, 0.25]]")));
    assert!(!s.contains("on the side"), "{s}");
    let s = said(&p, "whole", &format!("{SQUARE}{}", probe("[[0.5, 0.25]]")));
    assert!(!s.contains("on the side"), "{s}");
}

#[test]
fn a_short_run_that_blows_up_warns() {
    let p = Project::new();
    let e7 = support::project::example("E07_elastic_wave/central_difference.toml");
    let e7 = &e7[..e7.find("[expect").unwrap()];
    let dt0 = e7.lines().find(|l| l.starts_with("dt0")).unwrap();
    let s = said(&p, "short", &with(e7, dt0, "dt0 = 0.06"));
    has(
        &s,
        &[
            "step.suspect",
            "the solution seems to blow up",
            "take dt0 below about",
        ],
    );
    let s = said(&p, "good", e7);
    assert!(!s.contains("step.suspect"), "{s}");
}

#[test]
fn a_loose_solver_is_named_and_refused_when_strict() {
    let p = Project::new();
    let loose = with(
        SQUARE,
        "use = \"fem.ref.direct@^1\"",
        "use = \"fem.ref.cg_amg@^1\"\nparams = { rtol = 0.1 }",
    );
    let loose = with(&loose, "cells = 2", "cells = 16");
    let s = said(&p, "loose", &loose);
    has(&s, &["linalg.loose", "with rtol = 0.1"]);
    let o = p.fem("strict", &loose, &["--validate", "strict"]);
    assert!(!o.status.success(), "{}", text(&o));
    has(&text(&o), &["residual"]);
    let s = said(&p, "tight", &with(&loose, "rtol = 0.1", "rtol = 1e-8"));
    assert!(!s.contains("linalg.loose"), "{s}");
}

/// A field that falls from 1, held at 1 on the left.
fn cooling(integrator: &str) -> String {
    let t = with(
        SQUARE,
        "inner(grad(u), grad(v))*dx = f*v*dx",
        "dt(u)*v*dx + inner(grad(u), grad(v))*dx = f*v*dx",
    );
    let t = with(&t, "value = 0", "value = 1");
    format!(
        "{t}[initial.u]\nvalue = 1\n[time]\nend = 0.1\ndt0 = 0.02\n[time_integrator]\n{integrator}"
    )
}

/// A wave on the square, with `params` of `fem.ref.newmark`.
fn wave(cell: &str, degree: u8, params: &str) -> String {
    let t = with(
        SQUARE,
        "inner(grad(u), grad(v))*dx = f*v*dx",
        "dt2(u)*v*dx + inner(grad(u), grad(v))*dx = 0",
    );
    let t = with(&t, "cells = 2", &format!("cells = 2, cell = \"{cell}\""));
    let t = with(&t, "degree = 1", &format!("degree = {degree}"));
    let t = with(&t, "[coefficients]\nf = 1\n", "");
    format!(
        "{t}[initial.u]\nvalue = {{ expr = \"x*(2 - x)\" }}\nrate = 0\n[time]\nend = 0.02\ndt0 = 0.01\n\
         [time_integrator]\nuse = \"fem.ref.newmark@^1\"\nparams = {{ {params} }}\n"
    )
}

const BDF: &str = "use = \"fem.ref.bdf@^1\"\n";

#[test]
fn a_run_says_its_method_and_steps() {
    let p = Project::new();
    let s = said(&p, "bdf", &cooling(BDF));
    has(&s, &["time: BDF2, dt = 0.02, 5 steps"]);
    let one = format!("{BDF}params = {{ order = 1 }}\n");
    let s = said(&p, "euler", &cooling(&one));
    has(&s, &["time: backward Euler, dt = 0.02, 5 steps"]);
    has(
        &p.cli(&["report", "runs/euler"]),
        &["backward Euler, dt = 0.02, 5 steps"],
    );
    let s = said(
        &p,
        "cd",
        &wave("quad", 1, "method = \"central_difference\""),
    );
    has(&s, &["time: central differences, dt = 0.01, 2 steps"]);
    let s = said(&p, "nm", &wave("quad", 1, "beta = 0.25"));
    has(&s, &["time: Newmark, average acceleration, dt = 0.01"]);
}

#[test]
fn an_adaptive_run_needs_the_error_that_is_always_allowed() {
    let p = Project::new();
    let t = cooling(&format!("{BDF}params = {{ adaptive = true }}\n"));
    wrong(&p, &t, &["`atol` is missing", "such as atol = 1e-3"]);
    let t = with(&t, "adaptive = true", "adaptive = true, atol = 1e-3");
    has(&said(&p, "good", &t), &["BDF2, adaptive"]);
}

/// The output is that of a step, so it has the time and number of the step.
#[test]
fn an_output_of_the_nearest_step_has_its_time() {
    let p = Project::new();
    let grid = format!("{BDF}params = {{ output = \"grid\" }}\n");
    let t = cooling(&grid);
    let t = format!("{t}[output]\ntimes = {{ at = [0.05, 0.1] }}\n");
    said(&p, "near", &t);
    let read = |name: &str| -> Vec<(f64, u64, Option<f64>)> {
        let f = p.path().join("runs").join(name).join("run.json");
        let r: Value = serde_json::from_slice(&std::fs::read(f).unwrap()).unwrap();
        let all = r["outputs"].as_array().unwrap().iter();
        all.map(|o| {
            let step = o["step"].as_u64().unwrap();
            (o["t"].as_f64().unwrap(), step, o["t_requested"].as_f64())
        })
        .collect()
    };
    let near = read("near");
    let (t1, step, asked) = near[1];
    assert!((t1 - 0.02 * step as f64).abs() < 1e-12, "{near:?}");
    assert_eq!(
        (step == 2 || step == 3, asked),
        (true, Some(0.05)),
        "{near:?}"
    );
    assert_eq!(near.last().unwrap().2, None);
    // An output at every step that also comes at the end is there once.
    let t = cooling(&grid);
    let t = format!("{t}[output]\ntimes = {{ every_steps = 5 }}\n");
    said(&p, "every", &t);
    let steps: Vec<u64> = read("every").iter().map(|o| o.1).collect();
    assert_eq!(steps, [0, 5]);
}

#[test]
fn newmark_refuses_what_is_never_stable() {
    let p = Project::new();
    wrong(&p, &wave("quad", 1, "gamma = 0.4"), &["the least is 0.5"]);
    let s = said(&p, "low", &wave("quad", 1, "beta = 0.1"));
    has(&s, &["stable only below a certain step"]);
    let s = said(&p, "linear", &wave("quad", 1, "beta = 0.25"));
    assert!(!s.contains("warning["), "{s}");
}

/// The lumped mass is as exact as the elements only on some of them.
#[test]
fn a_lumped_mass_that_costs_the_order_warns() {
    let p = Project::new();
    let cd = |lumping: &str| format!("method = \"central_difference\", lumping = \"{lumping}\"");
    let words = "the lumped mass limits the order to about 2";
    for (name, cell, degree, warns) in [
        ("q1", "quad", 1, false),
        ("q2", "quad", 2, false),
        ("q3", "quad", 3, true),
        ("t1", "tri", 1, false),
        ("t2", "tri", 2, true),
    ] {
        let t = with(&wave(cell, degree, &cd("hrz")), "dt0 = 0.01", "dt0 = 0.002");
        let s = said(&p, name, &t);
        assert_eq!(s.contains(words), warns, "{name}:\n{s}");
    }
}

/// Every spelling that a manifest offers is one the kernel's service takes:
/// `row_sum` was not.
#[test]
fn every_value_of_a_choice_runs() {
    let p = Project::new();
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../modules");
    let mut seen = 0;
    for (module, base) in [
        (
            "newmark",
            wave("quad", 1, "method = \"central_difference\""),
        ),
        ("bdf", cooling(&format!("{BDF}params = {{ order = 2 }}\n"))),
    ] {
        let m = std::fs::read_to_string(format!("{root}/{module}/fem-module.toml")).unwrap();
        let m: Value = serde_json::to_value(m.parse::<toml::Table>().unwrap()).unwrap();
        for (name, s) in m["parameters"]["properties"].as_object().unwrap() {
            for v in s["enum"].as_array().into_iter().flatten() {
                let at = base.rfind(" }\n").unwrap();
                let given = base[..at].rfind('{').unwrap();
                let mut params = base[given + 1..at].trim().to_string();
                match params.split_once(" = ").filter(|(k, _)| k == name) {
                    Some(_) => params = format!("{name} = {v}"),
                    None => params = format!("{params}, {name} = {v}"),
                }
                let t = format!("{}{{ {params} }}\n", &base[..given]);
                said(&p, &format!("{module}_{name}_{seen}"), &t);
                seen += 1;
            }
        }
    }
    assert!(seen >= 6, "{seen}");
}

/// Eight triangles around the origin, whose rim is an octagon.
fn octagon() -> String {
    let mut nodes = "0 0 0\n".to_string();
    let (mut rim, mut cells) = (String::new(), String::new());
    for i in 0..8 {
        let a = f64::from(i) * std::f64::consts::FRAC_PI_4;
        let (b, c) = (i + 2, (i + 1) % 8 + 2);
        nodes += &format!("{} {} 0\n", a.cos(), a.sin());
        rim += &format!("{} {b} {c}\n", i + 1);
        cells += &format!("{} 1 {b} {c}\n", i + 9);
    }
    let ids: String = (1..=9).map(|i| format!("{i}\n")).collect();
    format!(
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n\
         $PhysicalNames\n2\n1 1 \"rim\"\n2 2 \"disc\"\n$EndPhysicalNames\n\
         $Entities\n0 1 1 0\n1 -1 -1 0 1 1 0 1 1 0\n1 -1 -1 0 1 1 0 1 2 1 1\n$EndEntities\n\
         $Nodes\n1 9 1 9\n2 1 0 9\n{ids}{nodes}$EndNodes\n\
         $Elements\n2 16 1 16\n1 1 1 8\n{rim}2 1 2 8\n{cells}$EndElements\n"
    )
}

/// Refining an octagon gives an octagon, and with `sphere` the disc.
#[test]
fn a_finer_disc_is_rounder_when_asked() {
    let p = Project::new();
    file(&p, "disc.msh", &octagon());
    let base = with(SQUARE, "shape = \"square\"", "files = [\"disc.msh\"]");
    let base = with(
        &base,
        "fem.ref.box_mesher@^1\"\nparams = { cells = 2 }",
        "fem.ref.gmsh@^1\"",
    );
    let base = with(&base, "\"left\"", "\"rim\"");
    let study = |sphere: &str, rate: f64| {
        format!(
            "{base}[[mesh_transform]]\nuse = \"fem.ref.refine@^1\"\nparams = {{ levels = 1{sphere} }}\n\
             [expect.exact]\nu = {{ expr = \"(1 - x^2 - y^2)/4\" }}\n[expect.convergence]\n\
             quantity = \"error.l2\"\nvary = \"mesh.refine\"\nlevels = 4\nrate = {{ value = {rate}, tol = 0.2 }}\n"
        )
    };
    said(
        &p,
        "round",
        &study(", sphere = { tag = \"rim\", radius = 1 }", 2.0),
    );
    said(&p, "octagon", &study("", 0.1));
    let s = p.refused(
        "tag",
        &study(", sphere = { tag = \"hole\", radius = 1 }", 2.0),
    );
    has(&s, &["no facet has the tag \"hole\"", "there are: rim"]);
    // Splitting some cells only, too.
    let t = format!(
        "{base}[[postprocessor]]\nuse = \"fem.ref.zz@^1\"\n[adapt]\nlevels = 5\n[adapt.refine]\n\
         use = \"fem.ref.refine@^1\"\nparams = {{ sphere = {{ tag = \"rim\", radius = 1 }} }}\n\
         [expect.exact]\nu = {{ expr = \"(1 - x^2 - y^2)/4\" }}\n[expect]\n\
         \"error.l2\" = {{ value = 0, atol = 0.01 }}\n"
    );
    let s = said(&p, "adapt", &t);
    assert!(!s.contains("warning["), "{s}");
    // Points that go farther than that lose the solution, not the run.
    let t = with(&t, "radius = 1 ", "radius = 1.6 ");
    let t = &t[..t.find("[expect.exact]").unwrap()];
    has(
        &said(&p, "far", t),
        &[
            "adapt.first_guess",
            "starts from the initial values",
            "in none of the old cells",
        ],
    );
}

/// A beam that bends: nearly all of the gradient is rotation, and the
/// estimate said 3.5 % where the strain was wrong by more than itself.
#[test]
fn the_estimate_of_a_solid_can_be_that_of_the_strain() {
    let p = Project::new();
    let bend = |params: &str| {
        let t = with(
            VECTOR,
            "dot(u, v)*dx = a*dot(g, v)*dx",
            "inner(sym(grad(u)), sym(grad(v)))*dx = 0*div(v)*dx",
        );
        let t = with(
            &t,
            "shape = \"square\"",
            "shape = \"rectangle\"\nsize = [20, 1]\norigin = [0, -0.5]",
        );
        let t = with(&t, "cells = 2", "cells = [10, 1]");
        let t = with(
            &t,
            "[coefficients]\na = { expr = \"x\" }\ng = [3, -4]\n",
            "",
        );
        format!(
            "{t}[[bc]]\nfield = \"u\"\non = [\"left\", \"right\"]\nvalue = {{ expr = [\"0.01*x*y\", \"-0.005*x^2\"] }}\n\
             [[postprocessor]]\nuse = \"fem.ref.zz@^1\"\n{params}"
        )
    };
    let estimate = |name: &str, params: &str, warns: bool| {
        let s = said(&p, name, &bend(params));
        assert_eq!(s.contains("rotation counts too"), warns, "{name}:\n{s}");
        let line = s.lines().find(|l| l.starts_with("zz.error_u = ")).unwrap();
        let v = line["zz.error_u = ".len()..].split(' ').next().unwrap();
        v.parse::<f64>().unwrap()
    };
    let whole = estimate("whole", "", true);
    assert!((whole - 0.035).abs() < 0.001, "{whole}");
    assert_eq!(
        estimate("meant", "params = { of = \"gradient\" }\n", false),
        whole
    );
    let strain = estimate("strain", "params = { of = \"sym_gradient\" }\n", false);
    assert!(strain > 0.5, "{strain}");
    let t = format!(
        "{SQUARE}[[postprocessor]]\nuse = \"fem.ref.zz@^1\"\nparams = {{ of = \"sym_gradient\" }}\n"
    );
    has(
        &p.refused("scalar", &t),
        &["as many components as the space has dimensions"],
    );
}

/// Far from the origin a point was in no cell, and the solution on the mesh
/// before was lost: three times as many solves.
#[test]
fn a_mesh_far_from_the_origin_adapts_like_one_at_it() {
    let p = Project::new();
    let solves = |name: &str, at: &str| {
        let t = with(
            SQUARE,
            "shape = \"square\"",
            &format!("shape = \"square\"\norigin = [{at}, {at}]"),
        );
        let t = with(&t, "cells = 2", "cells = 30");
        let t = with(
            &t,
            "inner(grad(u), grad(v))*dx = f*v*dx",
            "(1 + u*u)*inner(grad(u), grad(v))*dx + 100*u*u*u*v*dx = 500*v*dx",
        );
        let t = with(&t, "[coefficients]\nf = 1\n", "");
        let t = format!("{t}[[postprocessor]]\nuse = \"fem.ref.zz@^1\"\n[adapt]\nlevels = 3\n");
        let s = said(&p, name, &t);
        assert!(!s.contains("warning["), "{s}");
        let at = s.find(" solves,").unwrap();
        s[..at].rsplit(' ').next().unwrap().parse::<u32>().unwrap()
    };
    assert_eq!(solves("near", "0"), solves("far", "1000.1"));
}

/// `check = "warn"` said the first term that does not match and no other
/// (review 09, item 9).
#[test]
fn every_term_with_a_wrong_unit_is_named() {
    let p = Project::new();
    let t = r#"schema = "fem.problem/1.0"
[units]
check = "warn"
[geometry]
shape = "rectangle"
size = ["1 m", "1 m"]
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 2 }
[fields.T]
space = { degree = 1 }
units = "K"
[coefficients]
k = "3 W*m^-1*K^-1"
f = "10 W*m^-2"
g = "5 s"
h = "2 Pa"
[equations]
define = ["odd = k + g"]
weak_form = '''
k*inner(grad(T), grad(v))*dx = f*v*dx + g*v*ds("right") + h*v*ds("top")
  + (T + g)*v*dx + odd*v*dx'''
[[bc]]
field = "T"
on = "left"
value = "300 K"
[linalg.default]
use = "fem.ref.direct@^1"
"#;
    let s = said(&p, "warn", t);
    assert_eq!(s.matches("warning[units.mismatch]").count(), 5, "{s}");
    // With "error" the first one is enough.
    wrong(&p, &with(t, "check = \"warn\"\n", ""), &["1 error"]);
}

/// Heat in a square; `u` grows from 0. One output a step.
const WARMING: &str = r#"schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "square"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 4 }
[fields.u]
space = { degree = 1 }
[equations]
weak_form = 'dt(u)*v*dx + inner(grad(u), grad(v))*dx = v*dx'
[initial.u]
value = 0
[time]
end = 1
dt0 = 0.05
[time_integrator]
use = "fem.ref.bdf@^1"
[output]
times = { every = 0.05 }
[linalg.default]
use = "fem.ref.direct@^1"
[[bc]]
field = "u"
on = "left"
value = 0
"#;

const EVERY_TWO: &str = "[checkpoint]\nevery = { every_steps = 2 }\n";

fn folder(p: &Project, run: &str) -> std::path::PathBuf {
    p.path().join("runs").join(run)
}

fn json_of(p: &Project, run: &str, file: &str) -> Value {
    let f = folder(p, run).join(file);
    serde_json::from_slice(&std::fs::read(&f).unwrap()).unwrap()
}

/// Every output of `u` in a run.
fn outputs(p: &Project, run: &str) -> Vec<(String, Vec<f64>)> {
    let path = folder(p, run).join("results.h5");
    let a = fem_shm::Allocator::new(std::sync::Arc::new(fem_shm::NoopHook));
    let names = fem_pxf::hdf5::names(&path).unwrap();
    let read = |n: String| {
        let o = fem_pxf::hdf5::read_named(&path, Some(&n), &a).unwrap();
        (n, o.array("values").unwrap().to_vec().unwrap())
    };
    let own = names
        .into_iter()
        .filter(|n| n.starts_with("u_") && !n.contains("nodes"));
    own.map(read).collect()
}

/// H1: what a run had at its last checkpoint outlives a kill, and the run
/// that goes on from it has all outputs.
#[test]
fn a_killed_run_keeps_its_results_up_to_the_checkpoint() {
    let p = Project::new();
    let long = with(WARMING, "end = 1\n", "end = 5000\n");
    let long = with(&long, "every = 0.05 }", "every = 0.05 }") + EVERY_TWO;
    file(&p, "a.toml", &long);
    let mut c = p.command(&["run", "a.toml", "--dev", "--out", "a"]);
    let mut run = c.stdout(std::process::Stdio::null()).spawn().unwrap();
    let last = || fem_host::checkpoints::last_checkpoint(&folder(&p, "a"));
    let t0 = std::time::Instant::now();
    while last().is_none_or(|(_, l)| l["step"].as_u64() < Some(10)) {
        assert!(t0.elapsed().as_secs() < 60, "no checkpoint came");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    run.kill().unwrap();
    run.wait().unwrap();
    let step = last().unwrap().1["step"].as_u64().unwrap();
    let kept = outputs(&p, "a").len() as u64;
    assert!(kept > step, "{kept} outputs of {step} steps");
    // No run.json: diagnose has the command to go on.
    let said = p.cli(&["diagnose", "runs/a"]);
    has(&said, &["fem run a.toml --dev --resume runs/a"]);
    assert!(!said.contains("probably out of memory"), "{said}");

    // Not to 5000 this time: the end is free to change.
    let end = (step + 5) as f64 * 0.05;
    let short = with(&long, "end = 5000", &format!("end = {end}"));
    let said = said_by(&p, "b", &short, &["--resume", "a"]);
    has(&said, &["run ok"]);
    let (old, new) = (outputs(&p, "a"), outputs(&p, "b"));
    assert_eq!(new.len() as u64, step + 6);
    assert_eq!(old[..=step as usize], new[..=step as usize]);
    let whole = with(&short, EVERY_TWO, "");
    p.run("whole", &whole);
    let whole = outputs(&p, "whole");
    let near = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12);
    for ((n, a), (m, b)) in new.iter().zip(&whole) {
        assert_eq!(n, m);
        assert!(near(a, b), "{n}");
    }
}

fn said_by(p: &Project, name: &str, problem: &str, args: &[&str]) -> String {
    let o = p.fem(name, problem, args);
    assert!(o.status.success(), "{name}:\n{}", text(&o));
    text(&o)
}

/// Ends with an error; what it said.
fn refused(p: &Project, name: &str, problem: &str, args: &[&str]) -> (Option<i32>, String) {
    let o = p.fem(name, problem, args);
    assert!(!o.status.success(), "{name} ran:\n{}", text(&o));
    (o.status.code(), text(&o))
}

/// H4
#[test]
fn a_field_cannot_take_the_name_of_values_at_the_nodes() {
    let p = Project::new();
    let two = SQUARE.replace(
        "[coefficients]",
        "[fields.u_nodes]\nspace = { degree = 1 }\n[coefficients]",
    );
    let two = with(&two, "= f*v*dx'", "+ u_nodes*v_u_nodes*dx = f*v*dx'");
    wrong(&p, &two, &["the name u_nodes is taken", "another name"]);
}

/// H5: the size of the log and of run.json does not follow the steps.
#[test]
fn a_long_run_has_a_short_log() {
    let p = Project::new();
    let run = |name: &str, end: &str, args: &[&str]| {
        file(&p, "a.toml", &with(WARMING, "end = 1\n", end));
        let mut all = vec!["run", "a.toml", "--out", name];
        all.extend(args);
        p.cli(&all);
        let size = |f: &str| folder(&p, name).join(f).metadata().unwrap().len();
        (size("log.jsonl"), json_of(&p, name, "run.json"))
    };
    let short = run("short", "end = 5\n", &[]);
    let long = run("long", "end = 20\n", &[]);
    let all = run("all", "end = 20\n", &["--keep-intermediates", "-v"]);
    assert!(long.0 < 2 * short.0, "{} and {} bytes", long.0, short.0);
    assert!(all.0 > 20 * long.0, "{} and {} bytes", all.0, long.0);
    let calls = |r: &Value| r["calls"].as_array().unwrap().len() as u64;
    assert_eq!(calls(&long.1), 100);
    assert!(calls(&all.1) > 800);
    let left = long.1["calls_left_out"].as_u64().unwrap();
    assert_eq!(left + 100, calls(&all.1));
    let sum = |k: &str| {
        let m = long.1["module_calls"].as_array().unwrap();
        m.iter().map(|m| m[k].as_u64().unwrap()).sum::<u64>()
    };
    assert_eq!(sum("calls") + sum("services"), left + 100);
    let said = p.cli(&["report", "runs/long"]);
    has(&said, &[&format!("calls    {}", left + 100)]);
}

/// H6, H7: what may change between a run and the one that goes on from it.
#[test]
fn only_the_same_problem_goes_on() {
    let p = Project::new();
    let on_table = with(WARMING, "= v*dx'", "= g*v*dx'")
        + "[coefficients]\ng = { file = \"g.h5\", dataset = \"a\", units = \"1\" }\n"
        + EVERY_TWO;
    numbers(&p, "g.h5", &[1.0; 25]);
    let first = p.fem("a", &on_table, &[]);
    assert!(first.status.success(), "{}", text(&first));
    has(&p.cli(&["report", "runs/a"]), &["inputs   g.h5 "]);

    // Another value: refused by name, with what it was.
    let other = with(&on_table, "dt0 = 0.05", "dt0 = 0.1");
    for from in [&["--resume", "a"][..], &["--resume"]] {
        let name = format!("b{}", from.len());
        // The problem file keeps its name in this project.
        std::fs::write(p.path().join("a.toml"), &other).unwrap();
        let mut c = p.command(&["run", "a.toml", "--dev", "--out", &name]);
        let o = c.args(from).output().unwrap();
        assert_eq!(o.status.code(), Some(1), "{}", text(&o));
        has(
            &text(&o),
            &["resume.problem_changed", "time.dt0 was 0.05, is 0.1"],
        );
    }
    // A comment, the output, the checkpoints and a later end are fine.
    let free = with(&on_table, "end = 1\n", "end = 1.5\n");
    let free = with(&free, "every = 0.05 }", "every = 0.25 }");
    let free = with(&free, "every_steps = 2", "every_steps = 3") + "# more\n";
    said_by(&p, "c", &free, &["--resume", "a"]);
    let r = json_of(&p, "c", "run.json");
    let t = |o: &Value| o["t"].as_f64().unwrap();
    let ts: Vec<f64> = r["outputs"].as_array().unwrap().iter().map(t).collect();
    assert!((ts.last().unwrap() - 1.5).abs() < 1e-12);
    let after = ts.iter().filter(|t| **t > 1.0 + 1e-9).count();
    assert_eq!(after, 2, "{ts:?}");
    // An end before the checkpoint.
    let early = with(&on_table, "end = 1\n", "end = 0.5\n");
    let (_, said) = refused(&p, "d", &early, &["--resume", "a"]);
    has(
        &said,
        &[
            "time.end = 0.5 is before the last checkpoint",
            "give an end after",
        ],
    );
    // A file with other values.
    numbers(&p, "g.h5", &[2.0; 25]);
    let (code, said) = refused(&p, "e", &on_table, &["--resume", "a"]);
    assert_eq!(code, Some(1));
    has(
        &said,
        &["resume.problem_changed", "g.h5 has changed since that run"],
    );
}

/// H8: two parts of the state that are equal are one object in the
/// checkpoint.
#[test]
fn a_structure_at_rest_goes_on() {
    let p = Project::new();
    let rest = with(WARMING, "dt(u)*v*dx", "dt2(u)*v*dx");
    let rest = with(&rest, "= v*dx'", "= max(0, t - 0.5)*v*dx'");
    let rest = with(&rest, "value = 0\n[time]", "value = 0\nrate = 0\n[time]");
    let rest = with(&rest, "fem.ref.bdf@^1\"", "fem.ref.newmark@^1\"") + EVERY_TWO + "keep = 50\n";
    p.run("a", &rest);
    let cps = folder(&p, "a").join("checkpoints");
    for e in std::fs::read_dir(&cps).unwrap().flatten() {
        if e.file_name().to_string_lossy().as_ref() > "step_000004" {
            std::fs::remove_dir_all(e.path()).unwrap();
        }
    }
    said_by(&p, "b", &rest, &["--resume", "a"]);
    assert_eq!(outputs(&p, "a"), outputs(&p, "b"));
}

/// H7: a checkpoint that never comes, and the energy at the start.
#[test]
fn a_checkpoint_after_the_end_warns() {
    let p = Project::new();
    let o = p.check(&(WARMING.to_string() + "[checkpoint]\nevery = 100\n"));
    assert!(o.status.success(), "{}", text(&o));
    has(
        &text(&o),
        &[
            "checkpoint.never_due",
            "every = 100 is longer than the whole run",
            "every_steps = 100",
        ],
    );
}

const DRIFT: &str = "[expect]\n\"energy.drift\" = { value = 0, atol = 0.5 }\n\"newton.iterations\" = { value = 1, atol = 1 }\n";

#[test]
fn the_energy_is_that_of_the_very_start() {
    let p = Project::new();
    let free = with(WARMING, "dt(u)*v*dx", "dt2(u)*v*dx");
    let free = with(&free, "= v*dx'", "= 0'");
    let free = with(&free, "fem.ref.bdf@^1\"", "fem.ref.newmark@^1\"") + EVERY_TWO;
    let drift = &DRIFT[..DRIFT.find("\"newton").unwrap()];
    // At rest there is no energy to compare with.
    let still = with(&free, "value = 0\n[time]", "value = 0\nrate = 0\n[time]") + drift;
    let (code, said) = refused(&p, "still", &still, &[]);
    assert_eq!(code, Some(1), "{said}");
    has(
        &said,
        &["the energy at the start is 0", "without load or damping"],
    );
    // A damped scheme: its loss counts from the first start.
    let lossy = with(
        &free,
        "newmark@^1\"",
        "newmark@^1\"\nparams = { gamma = 0.9 }",
    );
    let moving = with(
        &lossy,
        "value = 0\n[time]",
        "value = { expr = \"x\" }\nrate = 0\n[time]",
    ) + drift;
    let of = |r: &str| {
        json_of(&p, r, "report.json")["stats"]["energy_drift"]
            .as_f64()
            .unwrap()
    };
    p.fem("a", &moving, &[]);
    p.fem("b", &moving, &["--resume", "a"]);
    assert!(of("a") > 1e-3, "{}", of("a"));
    assert!(
        (of("a") - of("b")).abs() < 1e-9,
        "{} and {}",
        of("a"),
        of("b")
    );
}

/// H15: the memory is named first only when it was nearly full.
#[test]
fn a_crash_far_from_the_budget_is_not_out_of_memory() {
    let p = Project::new();
    p.run("a", WARMING);
    let killed = folder(&p, "killed");
    std::fs::create_dir(&killed).unwrap();
    std::fs::copy(folder(&p, "a").join("log.jsonl"), killed.join("log.jsonl")).unwrap();
    let left = r#"{"pid": 4194305, "node": "step", "stage": "solve", "held": 6291456, "budget": 4294967296, "library": "mylab.fast@1.0.0"}"#;
    std::fs::write(killed.join("running.json"), left).unwrap();
    let said = p.cli(&["diagnose", "runs/killed"]);
    has(
        &said,
        &[
            "last seen in \"step\", with 6 MiB",
            "mylab.fast@1.0.0 was at work",
            "fem conform mylab.fast",
        ],
    );
    assert!(!said.contains("probably out of memory"), "{said}");
    // It has no checkpoint: no command that would fail.
    assert!(!said.contains("--resume"), "{said}");
}

/// H17: who stops a run twice is not told that a module failed. H7: and how
/// to go on after stopping it once.
#[test]
fn a_hard_stop_is_not_the_fault_of_a_module() {
    let p = Project::new();
    let long = with(WARMING, "end = 1\n", "end = 5000\n");
    let long = with(&long, "cells = 4", "cells = 60");
    file(&p, "a.toml", &(long + EVERY_TWO));
    for (name, times) in [("once", 1), ("twice", 2)] {
        let mut c = p.command(&["run", "a.toml", "--dev", "--out", name]);
        let c = c.stdout(std::process::Stdio::piped());
        let run = c.stderr(std::process::Stdio::piped()).spawn().unwrap();
        let t0 = std::time::Instant::now();
        while fem_host::checkpoints::last_checkpoint(&folder(&p, name)).is_none() {
            assert!(t0.elapsed().as_secs() < 60, "no checkpoint came");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        for _ in 0..times {
            let pid = run.id().to_string();
            let mut kill = std::process::Command::new("kill");
            assert!(kill.args(["-INT", &pid]).status().unwrap().success());
            std::thread::sleep(std::time::Duration::from_millis(3));
        }
        let o = run.wait_with_output().unwrap();
        assert_eq!(o.status.code(), Some(130), "{}", text(&o));
        let r = json_of(&p, name, "run.json");
        assert_eq!(r["status"], "interrupted");
        assert_eq!(r["errors"].as_array().unwrap().len(), 0, "{}", r["errors"]);
        let (c, dir) = ("fem run a.toml --dev --resume ", format!("runs/{name}\n"));
        has(&text(&o), &[c, &dir]);
        has(&p.cli(&["diagnose", dir.trim()]), &[&format!("{c}{dir}")]);
    }
}

/// `fem` in the project with these arguments: its exit code and what it says.
fn fem(p: &Project, args: &[&str]) -> (Option<i32>, String) {
    let o = p.command(args).output().expect("fem runs");
    (o.status.code(), text(&o))
}

/// The value and the source of a setting in run.json.
fn setting(p: &Project, run: &str, key: &str) -> (Value, String) {
    let r = json_of(p, run, "run.json");
    let all = r["settings"].as_array().expect("settings");
    let s = all.iter().find(|s| s["key"] == key).expect("the setting");
    (s["value"].clone(), s["source"].as_str().unwrap().into())
}

/// I11: the command line, then the problem file for what changes results
/// and the user's file for the machine; an overruled key gets a line.
#[test]
fn settings_have_one_order() {
    let p = Project::new();
    std::fs::create_dir(p.path().join(".fem")).unwrap();
    file(
        &p,
        ".fem/config.toml",
        "[runtime]\nthreads = 1\ndeterministic = false\n[modules]\nsearch_path = [\"theirs\"]\nupdate = \"major\"\n",
    );
    let own = "[runtime]\nthreads = 3\ndeterministic = true\n[modules]\nsearch_path = [\"mine\"]\nupdate = \"patch\"\n";
    file(&p, "a.toml", &format!("{SQUARE}{own}"));
    let (code, s) = fem(&p, &["run", "a.toml", "--out", "file"]);
    assert_eq!(code, Some(0), "{s}");
    let line = "runtime.threads = 1 from ~/.fem/config.toml, not 3 from a.toml:";
    has(&s, &[line]);
    assert_eq!(s.matches("config.toml").count(), 1, "{s}");
    let is = |run: &str, key: &str, v: Value, from: &str| {
        assert_eq!(setting(&p, run, key), (v, from.into()), "{key} of {run}");
    };
    is("file", "runtime.threads", 1.into(), "config");
    is("file", "runtime.deterministic", true.into(), "problem");
    is(
        "file",
        "modules.search_path",
        serde_json::json!(["mine"]),
        "problem",
    );
    is("file", "modules.update", "patch".into(), "problem");
    let set = ["--set", "runtime.threads=2"];
    let args = ["run", "a.toml", "--out", "set"];
    let (code, s) = fem(&p, &[&args[..], &set].concat());
    assert_eq!(code, Some(0), "{s}");
    assert!(!s.contains("config.toml"), "{s}");
    is("set", "runtime.threads", 2.into(), "flag");
}

/// I12: a warning of the run counts too, after the results are written.
#[test]
fn deny_warnings_sees_those_of_the_run() {
    let p = Project::new();
    let odd = with(SQUARE, "= f*v*dx", "= 0 - f*v*dx");
    let odd = with(&odd, "inner(grad(u)", "-inner(grad(u)");
    file(&p, "a.toml", &odd);
    let (code, s) = fem(&p, &["run", "a.toml", "--out", "a", "--deny-warnings"]);
    assert_eq!(code, Some(5), "{s}");
    has(&s, &["warnings_denied: ", "the run gave 1 warning, which"]);
    assert!(folder(&p, "a").join("results.h5").exists());
    assert_eq!(json_of(&p, "a", "run.json")["status"], "warnings_denied");
    let allow = "[diagnostics]\nallow = [\"linalg.not_positive_definite\"]\n";
    file(&p, "a.toml", &format!("{odd}{allow}"));
    let (code, s) = fem(&p, &["run", "a.toml", "--deny-warnings"]);
    assert_eq!(code, Some(0), "{s}");
}

/// I13: who is at fault can be told from the exit code.
#[test]
fn exit_codes_name_the_right_party() {
    let p = Project::new();
    file(&p, "a.toml", SQUARE);
    for args in [
        &["run", "a.toml", "--thredas", "2"][..],
        &["run"],
        &["frobnicate"],
    ] {
        assert_eq!(fem(&p, args).0, Some(64), "{args:?}");
    }
    assert_eq!(fem(&p, &["run", "--help"]).0, Some(0));
    assert_eq!(fem(&p, &["--version"]).0, Some(0));
    for run in ["nothing", ""] {
        let resume = format!("--resume={run}");
        let args = match run {
            "" => vec!["run", "a.toml", "--resume"],
            _ => vec!["run", "a.toml", &resume],
        };
        let (code, s) = fem(&p, &args);
        assert_eq!(code, Some(1), "{s}");
        has(&s, &["plan_failed: "]);
    }
    let cg = "\"fem.ref.cg_amg@^1\"\nparams = { max_iterations = 1, method = \"gmres\" }";
    let few = with(SQUARE, "\"fem.ref.direct@^1\"", cg);
    file(&p, "b.toml", &with(&few, "cells = 2", "cells = 12"));
    let (code, s) = fem(&p, &["run", "b.toml", "--out", "b"]);
    assert_eq!(code, Some(6), "{s}");
    has(
        &s,
        &[
            "not_converged: ",
            "linalg.default: GMRES stopped after 1 iteration with a relative residual of ",
            "check the signs of the coefficients, or try fem.ref.direct",
        ],
    );
    assert!(!s.contains("{\""), "{s}");
}

/// I14: a run goes into runs/ of a project that is there.
#[test]
fn a_run_has_a_plain_name_and_a_project() {
    let p = Project::new();
    file(&p, "a.toml", SQUARE);
    for (name, words) in [
        ("runs/x", "write --out x, without runs/"),
        ("../../esc", "give a plain name"),
        ("..", "give a plain name"),
        ("", "a plain name"),
    ] {
        let (code, s) = fem(&p, &["run", "a.toml", "--out", name]);
        assert_eq!(code, Some(64), "{s}");
        has(&s, &[words]);
    }
    for args in [
        &["run", "a.toml", "--project", "hetaa"][..],
        &["modules", "lock", "--project", "hetaa"],
    ] {
        let (code, s) = fem(&p, args);
        assert_eq!(code, Some(1), "{s}");
        has(&s, &["there is no project folder hetaa"]);
    }
    assert!(!p.path().join("hetaa").exists());
}

/// I15: what does nothing is said, and what means nothing is refused.
#[test]
fn tables_without_an_effect_are_named() {
    let p = Project::new();
    let idle = "[output]\ntimes = { every = 1 }\n[checkpoint]\nevery = 1\n[initial.u]\nvalue = 1\n[linalg.eigne]\nuse = \"fem.ref.direct@^1\"\n";
    let s = said(&p, "a", &format!("{SQUARE}{idle}"));
    has(
        &s,
        &[
            "[checkpoint] does nothing here: the problem has no time steps",
            "`times` in [output] does nothing here",
            "[initial] does nothing here",
            "[linalg.eigne] does nothing here",
            "did you mean `[linalg.eigen]`?",
            "warnings 4 (plan.unused_table x4)",
        ],
    );
    // What only the run can know.
    let other = "[linalg.pressure]\nuse = \"fem.ref.direct@^1\"\n";
    let s = said(&p, "b", &format!("{SQUARE}{other}"));
    has(&s, &["[linalg.pressure] does nothing here"]);
    wrong(
        &p,
        &with(SQUARE, "on = \"left\"", "on = []"),
        &["`on` names no boundary"],
    );
    for every in ["0", "-0.1"] {
        let out = with(WARMING, "every = 0.05", &format!("every = {every}"));
        wrong(&p, &out, &["must be more than 0"]);
        let cp = format!("[checkpoint]\nevery = {every}\n");
        wrong(&p, &format!("{WARMING}{cp}"), &["must be more than 0"]);
    }
}

/// I15: a direction has a letter.
#[test]
fn a_component_has_a_letter() {
    let p = Project::new();
    let held = |c: &str| {
        let bc = "[[bc]]\nfield = \"u\"\non = \"left\"\nvalue = 9\nparams = { component = ";
        format!("{VECTOR}{bc}{c} }}\n")
    };
    p.run("letter", &held("\"y\""));
    p.run("number", &held("1"));
    let u = p.field("letter", "u");
    assert_eq!(u, p.field("number", "u"));
    assert!(u.contains(&9.0), "{u:?}");
    wrong(
        &p,
        &held("\"z\""),
        &["component must be \"x\" or \"y\", or its number, 0 to 1"],
    );
}

/// I15: the budget stands beside what it counts.
#[test]
fn the_report_compares_the_memory_of_all() {
    let p = Project::new();
    p.run("a", SQUARE);
    let s = p.cli(&["report", "runs/a"]);
    let line = s.lines().find(|l| l.starts_with("memory ")).unwrap();
    has(line, &["peak ", " MiB (of which shared arrays "]);
    let of = |after: &str| -> f64 {
        let rest = line.split(after).nth(1).unwrap();
        rest.split(' ').next().unwrap().parse().unwrap()
    };
    assert!(of("peak ") > of("shared arrays "), "{line}");
}

/// I16: units by their names, and what a 0 needs.
#[test]
fn units_have_names_in_messages() {
    let p = Project::new();
    let si = with(SQUARE, "nondimensional", "SI");
    let si = with(
        &si,
        "degree = 1 }",
        "degree = 1, components = 1 }\nunits = \"K\"",
    );
    let si = with(&si, "inner(grad", "k*inner(grad");
    let si = |k: &str, f: &str| with(&si, "f = 1\n", &format!("k = {k}\nf = {f}\n"));
    wrong(
        &p,
        &si("\"2 W/m/K\"", "0"),
        &["`f` has no unit", "0 needs a unit too: \"0 W/m^3\""],
    );
    wrong(
        &p,
        &si("\"2 Gpascal\"", "0"),
        &["unknown unit `Gpascal`", "`GPa`"],
    );
    let s = text(&p.check(&si("\"2 Gpascal\"", "0")));
    assert!(!s.contains("position"), "{s}");
}

/// I16: `fem report` for people.
#[test]
fn the_report_shows_plain_numbers_in_line() {
    let p = Project::new();
    let si = with(SQUARE, "nondimensional", "SI");
    let si = with(&si, "degree = 1 }", "degree = 1 }\nunits = \"Pa\"");
    let si = with(
        &si,
        "inner(grad(u), grad(v))*dx = f*v*dx",
        "u*v*dx = f*v*dx",
    );
    let si = with(&si, "f = 1\n", "f = \"3.92 Pa\"\n");
    let sides = "shape = \"square\"\nsize = \"1 m\"";
    let si = with(&si, "shape = \"square\"", sides);
    let bc = &si[si.find("[[bc]]").unwrap()..];
    let si = si.replace(bc, "");
    let expect = "[expect]\n\"max.u\" = { value = \"3.9 Pa\", atol = \"0.1 Pa\" }\n";
    let s = said(&p, "a", &format!("{si}{expect}"));
    has(
        &s,
        &["expect pass max.u: 3.920000 Pa (expected 3.9 Pa within"],
    );
    let s = p.cli(&["report", "runs/a"]);
    has(&s, &["max.u, 3.92 Pa, expected 3.9 Pa, error 0.02 Pa"]);
    let rows = s.lines().skip_while(|l| !l.starts_with("modules"));
    let rows: Vec<&str> = rows.skip(1).take_while(|l| l.starts_with("  ")).collect();
    let tier = |l: &&str| l.rfind(" T").unwrap();
    assert!(
        rows.len() > 1 && rows.iter().all(|l| tier(l) == tier(&rows[0])),
        "{s}"
    );
}

/// I19: small numbers, one component, and a mesh that is the user's.
#[test]
fn small_numbers_have_powers_of_ten() {
    let p = Project::new();
    let off = with(
        WARMING,
        "on = \"left\"\nvalue = 0",
        "on = \"left\"\nvalue = -3e-10",
    );
    wrong(&p, &off, &["u is -3e-10 here at the start"]);
    let two = "space = { degree = 1, components = 2 }\ncomponents = 1";
    let two = with(SQUARE, "space = { degree = 1 }", two);
    wrong(&p, &two, &["u has 1 component here and 2 in its space"]);
}
