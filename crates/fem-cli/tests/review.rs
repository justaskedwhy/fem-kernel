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
            "f = 0\n",
            "on = \"right\"\n",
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
