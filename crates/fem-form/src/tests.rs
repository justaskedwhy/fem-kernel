//! Unit tests for fem-form.
#![allow(clippy::needless_range_loop)]

use fem_units::Unit;
use serde_json::json;

use std::sync::Arc;

use crate::*;

fn unit(s: &str) -> Unit {
    Unit::parse(s).unwrap()
}

fn heat() -> Symbols {
    let mut s = Symbols::new(2, 2);
    s.trial("u", 1, unit("K"))
        .test("v", "u")
        .coefficient("k", 1, unit("W*m^-1*K^-1"))
        .coefficient("f", 1, unit("W*m^-3"))
        .coefficient("rho_c", 1, unit("J*m^-3*K^-1"));
    s
}

const HEAT: &str = "rho_c*dt(u)*v*dx + k*inner(grad(u), grad(v))*dx - f*v*dx = 0";

fn err(src: &str, sym: &Symbols) -> FormError {
    parse_form(src, sym).unwrap_err()
}

// ---------------------------------------------------------------- parsing

#[test]
fn heat_equation_golden_json() {
    let form = parse_form(HEAT, &heat()).unwrap();
    assert_eq!(form.terms.len(), 3);
    assert_eq!(form.unit, unit("W/m")); // 2D: integrals are per unit depth
    let j = to_json(&form);
    assert_eq!(
        j,
        json!({
            "trial": ["u"], "test": ["v"], "test_fields": {"v": "u"},
            "terms": [
                {"measure": {"kind": "dx", "tags": []},
                 "expr": {"op": "mul", "args": [{"coef": "rho_c"}, {"op": "dt", "args": [{"trial": "u"}]}, {"test": "v"}]}},
                {"measure": {"kind": "dx", "tags": []},
                 "expr": {"op": "mul", "args": [{"coef": "k"}, {"op": "inner", "args": [{"op": "grad", "args": [{"trial": "u"}]}, {"op": "grad", "args": [{"test": "v"}]}]}]}},
                {"measure": {"kind": "dx", "tags": []},
                 "expr": {"op": "neg", "args": [{"op": "mul", "args": [{"coef": "f"}, {"test": "v"}]}]}}
            ]
        })
    );
    assert_eq!(
        form.text(),
        "rho_c*dt(u)*v*dx + k*inner(grad(u), grad(v))*dx + -(f*v)*dx"
    );
}

#[test]
fn every_operator_parses_with_its_precedence() {
    let ast = parse("-a^2*b + c/d.T - e('+')").unwrap();
    // ((-(a^2))*b + c/(d.T)) - e('+')
    let AstKind::Bin(BinOp::Sub, l, r) = ast.kind else {
        panic!()
    };
    assert!(matches!(r.kind, AstKind::Call { .. }));
    assert!(matches!(
        parse("grad(u)('+')").unwrap().kind,
        AstKind::Apply(..)
    ));
    let AstKind::Bin(BinOp::Add, ll, lr) = l.kind else {
        panic!()
    };
    let AstKind::Bin(BinOp::Mul, m, _) = ll.kind else {
        panic!()
    };
    assert!(
        matches!(m.kind, AstKind::Neg(ref x) if matches!(x.kind, AstKind::Bin(BinOp::Pow, ..)))
    );
    let AstKind::Bin(BinOp::Div, _, t) = lr.kind else {
        panic!()
    };
    assert!(matches!(t.kind, AstKind::Transpose(_)));
    // right associative power, scientific numbers, namespaced operators
    let ast = parse("a^b^c").unwrap();
    let AstKind::Bin(BinOp::Pow, _, r) = ast.kind else {
        panic!()
    };
    assert!(matches!(r.kind, AstKind::Bin(BinOp::Pow, ..)));
    assert!(matches!(parse("1.5e-3").unwrap().kind, AstKind::Num(x) if x == 1.5e-3));
    assert!(
        matches!(parse("ext.my-mod.op(u)").unwrap().kind, AstKind::Call { ref name, .. } if name == "ext.my-mod.op")
    );
    for op in [
        "inner(a, b)",
        "dot(a, b)",
        "outer(a, b)",
        "cross(a, b)",
        "tr(A)",
        "det(A)",
        "inv(A)",
        "transpose(A)",
        "sym(A)",
        "skew(A)",
        "dev(A)",
        "cofac(A)",
        "Identity(3)",
        "grad(u)",
        "div(u)",
        "curl(u)",
        "exp(a)",
        "log(a)",
        "sqrt(a)",
        "sin(a)",
        "cos(a)",
        "abs(a)",
        "gamma(a)",
        "min(a, b)",
        "max(a, b)",
        "ifelse(c, a, b)",
        "between(x, a, b)",
        "jump(u)",
        "avg(u)",
        "pow(a, 2)",
        "dt(u)",
        "dt2(u)",
        "dt_frac(u, 0.5)",
        "dt_dist(u, w, 0, 1)",
        "ds(\"left\", 'right')",
    ] {
        let a = parse(op).unwrap();
        assert!(matches!(a.kind, AstKind::Call { .. }), "{op}");
    }
}

#[test]
fn long_and_deep_forms_have_a_limit() {
    let sym = heat();
    // On the stack of a worker thread, not that of the program.
    let sum = |n: usize| vec!["k*u*v*dx"; n].join(" + ");
    parse_form(&sum(1900), &sym).unwrap();
    let nested = |n: usize| format!("{}k*u*v*dx{}", "(".repeat(n), ")".repeat(n));
    parse_form(&nested(190), &sym).unwrap();
    let say = |s: &str| err(s, &sym).to_string();
    assert!(say(&sum(100_000)).contains("too long"));
    assert!(say(&nested(100_000)).contains("inside each other"));
    assert!(say(&"exp(".repeat(100_000)).contains("inside each other"));
    assert!(say(&format!("u{}", ".T".repeat(100_000))).contains("too long"));
    // The message shows only the part of the line that matters.
    assert!(say(&sum(100_000)).len() < 1000);
}

#[test]
fn parse_errors_word_for_word() {
    let sym = heat();
    assert_eq!(
        err("k*inner(grad(u), grad(v)*dx", &sym).to_string(),
        "1:28: expected ')' but found end of input\n  k*inner(grad(u), grad(v)*dx\n                             ^"
    );
    assert_eq!(
        err("k*u # v", &sym).to_string(),
        "1:5: unexpected character '#'\n  k*u # v\n      ^"
    );
    let e = err("kk*inner(grad(u), grad(v))*dx", &sym);
    assert_eq!(e.code(), fem_ids::codes::FORM_UNKNOWN_SYMBOL);
    assert_eq!(
        e.to_string(),
        "1:1: unknown name 'kk'; did you mean 'k'?\n  kk*inner(grad(u), grad(v))*dx\n  ^^"
    );
    let e = err("k*inerr(grad(u), grad(v))*dx", &sym);
    assert_eq!(e.code(), fem_ids::codes::FORM_UNKNOWN_OP);
    assert_eq!(
        e.to_string(),
        "1:3: unknown operator 'inerr'; did you mean 'inner'?\n  k*inerr(grad(u), grad(v))*dx\n    ^^^^^"
    );
    assert_eq!(
        err("f*v", &sym).to_string(),
        "1:1: this term has no measure; multiply it by dx, ds or dS\n  f*v\n  ^^^"
    );
    assert_eq!(err("", &sym).code(), fem_ids::codes::FORM_PARSE);
    assert_eq!(err("f*v*dx*dx", &sym).code(), fem_ids::codes::FORM_PARSE);
    assert_eq!(err("f*v*dx = = 0", &sym).code(), fem_ids::codes::FORM_PARSE);
}

#[test]
fn term_checks_word_for_word() {
    let sym = heat();
    let e = err("k*inner(grad(u), grad(v))*dx - f*dx", &sym);
    assert_eq!(e.code(), fem_ids::codes::FORM_NOT_LINEAR_IN_TEST);
    assert_eq!(
        e.to_string(),
        "1:32: this term has no test function\n  k*inner(grad(u), grad(v))*dx - f*dx\n                                 ^^^^"
    );
    let e = err("f*v*v*dx", &sym);
    assert_eq!(e.code(), fem_ids::codes::FORM_NOT_LINEAR_IN_TEST);
    assert_eq!(
        err("(v + 1)*f*dx", &sym).code(),
        fem_ids::codes::FORM_NOT_LINEAR_IN_TEST
    ); // affine
    let e = err("k*inner(grad(u), grad(v))*dx - u*v*dx", &sym);
    assert_eq!(e.code(), fem_ids::codes::FORM_UNITS);
    assert_eq!(
        e.to_string(),
        "1:32: this term is in m^2*K but the first term is in kg*m*s^-3\n  k*inner(grad(u), grad(v))*dx - u*v*dx\n                                 ^^^^^^\n  = help: a factor of kg*m^-1*s^-3*K^-1 is missing in this one, or its inverse in the other; check `k` in kg*m*s^-3*K^-1"
    );
    let e = err("u*grad(v)*dx", &sym);
    assert_eq!(e.code(), fem_ids::codes::FORM_SHAPE);
}

#[test]
fn affine_in_test_is_refused() {
    let mut sym = heat();
    sym.coefficient("one", 1, Unit::ONE);
    // v + one is affine, not linear
    assert_eq!(
        err("f*(v + one)*dx", &sym).code(),
        fem_ids::codes::FORM_NOT_LINEAR_IN_TEST
    );
}

// ------------------------------------------------------- shapes and units

#[test]
fn shapes_and_units_of_builtins() {
    let mut s = Symbols::new(3, 3);
    s.trial("u", 3, unit("m"))
        .test("v", "u")
        .coefficient("mu", 1, unit("Pa"))
        .coefficient("p", 1, unit("Pa"))
        .coefficient("A", 1, Unit::ONE)
        .coefficient_shape("S", Shape::Matrix(3, 3), unit("Pa"))
        .coefficient("b", 3, unit("N*m^-3"));
    // F = I + grad(u) has units 1/m * m = 1; P in Pa; energy density Pa
    let mut s2 = s.clone();
    s2.define("F = Identity(3) + grad(u)");
    s2.define("J = det(F)");
    s2.define("P = mu*(F - inv(F).T) + p*log(J)*cofac(F)/J");
    let f = parse_form("inner(P, grad(v))*dx - dot(b, v)*dx", &s2).unwrap();
    assert_eq!(f.unit, unit("N"));
    let ok = |src: &str| parse_form(src, &s).unwrap();
    ok("inner(dev(sym(S)) + skew(S) + tr(S)*Identity(3), grad(v))*dx");
    ok("dot(S*grad(u)*b, v)*dx");
    ok("dot(cross(b, u), v)*mu/p*dx");
    ok("dot(curl(u), curl(v))*mu*dx + div(u)*div(v)*mu*dx");
    ok("dot(outer(b, b)*v, u)*sqrt(mu*mu)/mu*dx");
    ok(
        "max(A, exp(A))*min(sin(A), cos(A))*abs(mu)*gamma(A)*div(v)*dx + ifelse(A, mu, p)*between(A, 0, 1)*div(v)*dx",
    );
    let bad = |src: &str| parse_form(src, &s).unwrap_err().code();
    assert_eq!(bad("exp(mu)*div(v)*dx"), fem_ids::codes::FORM_UNITS);
    assert_eq!(bad("(mu + b)*div(v)*dx"), fem_ids::codes::FORM_SHAPE);
    assert_eq!(bad("(mu + A)*div(v)*dx"), fem_ids::codes::FORM_UNITS);
    assert_eq!(bad("mu^0.5*div(v)*dx"), fem_ids::codes::FORM_UNITS);
    assert_eq!(bad("u*v*dx"), fem_ids::codes::FORM_SHAPE);
    assert_eq!(bad("det(b)*div(v)*dx"), fem_ids::codes::FORM_SHAPE);
    assert_eq!(bad("tr(grad(u)*b)*div(v)*dx"), fem_ids::codes::FORM_SHAPE);
    assert_eq!(bad("sqrt(b)*div(v)*dx"), fem_ids::codes::FORM_SHAPE);
    assert_eq!(bad("sqrt(mu)*div(v)*dx"), fem_ids::codes::FORM_UNITS);
    assert_eq!(
        bad("dt_frac(u, 0.5)*mu*div(v)*dx"),
        fem_ids::codes::FORM_UNITS
    ); // time not dimensionless
    // units message names both sides
    let e = parse_form("(mu + A)*div(v)*dx", &s).unwrap_err();
    assert!(
        e.to_string()
            .starts_with("1:1: cannot add kg*m^-1*s^-2 and 1: units differ"),
        "{e}"
    );
}

// ---------------------------------------------------- defines and macros

#[test]
fn defines_and_macros_expand() {
    let mut s = heat();
    s.define("q = k*grad(u)");
    s.macro_def("lap(w) := div(grad(w))").unwrap();
    s.macro_def("flux(w) := k*grad(w)").unwrap();
    let a = parse_form("inner(q, grad(v))*dx - f*v*dx", &s).unwrap();
    let b = parse_form("inner(flux(u), grad(v))*dx - f*v*dx", &s).unwrap();
    assert_eq!(to_json(&a), to_json(&b));
    assert_eq!(a.graph, b.graph);
    let mut s2 = heat();
    s2.macro_def("loop(w) := loop(w)").unwrap();
    let e = parse_form("loop(u)*v*dx", &s2).unwrap_err();
    assert_eq!(e.code(), fem_ids::codes::FORM_PARSE);
    assert!(e.to_string().contains("expands too deeply"));
    let mut s3 = heat();
    s3.define("k = 2");
    assert_eq!(
        parse_form("k*v*dx", &s3).unwrap_err().code(),
        fem_ids::codes::FORM_PARSE
    );
}

#[test]
fn identical_subexpressions_are_stored_once() {
    let mut s = Symbols::new(2, 2);
    s.length_unit = Unit::ONE;
    s.trial("u", 2, Unit::ONE)
        .test("v", "u")
        .coefficient("mu", 1, Unit::ONE);
    let f = parse_form(
        "inner(inv(Identity(2) + grad(u)), grad(v))*dx + det(Identity(2) + grad(u))*div(v)*dx",
        &s,
    )
    .unwrap();
    let adds = f
        .graph
        .nodes()
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::Op(Op::Add, _)))
        .count();
    assert_eq!(adds, 1); // I + grad(u), stored once
    let n_identity = f
        .graph
        .nodes()
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::Op(Op::Identity(_), _)))
        .count();
    assert_eq!(n_identity, 1);
}

// ------------------------------------------------------------ time split

#[test]
fn heat_splits_into_mass_stiffness_and_source() {
    let form = parse_form(HEAT, &heat()).unwrap();
    let ts = split_time(&form).unwrap();
    assert_eq!(
        ts.atoms.iter().map(|a| a.order).collect::<Vec<_>>(),
        vec![1.0, 0.0]
    );
    assert_eq!(ts.atoms[0].form.text(), "rho_c*u*v*dx");
    assert_eq!(ts.atoms[0].form.unit, unit("J/m"));
    assert_eq!(ts.atoms[1].form.text(), "k*inner(grad(u), grad(v))*dx");
    assert_eq!(ts.rhs.as_ref().unwrap().text(), "-(f*v)*dx");
    assert_eq!(
        ts.classical,
        Some(ClassicalView {
            m: Some(0),
            c: None,
            k: Some(1)
        })
    );
}

#[test]
fn second_order_and_fractional_systems() {
    let mut s = heat();
    s.coefficient("c", 1, unit("J*m^-3*K^-1"));
    s.coefficient("m2", 1, unit("J*m^-3*K^-1*s"));
    let f = parse_form(
        "m2*dt2(u)*v*dx + c*dt(u)*v*dx + k*inner(grad(u), grad(v))*dx",
        &s,
    )
    .unwrap();
    let ts = split_time(&f).unwrap();
    assert_eq!(
        ts.atoms.iter().map(|a| a.order).collect::<Vec<_>>(),
        vec![2.0, 1.0, 0.0]
    );
    assert_eq!(
        ts.classical,
        Some(ClassicalView {
            m: Some(0),
            c: Some(1),
            k: Some(2)
        })
    );
    assert!(ts.rhs.is_none());

    // Fractional: dimensionless time (D-037), separable and term densities.
    let mut s = Symbols::new(2, 2);
    s.dimensionless_time();
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("k", 1, unit("m^-2"))
        .coefficient("a", 1, Unit::ONE);
    s.define("w = exp(-alpha)");
    s.define("wx = exp(-alpha*x[0])"); // not valid syntax: indexing is not in the grammar
    assert_eq!(
        parse_form("a*v*dx", &s).unwrap_err().code(),
        fem_ids::codes::FORM_PARSE
    );
    s.defines.pop();
    s.define("wx = exp(-alpha*inner(x, x)*k)");
    let f = parse_form(
        "dt_frac(u, 0.5)*v*k*dx + dt_dist(u, w, 0, 1)*v*k*dx + dt_dist(u, wx, 0, 2)*v*k*dx + inner(grad(u), grad(v))*dx",
        &s,
    )
    .unwrap();
    let ts = split_time(&f).unwrap();
    assert_eq!(
        ts.atoms.iter().map(|a| a.order).collect::<Vec<_>>(),
        vec![0.5, 0.0]
    );
    assert_eq!(ts.densities.len(), 2);
    assert_eq!(ts.densities[0].kind, DensityForm::Separable);
    assert_eq!(ts.densities[0].range, (0.0, 1.0));
    assert_eq!(ts.densities[1].kind, DensityForm::Term);
    let w = &ts.densities[0];
    assert!(
        (eval_scalar(&w.weight, w.weight_expr, 0.3, 0.0).unwrap() - (-0.3f64).exp()).abs() < 1e-15
    );
    assert!(ts.classical.is_none());
}

#[test]
fn time_terms_outside_the_v1_limit_are_refused() {
    let mut s = heat();
    s.coefficient("r", 1, unit("J*m^-3*K^-2"));
    let f = parse_form("r*u*dt(u)*v*dx + k*inner(grad(u), grad(v))*dx", &s).unwrap();
    let e = split_time(&f).unwrap_err();
    assert_eq!(e.code(), fem_ids::codes::FORM_TIME_TERM);
    assert_eq!(
        e.to_string(),
        "the coefficient of a time derivative depends on t or on the unknowns: r*u*dt(u)*v*dx (limit of this version: time terms must be linear in the unknowns, with coefficients independent of t and u)"
    );
    let mut s = heat();
    s.coefficient("c", 1, unit("J*m^-3*K^-1"));
    s.coefficient("m2", 1, unit("J*m^-3*K^-1*s"));
    let f = parse_form("(m2*dt2(u) + c*dt(u))*v*dx", &s).unwrap();
    assert_eq!(
        split_time(&f).unwrap_err().code(),
        fem_ids::codes::FORM_TIME_TERM
    );
}

// ------------------------------------------------- reference evaluator

/// One P1 triangle with a 3-point (degree 2) rule.
struct Tri {
    x: Vec<f64>,
    detj: Vec<f64>,
    jinv: Vec<f64>,
    values: Vec<f64>,
    derivs: Vec<f64>,
}

const QW: [f64; 3] = [1.0 / 6.0; 3];
const QP: [[f64; 2]; 3] = [
    [1.0 / 6.0, 1.0 / 6.0],
    [2.0 / 3.0, 1.0 / 6.0],
    [1.0 / 6.0, 2.0 / 3.0],
];

impl Tri {
    fn new(v: [[f64; 2]; 3]) -> Tri {
        let j = [
            v[1][0] - v[0][0],
            v[2][0] - v[0][0],
            v[1][1] - v[0][1],
            v[2][1] - v[0][1],
        ];
        let d = j[0] * j[3] - j[1] * j[2];
        let inv = [j[3] / d, -j[1] / d, -j[2] / d, j[0] / d];
        let mut t = Tri {
            x: vec![],
            detj: vec![],
            jinv: vec![],
            values: vec![],
            derivs: vec![],
        };
        for p in QP {
            let phi = [1.0 - p[0] - p[1], p[0], p[1]];
            t.values.extend(phi);
            t.derivs.extend([-1.0, -1.0, 1.0, 0.0, 0.0, 1.0]);
            for i in 0..2 {
                t.x.push((0..3).map(|a| phi[a] * v[a][i]).sum());
            }
            t.detj.push(d);
            t.jinv.extend(inv);
        }
        t
    }

    fn basis(&self, block: usize) -> BasisView<'_> {
        BasisView {
            ndofs: 3,
            block,
            dim: 2,
            values: &self.values,
            derivs: &self.derivs,
        }
    }

    fn geom(&self) -> GeomView<'_> {
        GeomView {
            gdim: 2,
            dim: 2,
            x: &self.x,
            detj: &self.detj,
            jinv: &self.jinv,
            normal: &[],
            h: &[],
        }
    }

    /// Values and gradients at the points of a P1 field with nodal values
    /// `u[a * bs + k]`.
    fn field(&self, u: &[f64], bs: usize) -> (Vec<f64>, Vec<f64>) {
        let (mut val, mut grad) = (vec![], vec![]);
        for q in 0..3 {
            for k in 0..bs {
                val.push((0..3).map(|a| self.values[q * 3 + a] * u[a * bs + k]).sum());
                for i in 0..2 {
                    let mut g = 0.0;
                    for a in 0..3 {
                        for r in 0..2 {
                            g += u[a * bs + k]
                                * self.derivs[(q * 3 + a) * 2 + r]
                                * self.jinv[(q * 2 + r) * 2 + i];
                        }
                    }
                    grad.push(g);
                }
            }
        }
        (val, grad)
    }
}

fn run(k: &dyn LocalKernel, tri: &Tri, coefs: &[(Vec<f64>, Vec<f64>)], block: usize) -> Vec<f64> {
    let views: Vec<CoefView> = coefs
        .iter()
        .map(|(v, g)| CoefView {
            values: v,
            grads: g,
        })
        .collect();
    let basis: Vec<BasisView> = k.needs().fields.iter().map(|_| tri.basis(block)).collect();
    let batch = CellBatch {
        items: Default::default(),
        n_cells: 1,
        n_qp: 3,
        qweights: &QW,
        basis: &basis,
        geom: tri.geom(),
        coeffs: &views,
        time: 0.0,
        minus: None,
        qp_state: None,
    };
    let mut out = vec![0.0; k.needs().out_len(&batch).unwrap()];
    let o = match k.needs().out {
        OutKind::Matrix => LocalOut::Matrix(&mut out),
        OutKind::Vector => LocalOut::Vector(&mut out),
        OutKind::Scalar => LocalOut::Scalar(&mut out),
    };
    k.eval(&batch, o).unwrap();
    out
}

fn constant(c: f64) -> (Vec<f64>, Vec<f64>) {
    (vec![c; 3], vec![0.0; 6])
}

fn all_terms(f: &WeakForm) -> Vec<usize> {
    (0..f.terms.len()).collect()
}

#[test]
fn p1_poisson_stiffness_and_mass_on_the_reference_triangle() {
    let mut s = Symbols::new(2, 2);
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("k", 1, unit("m^2"));
    let tri = Tri::new([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
    let f = parse_form("k*inner(grad(u), grad(v))*dx", &s).unwrap();
    let kern = RefKernel::new(&f, &[0], OutKind::Matrix).unwrap();
    assert_eq!(kern.needs().coefficients[0].name, "k");
    assert!(kern.needs().basis_derivs);
    let a = run(&kern, &tri, &[constant(1.0)], 1);
    let want = [1.0, -0.5, -0.5, -0.5, 0.5, 0.0, -0.5, 0.0, 0.5];
    for (x, y) in a.iter().zip(want) {
        assert!((x - y).abs() < 1e-14, "{a:?}");
    }
    s.coefficient("one", 1, Unit::ONE);
    let f = parse_form("one*u*v*dx", &s).unwrap();
    let m = run(
        &RefKernel::new(&f, &[0], OutKind::Matrix).unwrap(),
        &tri,
        &[constant(1.0)],
        1,
    );
    for i in 0..3 {
        for j in 0..3 {
            let want = if i == j { 2.0 / 24.0 } else { 1.0 / 24.0 };
            assert!((m[i * 3 + j] - want).abs() < 1e-15);
        }
    }
    // the source term is skipped by the matrix kernel and evaluated by the vector one
    let f = parse_form("k*inner(grad(u), grad(v))*dx - one*v*dx", &s).unwrap();
    let kv = RefKernel::new(&f, &[1], OutKind::Vector).unwrap();
    let b = run(&kv, &tri, &[constant(1.0)], 1);
    for x in b {
        assert!((x + 1.0 / 6.0).abs() < 1e-15);
    }
}

#[test]
fn elasticity_annihilates_rigid_body_modes() {
    let mut s = Symbols::new(2, 2);
    s.trial("u", 2, unit("m"))
        .test("v", "u")
        .coefficient("mu", 1, unit("Pa"))
        .coefficient("lmbda", 1, unit("Pa"));
    s.define("eps = sym(grad(u))");
    let f = parse_form(
        "2*mu*inner(eps, sym(grad(v)))*dx + lmbda*div(u)*div(v)*dx",
        &s,
    )
    .unwrap();
    let tri = Tri::new([[0.1, 0.2], [1.3, 0.1], [0.4, 0.9]]);
    let kern = RefKernel::new(&f, &all_terms(&f), OutKind::Matrix).unwrap();
    let k = run(&kern, &tri, &[constant(1.0), constant(2.0)], 2);
    assert_eq!(k.len(), 36);
    let verts = [[0.1, 0.2], [1.3, 0.1], [0.4, 0.9]];
    let modes: [Vec<f64>; 3] = [
        vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        verts.iter().flat_map(|p| [-p[1], p[0]]).collect(),
    ];
    for m in &modes {
        for i in 0..6 {
            let r: f64 = (0..6).map(|j| k[i * 6 + j] * m[j]).sum();
            assert!(r.abs() < 1e-13, "{r}");
        }
    }
    // symmetric and positive on a stretch
    for i in 0..6 {
        for j in 0..6 {
            assert!((k[i * 6 + j] - k[j * 6 + i]).abs() < 1e-13);
        }
    }
}

/// Residual R(u) and the matrix of derivative(): J du must match the
/// central difference of R.
fn check_derivative(src: &str, s: &Symbols, bs: usize, coefs: Vec<(Vec<f64>, Vec<f64>)>) {
    check_derivative_to(1e-7, src, s, bs, coefs);
}

fn check_derivative_to(
    tol: f64,
    src: &str,
    s: &Symbols,
    bs: usize,
    coefs: Vec<(Vec<f64>, Vec<f64>)>,
) {
    let tri = Tri::new([[0.0, 0.0], [1.1, 0.2], [0.3, 0.8]]);
    let f = parse_form(src, s).unwrap();
    let res = RefKernel::new(&f, &all_terms(&f), OutKind::Vector).unwrap();
    let jf = derivative(&f, "u").unwrap();
    let jac = RefKernel::new(&jf, &all_terms(&jf), OutKind::Matrix).unwrap();
    let n = 3 * bs;
    let mut seed = 7u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64) * 0.4 - 0.2
    };
    let u: Vec<f64> = (0..n).map(|_| rnd()).collect();
    let du: Vec<f64> = (0..n).map(|_| rnd()).collect();
    // coefficient lists in each kernel's order
    let coefs_for = |k: &RefKernel, state: &[f64]| -> Vec<(Vec<f64>, Vec<f64>)> {
        k.needs()
            .coefficients
            .iter()
            .map(|c| match c.source {
                CoefSource::State | CoefSource::Known if c.name == "u" => tri.field(state, bs),
                _ => {
                    let i = s.coefficients.keys().position(|k| *k == c.name).unwrap();
                    coefs[i].clone()
                }
            })
            .collect()
    };
    let jm = run(&jac, &tri, &coefs_for(&jac, &u), bs);
    let h = 1e-6;
    let up: Vec<f64> = u.iter().zip(&du).map(|(a, b)| a + h * b).collect();
    let um: Vec<f64> = u.iter().zip(&du).map(|(a, b)| a - h * b).collect();
    let rp = run(&res, &tri, &coefs_for(&res, &up), bs);
    let rm = run(&res, &tri, &coefs_for(&res, &um), bs);
    for i in 0..n {
        let jd: f64 = (0..n).map(|j| jm[i * n + j] * du[j]).sum();
        let fd = (rp[i] - rm[i]) / (2.0 * h);
        assert!(
            (jd - fd).abs() < tol * (1.0 + fd.abs()),
            "{src}: row {i}: {jd} vs {fd}"
        );
    }
}

#[test]
fn derivatives_match_finite_differences() {
    let mut s = Symbols::new(2, 2);
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("c", 1, unit("m^-2"));
    let c = vec![constant(1.3)];
    check_derivative(
        "(1 + u^2)*inner(grad(u), grad(v))*dx + c*exp(u)*v*dx + c*sin(u)*cos(u)*v*dx",
        &s,
        1,
        c.clone(),
    );
    check_derivative(
        "c*sqrt(2 + u)*v*dx + c*log(2 + u)/(3 + u)*v*dx + c*abs(u - 0.05)*v*dx",
        &s,
        1,
        c.clone(),
    );
    check_derivative(
        "c*max(u, 0.01)*v*dx + c*min(u*u, 0.02)*v*dx + c*ifelse(u, u, 2*u)*v*dx",
        &s,
        1,
        c,
    );

    // Neo-Hookean (D-030 example): det, inv, log, transpose
    let mut s = Symbols::new(2, 2);
    s.length_unit = Unit::ONE;
    s.trial("u", 2, Unit::ONE)
        .test("v", "u")
        .coefficient("mu", 1, Unit::ONE)
        .coefficient("lmbda", 1, Unit::ONE);
    s.define("F = Identity(2) + grad(u)");
    s.define("P = mu*(F - inv(F).T) + lmbda*log(det(F))*inv(F).T");
    check_derivative(
        "inner(P, grad(v))*dx",
        &s,
        2,
        vec![constant(1.0), constant(0.7)],
    );
    s.define("Q = cofac(F)/det(F)");
    check_derivative(
        "mu*inner(Q*F, grad(v))*dx + mu*dot(F*u, v)*dx",
        &s,
        2,
        vec![constant(1.0), constant(0.7)],
    );
}

#[test]
fn derivative_is_a_checked_form() {
    let form = parse_form(HEAT, &heat()).unwrap();
    let j = derivative(&form, "u").unwrap();
    assert_eq!(j.text(), "rho_c*dt(u)*v*dx + k*inner(grad(u), grad(v))*dx");
    assert_eq!(j.unit, form.unit);
    assert_eq!(
        derivative(&form, "w").unwrap_err().code(),
        fem_ids::codes::FORM_UNKNOWN_SYMBOL
    );
    let mut s = Symbols::new(2, 2);
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("c", 1, unit("m^-2"));
    let f = parse_form("c*u*u*v*dx", &s).unwrap();
    // d(u*u) = du*u + u*du, the iterate is a known
    assert_eq!(derivative(&f, "u").unwrap().text(), "(c*u*u + c*u*u)*v*dx");
    let f = parse_form("c*gamma(u)*v*dx", &s).unwrap();
    assert_eq!(
        derivative(&f, "u").unwrap_err().code(),
        fem_ids::codes::FORM_NO_DERIVATIVE
    );
}

#[test]
fn linear_forms_are_told_from_the_others() {
    let mut s = Symbols::new(2, 2);
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("c", 1, unit("m^-2"));
    let linear = |src: &str| is_linear(&parse_form(src, &s).unwrap(), &["u"]);
    assert!(is_linear(&parse_form(HEAT, &heat()).unwrap(), &["u"]));
    assert!(linear(
        "inner(grad(u), grad(v))*dx + c*(u - 2)*v*dx = c*v*dx"
    ));
    assert!(linear("c*v*dx = 0"));
    assert!(!linear("c*u*u*v*dx"));
    assert!(!linear("(1 + u)*inner(grad(u), grad(v))*dx"));
    // No derivative to look at.
    assert!(!linear("c*gamma(u)*v*dx"));

    // Two unknowns, each of them linear alone.
    s.trial("p", 1, Unit::ONE).test("q", "p");
    let two = parse_form("c*u*p*v*dx + c*p*q*dx", &s).unwrap();
    assert!(!is_linear(&two, &["u", "p"]));
    let two = parse_form("c*(u + p)*v*dx + c*(p - u)*q*dx", &s).unwrap();
    assert!(is_linear(&two, &["u", "p"]));
}

#[test]
fn module_operators_need_a_signature_and_a_derivative() {
    let mut s = Symbols::new(2, 2);
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("c", 1, unit("m^-2"));
    let one = FieldInfo {
        shape: Shape::Scalar,
        unit: Unit::ONE,
    };
    s.op(OpSig {
        name: "ext.mod.f".into(),
        id: "mod:f".into(),
        class: "space".into(),
        args: vec![one.clone()],
        result: one.clone(),
        linear: false,
        derivative: None,
        allow_fd: false,
    });
    s.op(OpSig {
        name: "ext.mod.g".into(),
        id: "mod:g".into(),
        class: "space".into(),
        args: vec![one.clone()],
        result: one.clone(),
        linear: false,
        derivative: Some("ext.mod.dg".into()),
        allow_fd: false,
    });
    s.op(OpSig {
        name: "ext.mod.dg".into(),
        id: "mod:dg".into(),
        class: "space".into(),
        args: vec![one.clone(), one.clone()],
        result: one,
        linear: false,
        derivative: None,
        allow_fd: false,
    });
    let f = parse_form("c*ext.mod.f(u)*v*dx", &s).unwrap();
    assert_eq!(
        derivative(&f, "u").unwrap_err().code(),
        fem_ids::codes::FORM_NO_DERIVATIVE
    );
    let f = parse_form("c*ext.mod.g(u)*v*dx", &s).unwrap();
    assert_eq!(
        derivative(&f, "u").unwrap().text(),
        "c*ext.mod.dg(u, u)*v*dx"
    );
    let e = parse_form("c*ext.mod.h(u)*v*dx", &s).unwrap_err();
    assert_eq!(e.code(), fem_ids::codes::FORM_UNKNOWN_OP);
    assert!(e.to_string().contains("did you mean 'ext.mod.f'?"), "{e}");
    // the kernel lists the module operators it needs evaluated
    assert_eq!(
        RefKernel::new(&f, &[0], OutKind::Vector)
            .unwrap()
            .needs()
            .ext_ops,
        ["ext.mod.g"]
    );
}

// ------------------------------------------------------- random forms

/// A smooth scalar expression of u and its gradient.
fn scalar() -> impl proptest::strategy::Strategy<Value = String> {
    use proptest::prelude::*;
    let leaf = prop_oneof![
        Just("u".to_string()),
        Just("c".to_string()),
        Just("inner(grad(u), grad(u))".to_string()),
        Just("dot(b, grad(u))".to_string()),
        Just("tr(outer(grad(u), b))".to_string()),
        (1..9i32).prop_map(|k| format!("{}", f64::from(k) / 4.0)),
    ];
    leaf.prop_recursive(4, 24, 2, |e| {
        let two = (e.clone(), e.clone());
        prop_oneof![
            two.clone().prop_map(|(a, b)| format!("({a} + {b})")),
            two.clone().prop_map(|(a, b)| format!("({a} - {b})")),
            two.clone().prop_map(|(a, b)| format!("{a}*{b}")),
            two.prop_map(|(a, b)| format!("{a}/(3 + sin({b}))")),
            e.clone().prop_map(|a| format!("sin({a})")),
            e.clone().prop_map(|a| format!("exp(cos({a}))")),
            e.clone().prop_map(|a| format!("sqrt(2 + cos({a}))")),
            e.clone().prop_map(|a| format!("log(3 + sin({a}))")),
            e.clone().prop_map(|a| format!("(-({a}))")),
            e.prop_map(|a| format!("({a})^2")),
        ]
    })
}

/// A form linear in v with a nonlinear source, flux and conductivity.
fn random_form() -> impl proptest::strategy::Strategy<Value = String> {
    use proptest::prelude::*;
    (scalar(), scalar(), scalar()).prop_map(|(a, b, d)| {
        format!("{a}*v*dx + sin({b})*inner(grad(u), grad(v))*dx - cos({d})*dot(b, grad(v))*dx")
    })
}

fn for_random_forms() -> Symbols {
    let mut s = Symbols::new(2, 2);
    s.length_unit = Unit::ONE;
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("c", 1, Unit::ONE)
        .coefficient("b", 2, Unit::ONE);
    s
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(200))]

    /// The text and the JSON of a form give the same form again, and equal
    /// text gives equal bytes.
    #[test]
    fn random_forms_survive_text_and_json(src in random_form()) {
        let s = for_random_forms();
        let f = parse_form(&src, &s).unwrap();
        let again = parse_form(&f.text(), &s).unwrap();
        proptest::prop_assert_eq!(again.text(), f.text());
        let j = to_json(&f);
        let back = from_json(&j, &s).unwrap();
        proptest::prop_assert_eq!(&back, &f);
        proptest::prop_assert_eq!(to_json(&back).to_string(), j.to_string());
    }

    /// The symbolic derivative is the slope of the residual.
    #[test]
    fn random_forms_have_the_right_derivative(src in random_form()) {
        let s = for_random_forms();
        let b = (vec![0.6, -0.4, 0.6, -0.4, 0.6, -0.4], vec![0.0; 12]);
        // The coefficients in the order of their names in `s`.
        let of = |n: &String| if n == "b" { b.clone() } else { constant(0.8) };
        let coefs = s.coefficients.keys().map(of).collect();
        check_derivative_to(2e-5, &src, &s, 1, coefs);
    }

    /// Whatever the text is, the parser answers.
    #[test]
    fn the_parser_answers_any_text(src in "[a-z0-9 ()+*^/.,'\"=-]{0,60}") {
        let _ = parse_form(&src, &for_random_forms());
    }
}

// ----------------------------------------------- matrices worked out by hand

/// Gradients of the three hat functions on a triangle, and its area.
fn hats(v: [[f64; 2]; 3]) -> ([[f64; 2]; 3], f64) {
    let twice =
        (v[1][0] - v[0][0]) * (v[2][1] - v[0][1]) - (v[2][0] - v[0][0]) * (v[1][1] - v[0][1]);
    // The gradient of a hat is normal to the opposite side.
    let g = |a: usize| {
        let (p, q) = (v[(a + 1) % 3], v[(a + 2) % 3]);
        [(p[1] - q[1]) / twice, (q[0] - p[0]) / twice]
    };
    ([g(0), g(1), g(2)], 0.5 * twice)
}

const BY_HAND: [[f64; 2]; 3] = [[0.2, 0.1], [1.4, 0.3], [0.5, 1.1]];

/// `D^(1/2) u + distributed order + diffusion`: the matrix of the atoms and
/// of the density are the mass matrix, `A/12 (1 + delta_ij)`; that of the
/// order zero is `A grad(phi_i) . grad(phi_j)`.
#[test]
fn matrices_of_a_fractional_equation_by_hand() {
    let mut s = Symbols::new(2, 2);
    s.length_unit = Unit::ONE;
    s.dimensionless_time();
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("a", 1, Unit::ONE);
    s.define("w = gamma(3 - alpha)*exp(-alpha)");
    let f = parse_form(
        "a*dt_frac(u, 0.5)*v*dx + dt_dist(u, w, 0, 1)*v*dx + inner(grad(u), grad(v))*dx",
        &s,
    )
    .unwrap();
    let ts = split_time(&f).unwrap();
    let (g, area) = hats(BY_HAND);
    let tri = Tri::new(BY_HAND);
    let matrix = |f: &WeakForm, terms: &[usize]| {
        let k = RefKernel::new(f, terms, OutKind::Matrix).unwrap();
        run(
            &k,
            &tri,
            &vec![constant(1.7); k.needs().coefficients.len()],
            1,
        )
    };
    let mass = |c: f64, i: usize, j: usize| c * area / 12.0 * if i == j { 2.0 } else { 1.0 };
    let stiff = |i: usize, j: usize| area * (g[i][0] * g[j][0] + g[i][1] * g[j][1]);
    let check = |m: &[f64], want: &dyn Fn(usize, usize) -> f64, what: &str| {
        for i in 0..3 {
            for j in 0..3 {
                let (m, w) = (m[i * 3 + j], want(i, j));
                assert!((m - w).abs() < 1e-14, "{what} [{i}, {j}]: {m} {w}");
            }
        }
    };
    assert_eq!(ts.atoms.len(), 2);
    let half = &ts.atoms[0];
    assert_eq!(half.order, 0.5);
    check(
        &matrix(&half.form, &all_terms(&half.form)),
        &|i, j| mass(1.7, i, j),
        "order 1/2",
    );
    let zero = &ts.atoms[1];
    check(
        &matrix(&zero.form, &all_terms(&zero.form)),
        &stiff,
        "order 0",
    );
    let d = &ts.densities[0];
    assert_eq!((d.kind, d.range), (DensityForm::Separable, (0.0, 1.0)));
    check(
        &matrix(&d.form, &all_terms(&d.form)),
        &|i, j| mass(1.0, i, j),
        "the density",
    );
    // gamma(3) = 2, gamma(2.5) = 3 sqrt(pi) / 4, gamma(2) = 1.
    let root = std::f64::consts::PI.sqrt();
    for (alpha, want) in [
        (0.0, 2.0),
        (0.5, 0.75 * root * (-0.5f64).exp()),
        (1.0, (-1.0f64).exp()),
    ] {
        let w = eval_scalar(&d.weight, d.weight_expr, alpha, 0.0).unwrap();
        assert!((w - want).abs() < 1e-13, "w({alpha}) = {w}, not {want}");
    }
}

/// The tangent of the Neo-Hookean solid at rest is that of linear
/// elasticity: `A (mu (g_a . g_b d_ij + g_a_j g_b_i) + lambda g_a_i g_b_j)`.
#[test]
fn matrix_of_a_neo_hookean_solid_at_rest_by_hand() {
    let mut s = Symbols::new(2, 2);
    s.length_unit = Unit::ONE;
    s.trial("u", 2, Unit::ONE)
        .test("v", "u")
        .coefficient("mu", 1, Unit::ONE)
        .coefficient("lmbda", 1, Unit::ONE);
    s.define("F = Identity(2) + grad(u)");
    s.define("P = mu*(F - inv(F).T) + lmbda*log(det(F))*inv(F).T");
    let f = parse_form("inner(P, grad(v))*dx", &s).unwrap();
    let k = derivative(&f, "u").unwrap();
    let k = RefKernel::new(&k, &all_terms(&k), OutKind::Matrix).unwrap();
    let (mu, la) = (1.3, 0.7);
    let tri = Tri::new(BY_HAND);
    let coefs = k
        .needs()
        .coefficients
        .iter()
        .map(|c| match c.name.as_str() {
            "u" => tri.field(&[0.0; 6], 2),
            "mu" => constant(mu),
            _ => constant(la),
        });
    let m = run(&k, &tri, &coefs.collect::<Vec<_>>(), 2);
    let (g, area) = hats(BY_HAND);
    for (a, i, b, j) in (0..36).map(|n| (n / 12, n / 6 % 2, n % 6 / 2, n % 2)) {
        let same = if i == j { 1.0 } else { 0.0 };
        let dot = g[a][0] * g[b][0] + g[a][1] * g[b][1];
        let want = area * (mu * (dot * same + g[a][j] * g[b][i]) + la * g[a][i] * g[b][j]);
        let have = m[(a * 2 + i) * 6 + b * 2 + j];
        assert!(
            (have - want).abs() < 1e-13,
            "[{a} {i}, {b} {j}]: {have} {want}"
        );
    }
}

// ------------------------------------------------------------- JSON

#[test]
fn json_round_trip_gives_the_identical_graph() {
    let mut s = Symbols::new(2, 2);
    s.length_unit = Unit::ONE;
    s.trial("u", 2, Unit::ONE)
        .test("v", "u")
        .coefficient("mu", 1, Unit::ONE)
        .coefficient("g", 2, Unit::ONE);
    s.dimensionless_time();
    s.define("F = Identity(2) + grad(u)");
    s.define("w = exp(-alpha)");
    let src = "mu*inner(F*F.T - inv(F), grad(v))*dx + dot(g, v)*ds(\"left\", \"top\") - mu*dot(dt_frac(u, 0.3) + dt_dist(u, w, 0, 1), v)*dx + mu*dot(jump(u), avg(v))*dS + mu*dot(u('+'), v('-'))*dS";
    let a = parse_form(src, &s).unwrap();
    let j1 = to_json(&a);
    let b = from_json(&j1, &s).unwrap();
    assert_eq!(a, b);
    let j2 = to_json(&b);
    assert_eq!(
        serde_json::to_string(&j1).unwrap(),
        serde_json::to_string(&j2).unwrap()
    );
    // same text twice: same bytes
    let c = parse_form(src, &s).unwrap();
    assert_eq!(
        serde_json::to_string(&to_json(&c)).unwrap(),
        serde_json::to_string(&j1).unwrap()
    );
    // the derivative too
    let d = derivative(&a, "u").unwrap();
    let mut s2 = s.clone();
    s2.known("u_unused", Shape::Scalar, Unit::ONE);
    assert_eq!(from_json(&to_json(&d), &s2).unwrap().graph, d.graph);
    // a rewritten tree is checked again
    let mut bad = j1.clone();
    bad["terms"][0]["expr"] = json!({"coef": "mu"});
    assert_eq!(
        from_json(&bad, &s).unwrap_err().code(),
        fem_ids::codes::FORM_NOT_LINEAR_IN_TEST
    );
    bad["terms"][0]["expr"] = json!({"op": "frob", "args": []});
    assert_eq!(
        from_json(&bad, &s).unwrap_err().code(),
        fem_ids::codes::FORM_UNKNOWN_OP
    );
}

#[test]
fn weak_form_is_a_pxf_object() {
    let alloc = fem_shm::Allocator::new(std::sync::Arc::new(fem_shm::NoopHook));
    let form = parse_form(HEAT, &heat()).unwrap();
    let obj = to_pxf(&form, &alloc).unwrap();
    assert_eq!(obj.header().schema, SCHEMA);
    assert_eq!(obj.header().meta, to_json(&form));
}

// ------------------------------------------------------------- crosscheck

#[derive(Debug)]
struct Scaled<'a>(&'a RefKernel, f64);

impl LocalKernel for Scaled<'_> {
    fn needs(&self) -> &KernelNeeds {
        self.0.needs()
    }

    fn eval(&self, batch: &CellBatch, out: LocalOut) -> crate::Result<()> {
        let LocalOut::Matrix(d) = out else {
            unreachable!()
        };
        self.0.eval(batch, LocalOut::Matrix(d))?;
        d[0] *= self.1;
        Ok(())
    }
}

#[test]
fn crosscheck_rejects_a_kernel_that_differs() {
    let mut s = Symbols::new(2, 2);
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("k", 1, unit("m^2"));
    let f = parse_form("k*inner(grad(u), grad(v))*dx", &s).unwrap();
    let r = RefKernel::new(&f, &[0], OutKind::Matrix).unwrap();
    let tri = Tri::new([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
    let coefs = [CoefView {
        values: &[1.0; 3],
        grads: &[],
    }];
    let basis = [tri.basis(1)];
    let batch = CellBatch {
        items: Default::default(),
        n_cells: 1,
        n_qp: 3,
        qweights: &QW,
        basis: &basis,
        geom: tri.geom(),
        coeffs: &coefs,
        time: 0.0,
        minus: None,
        qp_state: None,
    };
    crosscheck(&r, &Scaled(&r, 1.0 + 1e-15), &batch, 1e-12).unwrap();
    let e = crosscheck(&r, &Scaled(&r, 1.001), &batch, 1e-12).unwrap_err();
    assert_eq!(e.code(), fem_ids::codes::FORM_KERNEL_MISMATCH);
    assert!(
        e.to_string().starts_with(
            "compiled kernel differs from the reference evaluator: max |difference| 9.99"
        ),
        "{e}"
    );
    assert!(
        e.to_string()
            .contains("at entry 0 (reference 1e0, compiled 1.001e0)"),
        "{e}"
    );
}

#[test]
fn evaluator_refuses_what_it_does_not_handle() {
    let form = parse_form(HEAT, &heat()).unwrap();
    assert_eq!(
        RefKernel::new(&form, &[0], OutKind::Matrix)
            .unwrap_err()
            .code(),
        fem_ids::codes::FORM_UNSUPPORTED
    );
    let mut s = Symbols::new(2, 2);
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("c", 1, unit("m^-2"))
        .coefficient("d", 1, unit("m^-1"));
    let f = parse_form("c*u*u*v*dx + inner(grad(u*u), grad(v))*dx", &s).unwrap();
    let g = parse_form("d*u*v*dS", &s).unwrap();
    assert!(
        RefKernel::new(&f, &[0], OutKind::Matrix)
            .unwrap_err()
            .to_string()
            .contains("take derivative() first")
    );
    assert!(
        RefKernel::new(&f, &[1], OutKind::Vector)
            .unwrap_err()
            .to_string()
            .contains("compound expressions")
    );
    assert!(
        RefKernel::new(&g, &[0], OutKind::Vector)
            .unwrap_err()
            .to_string()
            .contains("dS")
    );
}

#[test]
fn gamma_and_weights() {
    assert!((gamma(5.0) - 24.0).abs() < 1e-12);
    assert!((gamma(0.5) - std::f64::consts::PI.sqrt()).abs() < 1e-14);
    assert!((gamma(1.5) - 0.886_226_925_452_758).abs() < 1e-14);
    assert!((gamma(-0.5) + 2.0 * std::f64::consts::PI.sqrt()).abs() < 1e-13);
}

// ------------------------------------- batched tape, dS, qp_state, ops

/// Coefficients in a kernel's order: "u" from nodal values, the rest
/// constant.
fn coefs_in(k: &RefKernel, tri: &Tri, u: &[f64], bs: usize, c: f64) -> Vec<(Vec<f64>, Vec<f64>)> {
    k.needs()
        .coefficients
        .iter()
        .map(|n| {
            if n.name == "u" {
                tri.field(u, bs)
            } else {
                constant(c)
            }
        })
        .collect()
}

#[test]
fn a_batch_of_cells_gives_each_cell_its_own_matrix() {
    let mut s = Symbols::new(2, 2);
    s.trial("u", 2, unit("m"))
        .test("v", "u")
        .coefficient("mu", 1, unit("Pa"))
        .coefficient("lmbda", 1, unit("Pa"));
    let f = parse_form(
        "2*mu*inner(sym(grad(u)), sym(grad(v)))*dx + lmbda*div(u)*div(v)*dx",
        &s,
    )
    .unwrap();
    let k = RefKernel::new(&f, &all_terms(&f), OutKind::Matrix).unwrap();
    let t1 = Tri::new([[0.1, 0.2], [1.3, 0.1], [0.4, 0.9]]);
    let t2 = Tri::new([[0.0, 0.0], [2.0, 0.5], [-0.3, 1.1]]);
    let one = run(&k, &t1, &[constant(1.0), constant(2.0)], 2);
    let two = run(&k, &t2, &[constant(1.0), constant(2.0)], 2);
    let cat = |a: &[f64], b: &[f64]| [a, b].concat();
    let (x, detj, jinv) = (
        cat(&t1.x, &t2.x),
        cat(&t1.detj, &t2.detj),
        cat(&t1.jinv, &t2.jinv),
    );
    let cv = [vec![1.0; 6], vec![2.0; 6]];
    let coefs: Vec<CoefView> = cv
        .iter()
        .map(|v| CoefView {
            values: v,
            grads: &[],
        })
        .collect();
    let basis = [t1.basis(2)];
    let batch = CellBatch {
        items: Default::default(),
        n_cells: 2,
        n_qp: 3,
        qweights: &QW,
        basis: &basis,
        geom: GeomView {
            gdim: 2,
            dim: 2,
            x: &x,
            detj: &detj,
            jinv: &jinv,
            normal: &[],
            h: &[],
        },
        coeffs: &coefs,
        time: 0.0,
        minus: None,
        qp_state: None,
    };
    let mut out = vec![0.0; k.needs().out_len(&batch).unwrap()];
    k.eval(&batch, LocalOut::Matrix(&mut out)).unwrap();
    assert_eq!(out.len(), 72);
    for (a, b) in out.iter().zip(one.iter().chain(&two)) {
        assert!((a - b).abs() < 1e-13, "{a} vs {b}");
    }
}

/// Two P1 triangles sharing the edge (1,0)-(0,1): '+' = (0,0),(1,0),(0,1)
/// and '-' = (1,0),(0,1),(1,1), with a 2-point Gauss rule on the edge.
struct Facet {
    x: Vec<f64>,
    detj: Vec<f64>,
    normal: Vec<f64>,
    jinv_p: Vec<f64>,
    jinv_m: Vec<f64>,
    vals_p: Vec<f64>,
    vals_m: Vec<f64>,
    derivs: Vec<f64>,
}

const FW: [f64; 2] = [0.5, 0.5];

impl Facet {
    fn new() -> Facet {
        let g = 0.5 / 3f64.sqrt();
        let mut f = Facet {
            x: vec![],
            detj: vec![],
            normal: vec![],
            jinv_p: vec![],
            jinv_m: vec![],
            vals_p: vec![],
            vals_m: vec![],
            derivs: vec![],
        };
        for s in [0.5 - g, 0.5 + g] {
            f.x.extend([1.0 - s, s]);
            f.detj.push(2f64.sqrt());
            let r = 0.5f64.sqrt();
            f.normal.extend([r, r]);
            f.jinv_p.extend([1.0, 0.0, 0.0, 1.0]);
            // '-' map x = (1,0) + J xi with J = [[-1, 0], [1, 1]]; J^-1 = J.
            f.jinv_m.extend([-1.0, 0.0, 1.0, 1.0]);
            // '+' reference point = x; '-' reference point = (s, 0).
            let (xp, yp) = (1.0 - s, s);
            f.vals_p.extend([1.0 - xp - yp, xp, yp]);
            f.vals_m.extend([1.0 - s, s, 0.0]);
            f.derivs.extend([-1.0, -1.0, 1.0, 0.0, 0.0, 1.0]);
        }
        f
    }
}

#[test]
fn interior_facet_jump_and_avg() {
    let mut s = Symbols::new(2, 2);
    s.length_unit = Unit::ONE;
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("k", 1, Unit::ONE);
    let f = parse_form(
        "jump(u)*jump(v)*dS + inner(jump(grad(u)), n('+'))*avg(v)*dS + k('-')*avg(u)*avg(v)*dS + inner(grad(u('-')), n('-'))*v('+')*dS",
        &s,
    )
    .unwrap();
    let ks: Vec<RefKernel> = (0..4)
        .map(|t| RefKernel::new(&f, &[t], OutKind::Matrix).unwrap())
        .collect();
    let fc = Facet::new();
    let bp = [BasisView {
        ndofs: 3,
        block: 1,
        dim: 2,
        values: &fc.vals_p,
        derivs: &fc.derivs,
    }];
    let bm = [BasisView {
        ndofs: 3,
        block: 1,
        dim: 2,
        values: &fc.vals_m,
        derivs: &fc.derivs,
    }];
    let kp = [1.0; 2];
    let km = [3.0; 2];
    let eval = |k: &RefKernel| -> Vec<f64> {
        let cp: Vec<CoefView> = k
            .needs()
            .coefficients
            .iter()
            .map(|_| CoefView {
                values: &kp,
                grads: &[],
            })
            .collect();
        let cm: Vec<CoefView> = k
            .needs()
            .coefficients
            .iter()
            .map(|_| CoefView {
                values: &km,
                grads: &[],
            })
            .collect();
        let batch = CellBatch {
            items: Default::default(),
            n_cells: 1,
            n_qp: 2,
            qweights: &FW,
            basis: &bp,
            geom: GeomView {
                gdim: 2,
                dim: 2,
                x: &fc.x,
                detj: &fc.detj,
                jinv: &fc.jinv_p,
                normal: &fc.normal,
                h: &[],
            },
            coeffs: &cp,
            time: 0.0,
            minus: Some(SideView {
                basis: &bm,
                jinv: &fc.jinv_m,
                coeffs: &cm,
                h: &[],
            }),
            qp_state: None,
        };
        let mut out = vec![0.0; k.needs().out_len(&batch).unwrap()];
        k.eval(&batch, LocalOut::Matrix(&mut out)).unwrap();
        out
    };
    let mv = |m: &[f64], x: &[f64]| -> Vec<f64> {
        (0..6)
            .map(|i| (0..6).map(|j| m[i * 6 + j] * x[j]).sum())
            .collect()
    };
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    // A continuous linear field u = 1 + 2x + 3y: no jump in u or grad u.
    let u = |x: f64, y: f64| 1.0 + 2.0 * x + 3.0 * y;
    let cont = [
        u(0., 0.),
        u(1., 0.),
        u(0., 1.),
        u(1., 0.),
        u(0., 1.),
        u(1., 1.),
    ];
    let (m0, m1, m2, m3) = (eval(&ks[0]), eval(&ks[1]), eval(&ks[2]), eval(&ks[3]));
    assert_eq!(m0.len(), 36, "6 local dofs: '+' then '-'");
    for r in mv(&m0, &cont).iter().chain(&mv(&m1, &cont)) {
        assert!(r.abs() < 1e-13, "{r}");
    }
    // One on '+', zero on '-': the jump is 1 along the edge of length sqrt(2).
    let ind = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    assert!((dot(&ind, &mv(&m0, &ind)) - 2f64.sqrt()).abs() < 1e-13);
    // avg of ones = 1, k('-') = 3.
    let ones = [1.0; 6];
    assert!((dot(&ones, &mv(&m2, &ones)) - 3.0 * 2f64.sqrt()).abs() < 1e-13);
    // grad(u('-')) . n('-') = -(2, 3).(1, 1)/sqrt(2), against v('+') = 1.
    let lin_m = [0.0, 0.0, 0.0, u(1., 0.), u(0., 1.), u(1., 1.)];
    let got = dot(&ind, &mv(&m3, &lin_m));
    assert!((got + 5.0).abs() < 1e-13, "{got}");
    // Not restricted on dS, or restricted off it.
    let e = parse_form("u*v*dS", &s).unwrap();
    assert!(
        RefKernel::new(&e, &[0], OutKind::Matrix)
            .unwrap_err()
            .to_string()
            .contains("write u('+'), u('-'), jump(u) or avg(u)")
    );
    let e = parse_form("jump(u)*v*dx", &s).unwrap();
    assert_eq!(
        RefKernel::new(&e, &[0], OutKind::Matrix)
            .unwrap_err()
            .code(),
        fem_ids::codes::FORM_UNSUPPORTED
    );
}

#[test]
fn qp_state_is_written_at_every_point() {
    let mut s = Symbols::new(2, 2);
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("k", 1, unit("m^2"))
        .known("ep", Shape::Scalar, Unit::ONE);
    // The update expression is the factor in front of v.
    let f = parse_form("(sqrt(u*u + 1) + ep)*v*dx", &s).unwrap();
    let g = &f.graph;
    let NodeKind::Op(Op::Mul, args) = &g.node(f.terms[0].expr).kind else {
        panic!("product expected")
    };
    let expr = *args
        .iter()
        .find(|a| !matches!(g.node(**a).kind, NodeKind::Test(_)))
        .unwrap();
    let tri = Tri::new([[0.0, 0.0], [1.1, 0.2], [0.3, 0.8]]);
    let u = [0.3, -0.7, 1.9];
    let upd = RefKernel::qp_update(&f, "ep", expr).unwrap();
    assert_eq!(upd.needs().qp_state.as_ref().unwrap().name, "ep");
    let (uq, _) = tri.field(&u, 1);
    let check = |k: &RefKernel, out_len: usize| {
        let cs: Vec<(Vec<f64>, Vec<f64>)> = k
            .needs()
            .coefficients
            .iter()
            .map(|c| match c.name.as_str() {
                "u" => tri.field(&u, 1),
                "ep" => (vec![0.5; 3], vec![]),
                _ => constant(1.0),
            })
            .collect();
        let views: Vec<CoefView> = cs
            .iter()
            .map(|(v, g)| CoefView {
                values: v,
                grads: g,
            })
            .collect();
        let basis = [tri.basis(1)];
        let mut trial_copy = vec![0.0; 3];
        let mut out = vec![0.0; out_len];
        {
            let batch = CellBatch {
                items: Default::default(),
                n_cells: 1,
                n_qp: 3,
                qweights: &QW,
                basis: &basis,
                geom: tri.geom(),
                coeffs: &views,
                time: 0.0,
                minus: None,
                qp_state: Some(QpStateView::new(&mut trial_copy, 1)),
            };
            let o = match k.needs().out {
                OutKind::Matrix => LocalOut::Matrix(&mut out),
                _ => LocalOut::Scalar(&mut out),
            };
            k.eval(&batch, o).unwrap();
        }
        for q in 0..3 {
            let want = (uq[q] * uq[q] + 1.0).sqrt() + 0.5;
            assert!((trial_copy[q] - want).abs() < 1e-15);
        }
        out
    };
    assert!(check(&upd, 1).iter().all(|x| *x == 0.0));
    // A stiffness kernel that also updates the state: u is the current value there.
    let a = parse_form("k*inner(grad(u), grad(v))*dx", &s).unwrap();
    let k = RefKernel::new(&a, &[0], OutKind::Matrix)
        .unwrap()
        .with_qp_update(&f, "ep", expr)
        .unwrap();
    let m = check(&k, 9);
    assert!(
        (m[0]
            - run(
                &RefKernel::new(&a, &[0], OutKind::Matrix).unwrap(),
                &tri,
                &[constant(1.0)],
                1
            )[0])
            .abs()
            < 1e-14
    );
}

/// x^3 per point, as a module would compute it.
struct Cube;

impl OpEval for Cube {
    fn eval(&self, n: usize, args: &[&[f64]], out: &mut [f64]) -> crate::Result<()> {
        for p in 0..n {
            out[p] = args[0][p].powi(3);
        }
        Ok(())
    }
}

#[test]
fn module_operators_run_in_batches_and_allow_fd_gives_a_jacobian() {
    let mut s = Symbols::new(2, 2);
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("c", 1, unit("m^-2"));
    let one = FieldInfo {
        shape: Shape::Scalar,
        unit: Unit::ONE,
    };
    s.op(OpSig {
        name: "ext.mod.cube".into(),
        id: "mod:cube".into(),
        class: "space".into(),
        args: vec![one.clone()],
        result: one,
        linear: false,
        derivative: None,
        allow_fd: true,
    });
    let fe = parse_form("c*ext.mod.cube(u)*v*dx", &s).unwrap();
    let fb = parse_form("c*u*u*u*v*dx", &s).unwrap();
    let tri = Tri::new([[0.0, 0.0], [1.1, 0.2], [0.3, 0.8]]);
    let u = [0.3, -0.7, 1.9];
    let re = RefKernel::new(&fe, &[0], OutKind::Vector).unwrap();
    assert_eq!(re.needs().ext_ops, ["ext.mod.cube"]);
    let e = run_try(&re, &tri, &coefs_in(&re, &tri, &u, 1, 1.3)).unwrap_err();
    assert_eq!(e.code(), fem_ids::codes::FORM_UNSUPPORTED);
    assert!(e.to_string().contains("no evaluation service"), "{e}");
    let re = re.with_op("ext.mod.cube", Arc::new(Cube));
    let rb = RefKernel::new(&fb, &[0], OutKind::Vector).unwrap();
    let a = run(&re, &tri, &coefs_in(&re, &tri, &u, 1, 1.3), 1);
    let b = run(&rb, &tri, &coefs_in(&rb, &tri, &u, 1, 1.3), 1);
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-14);
    }
    // No derivative declared, allow_fd set: a central difference.
    let je = derivative(&fe, "u").unwrap();
    assert_eq!(je.text(), "c*fd[ext.mod.cube, 1](u, u)*v*dx");
    assert_eq!(from_json(&to_json(&je), &s).unwrap().graph, je.graph);
    let jb = derivative(&fb, "u").unwrap();
    let ke = RefKernel::new(&je, &[0], OutKind::Matrix)
        .unwrap()
        .with_op("ext.mod.cube", Arc::new(Cube));
    let kb = RefKernel::new(&jb, &all_terms(&jb), OutKind::Matrix).unwrap();
    let a = run(&ke, &tri, &coefs_in(&ke, &tri, &u, 1, 1.3), 1);
    let b = run(&kb, &tri, &coefs_in(&kb, &tri, &u, 1, 1.3), 1);
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-8 * (1.0 + y.abs()), "{x} vs {y}");
    }
    // The fd node is refused for an operator without allow_fd.
    let mut s2 = s.clone();
    s2.ops.get_mut("ext.mod.cube").unwrap().allow_fd = false;
    assert_eq!(
        from_json(&to_json(&je), &s2).unwrap_err().code(),
        fem_ids::codes::FORM_NO_DERIVATIVE
    );
    assert_eq!(
        derivative(&parse_form("c*ext.mod.cube(u)*v*dx", &s2).unwrap(), "u")
            .unwrap_err()
            .code(),
        fem_ids::codes::FORM_NO_DERIVATIVE
    );
}

fn run_try(
    k: &dyn LocalKernel,
    tri: &Tri,
    coefs: &[(Vec<f64>, Vec<f64>)],
) -> crate::Result<Vec<f64>> {
    let views: Vec<CoefView> = coefs
        .iter()
        .map(|(v, g)| CoefView {
            values: v,
            grads: g,
        })
        .collect();
    let basis: Vec<BasisView> = k.needs().fields.iter().map(|_| tri.basis(1)).collect();
    let batch = CellBatch {
        items: Default::default(),
        n_cells: 1,
        n_qp: 3,
        qweights: &QW,
        basis: &basis,
        geom: tri.geom(),
        coeffs: &views,
        time: 0.0,
        minus: None,
        qp_state: None,
    };
    let mut out = vec![0.0; k.needs().out_len(&batch)?];
    k.eval(&batch, LocalOut::Vector(&mut out))?;
    Ok(out)
}

#[test]
fn symmetry_is_seen_in_the_integrand() {
    let mut s = Symbols::new(2, 2);
    s.dimensionless_time();
    s.length_unit = Unit::ONE;
    s.trial("u", 2, Unit::ONE).test("v", "u");
    s.trial("p", 1, Unit::ONE).test("q", "p");
    s.coefficient("b", 2, Unit::ONE);
    s.coefficient_shape("k", Shape::Matrix(2, 2), Unit::ONE);
    let fields = [("u".to_string(), 2), ("p".to_string(), 1)];
    let check = |text: &str, k: [f64; 4]| {
        let f = parse_form(text, &s).unwrap();
        let value = |n: &str, _: &[f64], out: &mut [f64]| {
            match n {
                "k" => out.copy_from_slice(&k),
                "b" => out.copy_from_slice(&[1.0, 2.0]),
                _ => return false,
            }
            true
        };
        crate::symmetric(&[&f], &fields, (2, 2), &value)
    };
    let id = [2.0, 0.5, 0.5, 1.0];
    let stokes = "inner(grad(u), grad(v))*dx - p*div(v)*dx";
    // The signs of the two coupling blocks decide.
    assert_eq!(check(&format!("{stokes} - q*div(u)*dx"), id), Some(true));
    assert_eq!(check(&format!("{stokes} + q*div(u)*dx"), id), Some(false));
    let diffusion = "dot(dot(k, grad(p)), grad(q))*dx";
    assert_eq!(check(diffusion, id), Some(true));
    assert_eq!(check(diffusion, [1.0, 1.0, 0.0, 1.0]), Some(false));
    assert_eq!(check("dot(b, grad(p))*q*dx", id), Some(false));
    // The matrix of a nonlinear form at a state: it has a potential or not.
    assert_eq!(check("p^3*q*dx", id), Some(true));
    assert_eq!(check("(1 + p^2)*dot(grad(p), grad(q))*dx", id), Some(false));
    // Interior penalty, symmetric and not.
    let jump = |sign: &str| {
        format!(
            "-dot(avg(grad(p)), n('+'))*jump(q)*dS {sign} dot(avg(grad(q)), n('+'))*jump(p)*dS + jump(p)*jump(q)*dS"
        )
    };
    assert_eq!(check(&jump("-"), id), Some(true));
    assert_eq!(check(&jump("+"), id), Some(false));
}

#[test]
fn signs_stand_for_operators() {
    let mut s = Symbols::new(3, 3);
    s.trial("u", 3, Unit::ONE).test("v", "u");
    s.trial("p", 1, Unit::ONE).test("q", "p");
    let same = |a: &str, b: &str| {
        let text = |x: &str| {
            parse_form(x, &s)
                .unwrap_or_else(|e| panic!("{x}: {e}"))
                .text()
        };
        assert_eq!(text(a), text(b), "{a}");
    };
    same("∇p·∇q*dx", "dot(grad(p), grad(q))*dx");
    same("∇u:∇v*dx", "inner(grad(u), grad(v))*dx");
    same("∇·u*q*dx", "div(u)*q*dx");
    same("(∇×u)·(∇×v)*dx", "dot(curl(u), curl(v))*dx");
    same("∇u.T:∇v*dx", "inner(grad(u).T, grad(v))*dx");
    same(
        "(∇p ⊗ ∇q):Identity(3)*dx",
        "inner(outer(grad(p), grad(q)), Identity(3))*dx",
    );
    same("-∇p⋅∇q*p^2*dx", "dot(-grad(p), grad(q))*p^2*dx");
    s.alias("Δ", "div").alias("eps", "sym");
    let f = parse_form("Δ∇p*q*dx + eps(∇u):∇v*dx", &s);
    let f = f.map(|f| f.text());
    assert_eq!(
        f.unwrap(),
        "div(grad(p))*q*dx + inner(sym(grad(u)), grad(v))*dx"
    );
    let e = parse_form("∂(p)*q*dx", &s).unwrap_err();
    assert!(e.to_string().contains("unknown operator '∂'"), "{e}");
    assert!(is_sign("Δ") && !is_sign("∇") && !is_sign("·") && !is_sign("ab") && !is_sign("β"));
}

/// Found by fuzzing: two signs cancel after the sum was split into terms, so
/// that a term is itself a sum.
#[test]
fn a_term_that_is_a_sum_keeps_its_parentheses() {
    let s = heat();
    let form = parse_form("f*v*dx - (-(f*v + f*v))*dx", &s).unwrap();
    let text = form.text();
    assert_eq!(text, "f*v*dx + (f*v + f*v)*dx");
    assert_eq!(parse_form(&text, &s).unwrap(), form);
}

/// Found by fuzzing: such a number was read as infinity.
#[test]
fn a_number_beyond_a_float_is_refused() {
    let e = parse_form("1e400*f*v*dx", &heat()).unwrap_err().to_string();
    assert!(e.contains("'1e400' is too large"), "{e}");
}
