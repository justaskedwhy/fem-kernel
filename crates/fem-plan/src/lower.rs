//! Phase 4, Lower: the weak form into a graph, its TimeSystem and its
//! Jacobian (fem-form, D-028, D-030, D-033), with the coefficients and
//! initial-condition rules (D-036).

use std::collections::BTreeMap;
use std::sync::Arc;

use fem_form::{
    DepSet, OpSig, Shape, Symbols, TimeAtom, TimeSystem, WeakForm, derivative, parse_form,
    split_time,
};
use fem_host::Registry;
use fem_ids::codes;
use fem_schema::generated::problem::{
    Eigen, EquationsWeakForm, FieldComponents, FieldComponentsString, FieldKind, ProblemFile,
    ProblemFileCoefficientsValue, SpaceComponents, SpaceComponentsString,
};
use fem_units::Unit;

use crate::diag::Diags;
use crate::rewrite::Rewriter;
use crate::units::{UnitCtx, Val};

/// Names a weak form may use for the test function of its field: `v`, then
/// `w` and `q`, leaving out the names of fields and coefficients.
const TEST_NAMES: [&str; 3] = ["v", "w", "q"];

/// The element the kernel has built in.
pub const LAGRANGE: &str = "fem.ref.lagrange";

/// An unknown field.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldDef {
    /// Its name.
    pub name: String,
    /// Components (1 = scalar).
    pub ncomp: usize,
    /// Polynomial degree.
    pub degree: u8,
    /// Unit.
    pub unit: Unit,
}

/// One equation: the row of one field, or the whole system when
/// `weak_form` is a single string.
#[derive(Clone, Debug)]
pub struct Equation {
    /// Key in `weak_form`; empty for a single string.
    pub key: String,
    /// The form (residual convention: form = 0).
    pub form: WeakForm,
    /// Its time structure.
    pub time: TimeSystem,
}

/// The lowered equations.
#[derive(Clone, Debug)]
pub struct Forms {
    /// The unknowns, by name.
    pub fields: Vec<FieldDef>,
    /// The equations.
    pub eqs: Vec<Equation>,
    /// Time-derivative orders in the system, highest first.
    pub orders: Vec<f64>,
    /// Highest time-derivative order (0 = stationary).
    pub max_order: f64,
    /// True when the rhs part depends on the unknowns.
    pub nonlinear: bool,
    /// Coefficient values by name, one per component.
    pub coeffs: Coeffs,
    /// True for an eigenvalue problem `K x = lambda M x` (D-126). Its one
    /// equation holds K and M as the atoms of order 0 and 1, so that they
    /// are assembled under the names they have in a time problem.
    pub eigen: bool,
    /// Names for terms modules write (`core.assemble.term`): the test
    /// function of a field is `v_<field>`, and `v` when there is one field.
    pub symbols: Symbols,
}

impl Forms {
    /// Every measure the equations integrate over.
    pub fn measures(&self) -> impl Iterator<Item = &fem_form::Measure> {
        self.eqs.iter().flat_map(|e| {
            let atoms = e.time.atoms.iter().map(|a| &a.form);
            let dens = e.time.densities.iter().map(|a| &a.form);
            let all = atoms.chain(dens).chain(&e.time.rhs).chain([&e.form]);
            all.flat_map(|f| f.terms.iter().map(|t| &t.measure))
        })
    }

    /// True when some term has a distributed order.
    pub fn has_densities(&self) -> bool {
        self.eqs.iter().any(|e| !e.time.densities.is_empty())
    }

    /// True when the unknowns have time derivatives.
    pub fn transient(&self) -> bool {
        self.max_order > 0.0 || self.has_densities()
    }

    /// True when a time loop solves the problem.
    pub fn stepped(&self) -> bool {
        self.transient() && !self.eigen
    }

    /// The highest time derivative taken of one field.
    pub fn time_order(&self, field: &str) -> f64 {
        let of = |f: &WeakForm| derivative(f, field).is_ok_and(|d| !d.terms.is_empty());
        let atoms = self.eqs.iter().flat_map(|e| &e.time.atoms);
        let atoms = atoms.filter(|a| of(&a.form)).map(|a| a.order);
        let dens = self.eqs.iter().flat_map(|e| &e.time.densities);
        let dens = dens.filter(|a| of(&a.form)).map(|a| a.range.1);
        atoms.chain(dens).fold(0.0, f64::max)
    }

    /// Only M, C and K (D-033).
    pub fn classical(&self) -> bool {
        !self.has_densities() && self.orders.iter().all(|o| [0.0, 1.0, 2.0].contains(o))
    }

    /// The operator name of the atoms of one order: M (the highest), C, K,
    /// or `atom<i>` outside the classical view.
    pub fn op_name(&self, order: f64) -> String {
        if self.classical() {
            let name = if order == 0.0 {
                "K"
            } else if order == self.max_order {
                "M"
            } else {
                "C"
            };
            return name.into();
        }
        let i = self.orders.iter().position(|o| *o == order).unwrap_or(0);
        format!("atom{i}")
    }

    /// State vectors a step carries: u, u', ... (D-036).
    pub fn states(&self) -> usize {
        (self.max_order.ceil() as usize).max(1)
    }

    /// The equations as text.
    pub fn text(&self) -> String {
        if let (true, [e]) = (self.eigen, &self.eqs[..]) {
            let of = |i: usize| e.time.atoms[i].form.text();
            return format!("a: {}; b: {}", of(1), of(0));
        }
        let one = |e: &Equation| {
            if e.key.is_empty() {
                e.form.text()
            } else {
                format!("{}: {}", e.key, e.form.text())
            }
        };
        self.eqs.iter().map(one).collect::<Vec<_>>().join("; ")
    }

    /// Unit of the equations when they all share one, else 1.
    pub fn unit(&self) -> Unit {
        common(self.eqs.iter().map(|e| e.form.unit))
    }

    /// Unit of the eigenvalues: that of K over that of M.
    pub fn eigen_unit(&self) -> Option<Unit> {
        match (self.eigen, self.eqs.first().map(|e| &e.time.atoms[..])) {
            (true, Some([m, k])) => k.form.unit.div(m.form.unit).ok(),
            _ => None,
        }
    }

    /// Unit of the state vector when all fields share one, else 1.
    pub fn state_unit(&self) -> Unit {
        common(self.fields.iter().map(|f| f.unit))
    }
}

fn common(mut units: impl Iterator<Item = Unit>) -> Unit {
    let first = units.next().unwrap_or(Unit::ONE);
    if units.all(|u| u == first) {
        first
    } else {
        Unit::ONE
    }
}

/// The unknown fields, from `[fields]`, by name.
pub fn field_defs(doc: &ProblemFile, ucx: &UnitCtx, gdim: u8, d: &mut Diags) -> Vec<FieldDef> {
    let mut names: Vec<&String> = doc.fields.keys().collect();
    names.sort();
    if names.is_empty() {
        d.error(
            codes::PLAN_PROBLEM,
            "fields",
            "the problem has no [fields.<name>] table",
        );
    }
    let mut out = Vec::new();
    for n in names {
        if matches!(
            doc.fields[n].kind,
            Some(FieldKind::Aux) | Some(FieldKind::QpState)
        ) {
            d.error(
                codes::PLAN_PROBLEM,
                &format!("fields.{n}.kind"),
                "aux and qp_state fields are not run by this kernel build",
            );
        } else {
            out.push(field_def(doc, ucx, n, gdim, d));
        }
    }
    out
}

fn field_def(doc: &ProblemFile, ucx: &UnitCtx, name: &str, gdim: u8, d: &mut Diags) -> FieldDef {
    let f = &doc.fields[name];
    let p = format!("fields.{name}");
    let sp = &f.space;
    if !sp.mixed.is_empty() {
        d.error(
            codes::PLAN_PROBLEM,
            &format!("{p}.space.mixed"),
            "mixed spaces are not run by this kernel build: give each unknown its own [fields.<name>] table (the spaces of the fields may differ, e.g. degree 2 and 1 for Taylor-Hood)",
        );
    }
    let from_space = sp.components.map(|c| match c {
        SpaceComponents::Integer(n) => n.get() as usize,
        SpaceComponents::String(SpaceComponentsString::Vector) => gdim as usize,
        SpaceComponents::String(_) => 1,
    });
    let from_field = f.components.as_ref().map(|c| match c {
        FieldComponents::Integer(n) => n.get() as usize,
        FieldComponents::String(FieldComponentsString::Vector) => gdim as usize,
        FieldComponents::String(_) => 1,
    });
    let builtin = sp
        .element
        .as_ref()
        .is_none_or(|e| e.as_str().split('@').next() == Some(LAGRANGE));
    let degree = sp.degree.unwrap_or(1);
    if builtin && !(1..=4).contains(&degree) || degree > 20 {
        d.error(
            codes::PLAN_PROBLEM,
            &format!("{p}.space.degree"),
            "Lagrange degree must be 1 to 4",
        );
    }
    let unit = match &f.units {
        Some(u) => ucx.unit(u).unwrap_or_else(|e| {
            d.error(codes::UNITS_SYNTAX, &format!("{p}.units"), e);
            Unit::ONE
        }),
        None => {
            if ucx.check != crate::units::Check::Off && !ucx.nondimensional {
                d.error(
                    codes::UNITS_MISSING,
                    &p,
                    format!("field {name} has no units (D-015); write units = \"1\" for a dimensionless field"),
                );
            }
            Unit::ONE
        }
    };
    FieldDef {
        name: name.into(),
        ncomp: from_field.or(from_space).unwrap_or(1),
        degree: degree.min(20) as u8,
        unit,
    }
}

/// Module operators of every installed module (D-032).
pub fn module_ops(reg: &Registry, ucx: &UnitCtx) -> Vec<OpSig> {
    let shape = |s: &str| -> Shape {
        let s = s.trim();
        let nums: Vec<u8> = s
            .trim_start_matches(|c: char| c.is_alphabetic())
            .trim_matches(|c| c == '(' || c == ')')
            .split(',')
            .filter_map(|x| x.trim().parse().ok())
            .collect();
        match (s.split('(').next().unwrap_or(s), nums.as_slice()) {
            ("vector", [n]) => Shape::Vector(*n),
            ("matrix", [r, c]) => Shape::Matrix(*r, *c),
            _ => Shape::Scalar,
        }
    };
    let info = |a: &fem_schema::generated::manifest::OperatorArg| fem_form::FieldInfo {
        shape: shape(a.shape.as_str()),
        unit: ucx.unit(&a.units).unwrap_or(Unit::ONE),
    };
    let mut out = Vec::new();
    for m in reg.modules() {
        let Some(p) = &m.manifest.provides else {
            continue;
        };
        for op in &p.operator {
            out.push(OpSig {
                name: op.name.to_string(),
                args: op.args.iter().map(info).collect(),
                result: info(&op.result),
                linear: op.linear.unwrap_or(false),
                derivative: op.derivative.as_ref().map(|d| d.to_string()),
                allow_fd: op.allow_fd.unwrap_or(false),
            });
        }
    }
    out
}

/// Coefficients by name: the shape and the entries, row after row.
pub type Coeffs = BTreeMap<String, (Shape, Vec<Val>)>;

/// Coefficient values from `[coefficients]`.
pub fn coefficients(doc: &ProblemFile, ucx: &UnitCtx, d: &mut Diags) -> Coeffs {
    let mut out = BTreeMap::new();
    let mut names: Vec<&String> = doc.coefficients.keys().collect();
    names.sort();
    for n in names {
        let p = format!("coefficients.{n}");
        match &doc.coefficients[n] {
            ProblemFileCoefficientsValue::Value(v) => match ucx.shaped(v) {
                Ok(v) => {
                    out.insert(n.clone(), v);
                }
                Err(e) => {
                    d.error(codes::PLAN_PROBLEM, &p, e);
                }
            },
            ProblemFileCoefficientsValue::Object { of, .. } => {
                d.error(
                    codes::PLAN_PROBLEM,
                    &p,
                    format!(
                        "order-weight coefficients (of = \"{of}\") are not run by this kernel build"
                    ),
                );
            }
        }
    }
    out
}

/// What a weak form may name besides the fields and coefficients.
#[derive(Clone, Debug, Default)]
pub struct Names {
    /// Module operators (D-032).
    pub ops: Vec<OpSig>,
    /// Macros of the problem file and the modules.
    pub macros: Vec<(String, String)>,
    /// The form_transform modules (D-028).
    pub rewriter: Option<Arc<Rewriter>>,
}

impl Names {
    /// The form after the form_transform modules.
    fn rewrite(&self, f: WeakForm, sym: &Symbols, at: &str, d: &mut Diags) -> Option<WeakForm> {
        let Some(r) = &self.rewriter else {
            return Some(f);
        };
        match r.apply(f, sym) {
            Ok(f) => Some(f),
            Err((slot, e)) => {
                d.object(&e, &slot);
                d.error(
                    codes::PLAN_PROBLEM,
                    at,
                    format!("{slot} could not rewrite this"),
                );
                None
            }
        }
    }
}

/// One equation as written: its key, its text, and the test functions'
/// names with their fields.
type Row = (String, String, Vec<(String, String)>);

/// Phase 4 for one dimension pair.
#[allow(clippy::too_many_arguments)]
pub fn lower(
    doc: &ProblemFile,
    ucx: &UnitCtx,
    fields: &[FieldDef],
    coeffs: &Coeffs,
    names: &Names,
    dim: u8,
    gdim: u8,
    d: &mut Diags,
) -> Option<Forms> {
    match (&doc.equations, &doc.eigen) {
        (None, None) => {
            d.error(
                codes::PLAN_PROBLEM,
                "equations",
                "the problem has no [equations] weak_form (or [eigen] table)",
            );
            return None;
        }
        (Some(_), Some(_)) => {
            d.error(
                codes::PLAN_PROBLEM,
                "eigen",
                "a problem has either [equations] or [eigen], not both",
            );
            return None;
        }
        _ => {}
    }
    let mut base = Symbols::new(dim, gdim);
    base.length_unit = ucx.length_unit();
    if ucx.time_scale.is_some() || ucx.nondimensional {
        base.dimensionless_time();
    }
    for f in fields {
        base.trial(&f.name, f.ncomp, f.unit);
    }
    for (n, (shape, v)) in coeffs {
        base.coefficient_shape(n, *shape, v[0].unit());
    }
    for def in doc.equations.iter().flat_map(|e| &e.define) {
        base.define(def);
    }
    for op in &names.ops {
        base.op(op.clone());
    }
    for (k, v) in &names.macros {
        if let Err(e) = base.macro_def(&format!("{k} := {v}")) {
            d.error(codes::FORM_PARSE, &format!("macros.{k}"), e.to_string());
        }
    }
    // (key, text, test function -> field) of each equation.
    let taken = |n: &str| fields.iter().any(|f| f.name == n) || coeffs.contains_key(n);
    let free: Vec<&str> = TEST_NAMES.into_iter().filter(|n| !taken(n)).collect();
    // The test functions of a form for all fields.
    let all_tests = || -> Vec<(String, String)> {
        match fields {
            [f] => free
                .iter()
                .take(1)
                .map(|t| (t.to_string(), f.name.clone()))
                .collect(),
            _ => fields
                .iter()
                .map(|f| (format!("v_{}", f.name), f.name.clone()))
                .collect(),
        }
    };
    let mut rows: Vec<Row> = Vec::new();
    match doc.equations.as_ref().map(|e| &e.weak_form) {
        None => {}
        Some(EquationsWeakForm::String(s)) => {
            rows.push((String::new(), s.clone(), all_tests()));
        }
        Some(EquationsWeakForm::Object(m)) => {
            for f in fields {
                match m.get(&f.name) {
                    Some(s) => {
                        let tests = free
                            .iter()
                            .map(|t| (t.to_string(), f.name.clone()))
                            .collect();
                        rows.push((f.name.clone(), s.clone(), tests));
                    }
                    None => {
                        d.error(
                            codes::PLAN_PROBLEM,
                            "equations.weak_form",
                            format!("no equation for the field {}", f.name),
                        );
                    }
                }
            }
            let mut extra: Vec<&String> = m
                .keys()
                .filter(|k| !fields.iter().any(|f| f.name == **k))
                .collect();
            extra.sort();
            for k in extra {
                d.error(
                    codes::PLAN_PROBLEM,
                    &format!("equations.weak_form.{k}"),
                    format!("{k} is not an unknown field"),
                );
            }
        }
    }
    let mut eqs = Vec::new();
    for (key, text, tests) in rows {
        let at = if key.is_empty() {
            "equations.weak_form".to_string()
        } else {
            format!("equations.weak_form.{key}")
        };
        let mut sym = base.clone();
        for (t, f) in &tests {
            sym.test(t, f);
        }
        let form = match parse_form(&text, &sym) {
            Ok(f) => f,
            Err(e) => {
                d.error(e.code(), &at, e.to_string());
                continue;
            }
        };
        let Some(form) = names.rewrite(form, &sym, &at, d) else {
            continue;
        };
        match split_time(&form) {
            Ok(time) => eqs.push(Equation { key, form, time }),
            Err(e) => {
                d.error(e.code(), &at, e.to_string());
            }
        }
    }
    if let Some(e) = &doc.eigen {
        let mut sym = base.clone();
        for (t, f) in all_tests() {
            sym.test(&t, &f);
        }
        eqs.extend(eigen_forms(e, &sym, names, d));
    }
    if eqs.is_empty() || d.has_errors() {
        return None;
    }
    let mut orders: Vec<f64> = eqs
        .iter()
        .flat_map(|e| e.time.atoms.iter().map(|a| a.order))
        .collect();
    orders.sort_by(|a, b| b.total_cmp(a));
    orders.dedup();
    let nonlinear = eqs.iter().filter_map(|e| e.time.rhs.as_ref()).any(|r| {
        r.terms
            .iter()
            .any(|t| r.graph.node(t.expr).deps.has(DepSet::TRIAL))
    });
    for f in fields {
        base.test(&format!("v_{}", f.name), &f.name);
    }
    if let ([f], Some(v)) = (fields, free.first()) {
        base.test(v, &f.name);
    }
    Some(Forms {
        symbols: base,
        fields: fields.to_vec(),
        eqs,
        max_order: orders.first().copied().unwrap_or(0.0),
        orders,
        nonlinear,
        coeffs: coeffs.clone(),
        eigen: doc.eigen.is_some(),
    })
}

/// The two forms of `[eigen]` as one equation, see [`Forms::eigen`].
fn eigen_forms(e: &Eigen, sym: &Symbols, names: &Names, d: &mut Diags) -> Option<Equation> {
    let mut one = |key: &str, text: &str| -> Option<(WeakForm, TimeAtom)> {
        let at = format!("eigen.{key}");
        let form = match parse_form(text, sym) {
            Ok(f) => names.rewrite(f, sym, &at, d)?,
            Err(e) => {
                d.error(e.code(), &at, e.to_string());
                return None;
            }
        };
        let split = split_time(&form).map(|t| (t, form));
        let (time, form) = match split {
            Ok(x) => x,
            Err(e) => {
                d.error(e.code(), &at, e.to_string());
                return None;
            }
        };
        match (&time.atoms[..], &time.rhs, time.densities.is_empty()) {
            ([a], None, true) if a.order == 0.0 => Some((form, a.clone())),
            _ => {
                d.error(
                    codes::PLAN_PROBLEM,
                    &at,
                    "every term of an [eigen] form must be linear in the unknown and in the test function, without time derivatives and without coefficients that change with t",
                );
                None
            }
        }
    };
    let (a, b) = (one("a", &e.a), one("b", &e.b));
    let ((form, k), (_, mut m)) = (a?, b?);
    m.order = 1.0;
    Some(Equation {
        key: String::new(),
        form,
        time: TimeSystem {
            atoms: vec![m, k],
            densities: vec![],
            rhs: None,
            rhs_terms: vec![],
            classical: None,
        },
    })
}

/// The equations' derivative along each field, as text (plan.json).
pub fn jacobian_text(forms: &Forms) -> Vec<String> {
    let mut out = Vec::new();
    for e in &forms.eqs {
        for f in &forms.fields {
            if let Ok(j) = derivative(&e.form, &f.name) {
                if !j.terms.is_empty() {
                    out.push(j.text());
                }
            }
        }
    }
    out
}
