//! Phase 4, Lower: the weak form into a graph, its TimeSystem and its
//! Jacobian (fem-form, D-028, D-030, D-033), with the coefficients and
//! initial-condition rules (D-036).

use std::collections::BTreeMap;

use fem_form::{OpSig, Shape, Symbols, TimeSystem, WeakForm, derivative, parse_form, split_time};
use fem_host::Registry;
use fem_ids::codes;
use fem_schema::generated::problem::{
    EquationsWeakForm, FieldComponents, FieldComponentsString, FieldKind, ProblemFile,
    ProblemFileCoefficientsValue, SpaceComponents, SpaceComponentsString,
};
use fem_units::Unit;

use crate::diag::Diags;
use crate::units::{UnitCtx, Val};

/// The test function of the single unknown field (filled detail: the
/// schema's examples name it `v`; `w` when the field itself is `v`).
pub fn test_name(field: &str) -> &'static str {
    if field == "v" { "w" } else { "v" }
}

/// The unknown field.
#[derive(Clone, Debug)]
pub struct FieldDef {
    /// Its name.
    pub name: String,
    /// Components (1 = scalar).
    pub ncomp: usize,
    /// Lagrange degree.
    pub degree: u8,
    /// Unit.
    pub unit: Unit,
}

/// The lowered equations.
#[derive(Clone, Debug)]
pub struct Forms {
    /// The unknown.
    pub field: FieldDef,
    /// The whole form (residual convention: form = 0).
    pub form: WeakForm,
    /// Its time structure.
    pub time: TimeSystem,
    /// d form / d field, when some term is nonlinear or the stationary
    /// Newton needs it.
    pub jacobian: WeakForm,
    /// Highest time-derivative order (0 = stationary).
    pub max_order: f64,
    /// True when the rhs part depends on the unknown.
    pub nonlinear: bool,
    /// Coefficient values by name.
    pub coeffs: BTreeMap<String, Val>,
    /// The weak-form text as written.
    pub text: String,
}

/// The field, from `[fields]` (one unknown field in M3).
pub fn field_def(doc: &ProblemFile, ucx: &UnitCtx, gdim: u8, d: &mut Diags) -> Option<FieldDef> {
    let mut names: Vec<&String> = doc.fields.keys().collect();
    names.sort();
    if names.is_empty() {
        d.error(
            codes::PLAN_PROBLEM,
            "fields",
            "the problem has no [fields.<name>] table",
        );
        return None;
    }
    let mut unknown = Vec::new();
    for n in &names {
        let f = &doc.fields[*n];
        let p = format!("fields.{n}");
        match f.kind {
            Some(FieldKind::Aux) | Some(FieldKind::QpState) => {
                d.error(
                    codes::PLAN_PROBLEM,
                    &format!("{p}.kind"),
                    "aux and qp_state fields are not run yet (M4 reference modules)",
                );
            }
            _ => unknown.push(*n),
        }
    }
    if unknown.len() > 1 {
        d.error(
            codes::PLAN_PROBLEM,
            "fields",
            format!(
                "this kernel build runs one unknown field; the problem has {} ({}): mixed and multi-field problems come with the M4 reference modules",
                unknown.len(),
                unknown.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
            ),
        );
        return None;
    }
    let name = unknown.first()?.to_string();
    let f = &doc.fields[&name];
    let p = format!("fields.{name}");
    let sp = &f.space;
    if !sp.mixed.is_empty() {
        d.error(
            codes::PLAN_PROBLEM,
            &format!("{p}.space.mixed"),
            "mixed spaces come with the M4 reference modules",
        );
    }
    for (what, r) in [
        ("function_space", &sp.function_space),
        ("quadrature", &sp.quadrature),
    ] {
        if r.is_some() {
            d.error(
                codes::PLAN_PROBLEM,
                &format!("{p}.space.{what}"),
                format!("{what} modules are planned in M4; leave it out to use the kernel default"),
            );
        }
    }
    if let Some(e) = &sp.element {
        let id = e.as_str().split('@').next().unwrap_or_default();
        if id != "fem.ref.lagrange" {
            d.error(
                codes::PLAN_PROBLEM,
                &format!("{p}.space.element"),
                format!("element modules are planned in M4; only the kernel's built-in Lagrange (fem.ref.lagrange) runs now, not {id}"),
            );
        }
    }
    let comps = |c: Option<usize>| c.unwrap_or(1);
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
    let ncomp = comps(from_field.or(from_space));
    let degree = sp.degree.unwrap_or(1);
    if !(1..=4).contains(&degree) {
        d.error(
            codes::PLAN_PROBLEM,
            &format!("{p}.space.degree"),
            "Lagrange degree must be 1 to 4",
        );
    }
    let unit = match &f.units {
        Some(u) => match ucx.unit(u) {
            Ok(u) => u,
            Err(e) => {
                d.error(codes::UNITS_SYNTAX, &format!("{p}.units"), e);
                Unit::ONE
            }
        },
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
    Some(FieldDef {
        name,
        ncomp,
        degree: degree as u8,
        unit,
    })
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

/// Coefficient values from `[coefficients]`.
pub fn coefficients(doc: &ProblemFile, ucx: &UnitCtx, d: &mut Diags) -> BTreeMap<String, Val> {
    let mut out = BTreeMap::new();
    let mut names: Vec<&String> = doc.coefficients.keys().collect();
    names.sort();
    for n in names {
        let p = format!("coefficients.{n}");
        match &doc.coefficients[n] {
            ProblemFileCoefficientsValue::Value(v) => match ucx.value(v) {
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
                    format!("order-weight coefficients (of = \"{of}\") need a distributed-order integrator (M4)"),
                );
            }
        }
    }
    out
}

/// Phase 4 for one dimension pair. `ops` are the module operators.
#[allow(clippy::too_many_arguments)]
pub fn lower(
    doc: &ProblemFile,
    ucx: &UnitCtx,
    field: &FieldDef,
    coeffs: &BTreeMap<String, Val>,
    ops: &[OpSig],
    macros: &[(String, String)],
    dim: u8,
    gdim: u8,
    d: &mut Diags,
) -> Option<Forms> {
    let Some(eq) = &doc.equations else {
        d.error(
            codes::PLAN_PROBLEM,
            "equations",
            "the problem has no [equations] weak_form",
        );
        return None;
    };
    let text = match &eq.weak_form {
        EquationsWeakForm::String(s) => s.clone(),
        EquationsWeakForm::Object(m) => {
            if m.len() == 1 && m.contains_key(&field.name) {
                m[&field.name].clone()
            } else {
                d.error(
                    codes::PLAN_PROBLEM,
                    "equations.weak_form",
                    "one weak form per field is for mixed problems (M4); write weak_form as one string",
                );
                return None;
            }
        }
    };
    let mut sym = Symbols::new(dim, gdim);
    sym.length_unit = ucx.length_unit();
    if ucx.time_scale.is_some() || ucx.nondimensional {
        sym.dimensionless_time();
    }
    sym.trial(&field.name, field.ncomp, field.unit)
        .test(test_name(&field.name), &field.name);
    for (n, v) in coeffs {
        sym.coefficient(n, 1, v.unit());
    }
    for def in &eq.define {
        sym.define(def);
    }
    for op in ops {
        sym.op(op.clone());
    }
    for (k, v) in macros {
        if let Err(e) = sym.macro_def(&format!("{k} := {v}")) {
            d.error(codes::FORM_PARSE, &format!("macros.{k}"), e.to_string());
        }
    }
    let form = match parse_form(&text, &sym) {
        Ok(f) => f,
        Err(e) => {
            d.error(e.code(), "equations.weak_form", e.to_string());
            return None;
        }
    };
    let time = match split_time(&form) {
        Ok(t) => t,
        Err(e) => {
            d.error(e.code(), "equations.weak_form", e.to_string());
            return None;
        }
    };
    let jacobian = match derivative(&form, &field.name) {
        Ok(j) => j,
        Err(e) => {
            d.error(e.code(), "equations.weak_form", e.to_string());
            return None;
        }
    };
    let max_order = time.atoms.iter().map(|a| a.order).fold(0.0, f64::max);
    let nonlinear = time.rhs.as_ref().is_some_and(|r| {
        r.terms
            .iter()
            .any(|t| r.graph.node(t.expr).deps.has(fem_form::DepSet::TRIAL))
    });
    Some(Forms {
        field: field.clone(),
        form,
        time,
        jacobian,
        max_order,
        nonlinear,
        coeffs: coeffs.clone(),
        text,
    })
}
