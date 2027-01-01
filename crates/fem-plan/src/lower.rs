//! Phase 4, Lower: the weak form into a graph, its TimeSystem and its
//! Jacobian (fem-form, D-028, D-030, D-033), with the coefficients and
//! initial-condition rules (D-036).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use fem_form::{
    Density, DensityForm, DepSet, FormError, NodeKind, Op, OpSig, Shape, Symbols, TimeArg,
    TimeAtom, TimeSystem, TimeUse, WeakForm, derivative, is_operator, is_sign, parse_form,
    split_time,
};
use fem_host::Registry;
use fem_ids::{codes, warnings};
use fem_schema::generated::manifest::{StorageDtype, StorageKind, StorageShapeItem};
use fem_schema::generated::problem::{
    EquationsWeakForm, Field, FieldComponents, FieldComponentsString, FieldKind, ProblemFile,
    ProblemFileCoefficientsValue, SpaceComponents, SpaceComponentsString,
};
use fem_schema::words::counted;
use fem_schema::{closest, suggest};
use fem_units::Unit;
use serde_json::{Value as Json, json};

use crate::diag::Diags;
use crate::files::{FileValues, Place};
use crate::formulation::ModuleForm;
use crate::resolve::SlotUse;
use crate::rewrite::Rewriter;
use crate::units::{Check, UnitCtx, Val};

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
    /// An auxiliary unknown (D-041): it may start without `[initial]`.
    pub aux: bool,
    /// Its start where `[initial]` has no value.
    pub initial: f64,
    /// A form_transform module asked for it.
    pub declared: bool,
}

/// A qp_state field (D-041): numbers at the quadrature points of every
/// cell. The forms read them; only modules write them.
#[derive(Clone, Debug, PartialEq)]
pub struct PointDef {
    /// Its name.
    pub name: String,
    /// Numbers per point.
    pub ncomp: usize,
    /// Degree of the quadrature rule whose points it lives at.
    pub degree: u8,
    /// Unit.
    pub unit: Unit,
    /// Its start where `[initial]` has no value.
    pub initial: f64,
    /// A form_transform module asked for it.
    pub declared: bool,
}

/// The fields of a problem.
#[derive(Clone, Debug, Default)]
pub struct Fields {
    /// What is solved for.
    pub unknowns: Vec<FieldDef>,
    /// What is kept at quadrature points.
    pub points: Vec<PointDef>,
}

impl Fields {
    fn has(&self, name: &str) -> bool {
        self.unknowns.iter().any(|f| f.name == name) || self.points.iter().any(|f| f.name == name)
    }

    /// Lets a form name them; test functions apart.
    fn declare(&self, sym: &mut Symbols) {
        for f in &self.unknowns {
            sym.trial(&f.name, f.ncomp, f.unit);
        }
        for f in &self.points {
            sym.known(&f.name, Shape::of_components(f.ncomp), f.unit);
        }
    }

    /// Only those form_transform modules asked for, or only the others.
    fn part(&self, declared: bool) -> Fields {
        let mut f = self.clone();
        f.unknowns.retain(|f| f.declared == declared);
        f.points.retain(|f| f.declared == declared);
        f
    }

    /// Adds what a form_transform module asked for (`AuxDecl/1.0`); asking
    /// twice for the same is fine.
    fn declared(&mut self, meta: &Json, ucx: &UnitCtx, gdim: u8) -> Result<Fields, String> {
        let name = meta["name"].as_str().unwrap_or_default();
        let mut table = json!({"space": {}});
        for k in ["space", "units", "components", "kind"] {
            if let Some(v) = meta.get(k) {
                table[k] = v.clone();
            }
        }
        let f: Field = serde_json::from_value(table).map_err(|e| format!("{name}: {e}"))?;
        let mut d = Diags::default();
        let own = [
            &f.space.element,
            &f.space.quadrature,
            &f.space.function_space,
        ];
        if own.iter().any(|m| m.is_some()) || !f.space.mixed.is_empty() {
            return Err(format!(
                "{name}: a field a form_transform module asks for lives in the kernel's own spaces"
            ));
        }
        let mut one = Fields::default();
        one.push(name, &f, ucx, gdim, &mut d);
        if let Some(e) = d.list.0.first() {
            return Err(format!("{name}: {}", e.message));
        }
        let initial = meta["initial"].as_f64().unwrap_or(0.0);
        for x in &mut one.unknowns {
            (x.declared, x.initial) = (true, initial);
        }
        for x in &mut one.points {
            (x.declared, x.initial) = (true, initial);
        }
        one.set_degrees(self.unknowns.iter().map(|f| f.degree).max());
        let same = |f: &Fields| {
            one.unknowns.iter().all(|x| f.unknowns.contains(x))
                && one.points.iter().all(|x| f.points.contains(x))
        };
        if same(self) {
            return Ok(Fields::default());
        }
        if self.has(name) {
            return Err(format!(
                "{name}: there is already another field of this name"
            ));
        }
        self.unknowns.extend(one.unknowns.iter().cloned());
        self.points.extend(one.points.iter().cloned());
        Ok(one)
    }

    fn push(&mut self, name: &str, f: &Field, ucx: &UnitCtx, gdim: u8, d: &mut Diags) {
        let def = field_def(name, f, ucx, gdim, d);
        match f.kind {
            Some(FieldKind::QpState) => self.points.push(PointDef {
                name: def.name,
                ncomp: def.ncomp,
                degree: f.space.degree.map_or(NO_DEGREE, |n| n.min(100) as u8),
                unit: def.unit,
                initial: 0.0,
                declared: false,
            }),
            _ => self.unknowns.push(def),
        }
    }

    /// Shape of the values of a file at a point.
    pub(crate) fn table_shape(&self, f: &FileValues) -> Shape {
        let all = &self.unknowns;
        let same = |f: &&FieldDef| all.iter().all(|g| g.ncomp == f.ncomp);
        match f.place {
            // Values of a field like the unknowns.
            Place::Dofs => Shape::of_components(all.first().filter(same).map_or(1, |f| f.ncomp)),
            _ => f.shape,
        }
    }

    /// Without a degree of its own, a qp_state field lives at the points
    /// that integrate the square of the highest unknown exactly.
    fn set_degrees(&mut self, highest: Option<u8>) {
        for p in self.points.iter_mut().filter(|p| p.degree == NO_DEGREE) {
            p.degree = 2 * highest.unwrap_or(1);
        }
    }
}

/// Stands for "not given" until [`Fields::set_degrees`].
const NO_DEGREE: u8 = u8::MAX;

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
    /// The unknowns, by name; then those form_transform modules added.
    pub fields: Vec<FieldDef>,
    /// The qp_state fields.
    pub points: Vec<PointDef>,
    /// The equations.
    pub eqs: Vec<Equation>,
    /// Time-derivative orders in the system, highest first.
    pub orders: Vec<f64>,
    /// Highest time-derivative order (0 = stationary), distributed ones
    /// counted with the end of their range.
    pub max_order: f64,
    /// True when the rhs part depends on the unknowns.
    pub nonlinear: bool,
    /// True when the derivative of the equations does not depend on the
    /// unknowns: one solve gives the solution, without Newton (D-152).
    /// Never for a module in place of the forms: nobody can look into it.
    pub linear: bool,
    /// Coefficient values by name, one per component.
    pub coeffs: Coeffs,
    /// Coefficients from files.
    pub tables: Tables,
    /// True for an eigenvalue problem `K x = lambda M x` (D-126). Its one
    /// equation holds K and M as the atoms of order 0 and 1, so that they
    /// are assembled under the names they have in a time problem.
    pub eigen: bool,
    /// Names for terms modules write (`core.assemble.term`): the test
    /// function of a field is `v_<field>`, and `v` when there is one field.
    pub symbols: Symbols,
    /// The module that computes the integrals in place of the forms, which
    /// then only have the structure of its equation (D-134).
    pub module: Option<ModuleForm>,
    /// The time operators (D-139), each once.
    pub time_operators: Vec<TimeOperator>,
    /// The degree the user wants every integral to have.
    pub quadrature_degree: Option<u8>,
}

/// A use of an operator on the history of a field, ready to be asked.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeOperator {
    /// The use.
    pub used: TimeUse,
    /// Its arguments after the field.
    pub args: Vec<f64>,
}

impl Forms {
    /// Full names of the module operators the equations use.
    pub fn operators(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for n in self.eqs.iter().flat_map(|e| e.form.graph.nodes()) {
            if let NodeKind::Op(Op::Ext(name) | Op::Fd(name, _), _) = &n.kind {
                out.insert(name.clone());
            }
        }
        out.extend(self.time_operators.iter().map(|o| o.used.op.clone()));
        out
    }

    /// The qp_state fields the formulation module writes.
    pub fn written(&self) -> impl Iterator<Item = &PointDef> {
        let of = |p: &&PointDef| {
            let m = self.module.as_ref();
            m.is_some_and(|m| m.writes.contains(&p.name))
        };
        self.points.iter().filter(of)
    }

    /// The fields without those form_transform modules added: what to lower
    /// the forms with again.
    pub fn given(&self) -> Fields {
        let all = Fields {
            unknowns: self.fields.clone(),
            points: self.points.clone(),
        };
        all.part(false)
    }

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

    /// The terms with a distributed order (D-033), each with the name of
    /// its matrix: that of an atom with the same form, else `density<i>`;
    /// `None` when its weight depends on x, so that it has no matrix.
    pub fn densities(&self) -> Vec<(&Density, Option<String>)> {
        let atom = |order: f64| -> String {
            let atoms = self.eqs.iter().flat_map(|e| &e.time.atoms);
            let of = atoms.filter(|a| a.order == order).map(|a| a.form.text());
            of.collect::<Vec<_>>().join("; ")
        };
        let known: Vec<(f64, String)> = self.orders.iter().map(|&o| (o, atom(o))).collect();
        let name = |i: usize, x: &Density| {
            let text = x.form.text();
            match known.iter().find(|(_, t)| *t == text) {
                Some((o, _)) => self.op_name(*o),
                None => format!("density{i}"),
            }
        };
        let all = self.eqs.iter().flat_map(|e| &e.time.densities).enumerate();
        all.map(|(i, x)| match x.kind {
            DensityForm::Separable => (x, Some(name(i, x))),
            DensityForm::Term => (x, None),
        })
        .collect()
    }

    /// State vectors a step carries: u, u', ... (D-036).
    pub fn states(&self) -> usize {
        (self.max_order.ceil() as usize).max(1)
    }

    /// The equations as text.
    pub fn text(&self) -> String {
        if let Some(m) = &self.module {
            return format!("{}: {}", m.label, m.terms.join(" + "));
        }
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

/// The fields of `[fields]`, by name, and those the manifests of the used
/// modules declare as `storage` (D-041).
pub fn field_defs(
    doc: &ProblemFile,
    uses: &[&SlotUse],
    ucx: &UnitCtx,
    gdim: u8,
    d: &mut Diags,
) -> Fields {
    let mut names: Vec<&String> = doc.fields.keys().collect();
    names.sort();
    if names.is_empty() {
        d.error(
            codes::PLAN_MISSING_KEY,
            "fields",
            "the problem has no [fields.<name>] table",
        );
    }
    let mut out = Fields::default();
    for n in names {
        out.push(n, &doc.fields[n], ucx, gdim, d);
    }
    let mut stored = BTreeMap::new();
    for u in uses {
        for s in &u.record.manifest.storage {
            stored.entry(&s.name).or_insert((*u, s));
        }
    }
    for (name, (u, s)) in stored {
        let ncomp = match &s.shape[..] {
            [] => Some(1),
            [StorageShapeItem::Integer(n)] if *n > 0 => Some(*n),
            [StorageShapeItem::String(s)] if s == "gdim" => Some(u64::from(gdim)),
            _ => None,
        };
        let who = u.record.label();
        let mut bad = |m: String| {
            d.error(
                codes::PLAN_PROBLEM,
                &u.slot,
                format!("storage {name} of {who}: {m}"),
            );
        };
        let Some(ncomp) = ncomp else {
            bad("a field is one number or a vector: shape = [] or [n]".into());
            continue;
        };
        if ncomp > MOST_COMPONENTS {
            bad(format!(
                "{ncomp} numbers at every point are too many; at most {MOST_COMPONENTS} fit"
            ));
            continue;
        }
        if s.dtype.is_some_and(|t| t != StorageDtype::F64) {
            bad("fields are f64".into());
            continue;
        }
        if out.has(name) {
            bad("there is already another field of this name".into());
            continue;
        }
        let kind = match s.kind {
            StorageKind::AuxField => "aux",
            StorageKind::QpState => "qp_state",
        };
        let table = json!({"kind": kind, "components": ncomp, "units": s.units, "space": {}});
        match serde_json::from_value(table) {
            Ok(f) => out.push(name, &f, ucx, gdim, d),
            Err(e) => bad(e.to_string()),
        }
    }
    // The values of `u` at the nodes of the mesh are `u_nodes_000000` in
    // results.h5, the field `u_nodes` would be that too.
    let is_there = |n: &str| out.unknowns.iter().any(|f| f.name == n);
    for f in &out.unknowns {
        let taken = f.name.strip_suffix("_nodes").filter(|n| is_there(n));
        if let Some(other) = taken {
            let m = format!(
                "the name {} is taken: results.h5 has the values of {other} at the nodes of the mesh under it",
                f.name
            );
            d.error(codes::PLAN_BAD_VALUE, &format!("fields.{}", f.name), m)
                .help = Some("give one of the two fields another name".into());
        }
    }
    let highest = out.unknowns.iter().map(|f| f.degree).max();
    out.set_degrees(highest);
    out
}

/// Shapes count in `u32`.
const MOST_COMPONENTS: u64 = u32::MAX as u64;

fn field_def(name: &str, f: &Field, ucx: &UnitCtx, gdim: u8, d: &mut Diags) -> FieldDef {
    let p = format!("fields.{name}");
    let sp = &f.space;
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
    if let Some((a, b)) = from_field.zip(from_space).filter(|(a, b)| a != b) {
        let m = format!(
            "{name} has {} here and {b} in its space",
            counted(a, "component")
        );
        d.error(codes::PLAN_BAD_VALUE, &format!("{p}.components"), m)
            .help = Some("leave one of the two out".into());
    }
    for (at, n) in [("space.components", from_space), ("components", from_field)] {
        if let Some(n) = n.filter(|n| *n as u64 > MOST_COMPONENTS) {
            let m = format!("{n} components are too many; at most {MOST_COMPONENTS} fit");
            d.error(codes::PLAN_BAD_VALUE, &format!("{p}.{at}"), m);
        }
    }
    let builtin = sp
        .element
        .as_ref()
        .is_none_or(|e| e.as_str().split('@').next() == Some(LAGRANGE));
    let points = f.kind == Some(FieldKind::QpState);
    if points && (sp.element.is_some() || sp.function_space.is_some()) {
        d.error(
            codes::PLAN_PROBLEM,
            &format!("{p}.space"),
            "a qp_state field lives at quadrature points: its space has only a degree (of the quadrature), components and a quadrature module",
        );
    }
    let degree = match points {
        true => 1,
        false => sp.degree.unwrap_or(1),
    };
    if builtin && !(1..=4).contains(&degree) || degree > 20 {
        d.error(
            codes::PLAN_BAD_VALUE,
            &format!("{p}.space.degree"),
            "Lagrange degree must be 1 to 4",
        );
    }
    let unit = match &f.units {
        Some(u) => {
            let at = format!("{p}.units");
            match ucx.unit(u).and_then(|given| Ok((given, ucx.own_unit(u)?))) {
                Ok((given, own)) => {
                    if given != own {
                        let own = own.readable();
                        let m = format!(
                            "the results have {name} in {own}, the unit of this problem, not in {u}"
                        );
                        d.warn(warnings::UNITS_FIELD_SCALED, &at, m).help = Some(format!(
                            "write units = \"{own}\", or choose the units of the whole problem in [units] system"
                        ));
                    }
                    own
                }
                Err(e) => {
                    d.error(codes::UNITS_SYNTAX, &at, e);
                    Unit::ONE
                }
            }
        }
        None => {
            if ucx.check != crate::units::Check::Off && !ucx.nondimensional {
                d.error(
                    codes::UNITS_MISSING,
                    &p,
                    format!("field {name} has no units"),
                )
                .help = Some("write units = \"1\" for a dimensionless field".into());
            }
            Unit::ONE
        }
    };
    FieldDef {
        name: name.into(),
        ncomp: from_field.or(from_space).unwrap_or(1),
        degree: degree.min(20) as u8,
        unit,
        aux: f.kind == Some(FieldKind::Aux),
        initial: 0.0,
        declared: false,
    }
}

/// Module operators of every installed module (D-032).
pub fn module_ops(reg: &Registry, ucx: &UnitCtx) -> Vec<OpSig> {
    let shape = |s: &str| -> Shape {
        let s = s.trim();
        let nums: Vec<u32> = s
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
        for o in m.operators() {
            let op = o.entry;
            out.push(OpSig {
                name: o.name.clone(),
                id: o.id.clone(),
                class: o.class.to_string(),
                args: op.args.iter().map(info).collect(),
                result: info(&op.result),
                linear: op.linear.unwrap_or(false),
                derivative: o.derivative.clone(),
                allow_fd: op.allow_fd.unwrap_or(false),
            });
        }
    }
    out
}

/// Coefficients by name: the shape and the entries, row after row.
pub type Coeffs = BTreeMap<String, (Shape, Vec<Val>)>;

/// Coefficients whose values come from a file.
pub type Tables = BTreeMap<String, FileValues>;

/// What a name already is in a weak form, if it is something.
fn taken(name: &str, doc: &ProblemFile) -> Option<&'static str> {
    Some(match name {
        n if doc.fields.contains_key(n) => "an unknown of [fields]",
        "n" => "the normal of the boundary",
        "x" => "the position",
        "t" => "the time",
        "cell_size" => "the size of a cell",
        "dx" | "ds" | "dS" => "an integral",
        n if fem_form::is_operator(n) => "a function",
        _ => return None,
    })
}

/// Coefficient values from `[coefficients]`.
pub fn coefficients(doc: &ProblemFile, ucx: &UnitCtx, d: &mut Diags) -> (Coeffs, Tables) {
    let mut out = BTreeMap::new();
    let mut tables = BTreeMap::new();
    let mut names: Vec<&String> = doc.coefficients.keys().collect();
    names.sort();
    for n in names {
        let p = format!("coefficients.{n}");
        if let Some(is) = taken(n, doc) {
            let m = format!("`{n}` cannot be the name of a coefficient: in a weak form it is {is}");
            d.error(codes::PLAN_BAD_VALUE, &p, m).help =
                Some(format!("choose another name, such as {n}_0"));
            continue;
        }
        match &doc.coefficients[n] {
            ProblemFileCoefficientsValue::Value(v) if ucx.file(v).is_some() => match ucx.file(v) {
                Some(Ok(f)) if f.place == Place::Points => {
                    let m = format!("{} has values at quadrature points", f.label);
                    d.error(codes::PLAN_PROBLEM, &p, m);
                }
                Some(Ok(f)) => {
                    tables.insert(n.clone(), f);
                }
                Some(Err(e)) => {
                    d.error(codes::PLAN_FILE, &p, e);
                }
                None => {}
            },
            ProblemFileCoefficientsValue::Value(v) => match ucx.shaped(v) {
                Ok(v) => {
                    out.insert(n.clone(), v);
                }
                Err(e) => {
                    d.error(codes::PLAN_BAD_VALUE, &p, format!("`{n}`: {e}"));
                }
            },
            // An order weight (D-031) is an expression of the weak form.
            ProblemFileCoefficientsValue::Object { of, .. } if of == "alpha" => {}
            ProblemFileCoefficientsValue::Object { of, .. } => {
                d.error(
                    codes::PLAN_BAD_VALUE,
                    &format!("{p}.of"),
                    format!(
                        "weights are functions of alpha, the order of the derivative, not of {of}"
                    ),
                );
            }
        }
    }
    (out, tables)
}

/// What a weak form may name besides the fields and coefficients.
#[derive(Clone, Debug, Default)]
pub struct Names {
    /// Module operators (D-032).
    pub ops: Vec<OpSig>,
    /// Macros of the problem file and the modules.
    pub macros: Vec<(String, String)>,
    /// The coefficients that come from files.
    pub tables: Tables,
    /// The module in the place of the weak form (D-134).
    pub formulation: Option<ModuleForm>,
    /// The form_transform modules (D-028).
    pub rewriter: Option<Arc<Rewriter>>,
}

impl Names {
    /// The form after the form_transform modules, which may add fields.
    fn rewrite(
        &self,
        f: WeakForm,
        sym: &mut Symbols,
        fields: &mut Fields,
        ucx: &UnitCtx,
        at: &str,
        d: &mut Diags,
    ) -> Option<WeakForm> {
        let Some(r) = &self.rewriter else {
            return Some(f);
        };
        // What the time operators stand for is known by name only.
        let uses = f.time_uses.clone();
        sym.time_uses(&uses);
        let mut add = |meta: &Json, sym: &mut Symbols| {
            let gdim = sym.gdim;
            let new = fields.declared(meta, ucx, gdim)?;
            new.declare(sym);
            for f in &new.unknowns {
                sym.test(&format!("v_{}", f.name), &f.name);
            }
            Ok(())
        };
        match r.apply(f, sym, &mut add) {
            Ok(mut f) => {
                f.time_uses = uses;
                Some(f)
            }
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
    given: &Fields,
    coeffs: &Coeffs,
    names: &Names,
    dim: u8,
    gdim: u8,
    d: &mut Diags,
) -> Option<Forms> {
    match (&doc.equations, &doc.eigen) {
        (None, None) => {
            d.error(
                codes::PLAN_MISSING_KEY,
                "equations",
                "the problem has no [equations] weak_form (or [eigen] table)",
            );
            return None;
        }
        (Some(e), None) if e.use_.is_some() == e.weak_form.is_some() => {
            d.error(
                codes::PLAN_MISSING_KEY,
                "equations",
                "[equations] needs either a weak_form or a formulation module in `use`",
            );
            return None;
        }
        (Some(e), None) if e.use_.is_some() && !e.define.is_empty() => {
            d.error(
                codes::PLAN_PROBLEM,
                "equations.define",
                "definitions belong to a weak_form; a formulation module does not see them",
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
    // A coefficient that could not be read has its own message already.
    let unread: Vec<String> = doc
        .coefficients
        .iter()
        .filter(|(n, v)| {
            matches!(v, ProblemFileCoefficientsValue::Value(_))
                && !coeffs.contains_key(*n)
                && !names.tables.contains_key(*n)
        })
        .map(|(n, _)| n.clone())
        .collect();
    let fields = &given.unknowns[..];
    let mut all = given.clone();
    let mut base = Symbols::new(dim, gdim);
    base.length_unit = ucx.length_unit();
    base.time_unit = ucx.time_unit();
    given.declare(&mut base);
    for (n, (shape, v)) in coeffs {
        base.coefficient_shape(n, *shape, v[0].unit());
    }
    for (n, f) in &names.tables {
        base.coefficient_shape(n, given.table_shape(f), f.unit);
    }
    let mut weights: Vec<String> = Vec::new();
    for (n, v) in &doc.coefficients {
        if let ProblemFileCoefficientsValue::Object { expr, .. } = v {
            weights.push(format!("{n} = {expr}"));
        }
    }
    weights.sort();
    // Where each define is in the file.
    let mut places: Vec<String> = Vec::new();
    for w in &weights {
        base.define(w);
        let name = w.split(" = ").next().unwrap_or_default();
        places.push(format!("coefficients.{name}.expr"));
    }
    let given_defines = doc.equations.iter().map(|e| e.define.len()).sum();
    places.extend((0..given_defines).map(|k| format!("equations.define[{k}]")));
    let reader = Reader {
        ucx,
        places,
        unread,
        fields,
        whole: Default::default(),
        said: Default::default(),
    };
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
    aliases(doc, &mut base, d);
    // (key, text, test function -> field) of each equation.
    let taken = |n: &str| given.has(n) || doc.coefficients.contains_key(n);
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
    match doc.equations.as_ref().and_then(|e| e.weak_form.as_ref()) {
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
                            codes::PLAN_MISSING_KEY,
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
                let known: Vec<String> = fields.iter().map(|f| f.name.clone()).collect();
                d.no_field(&format!("equations.weak_form.{k}"), k, &known);
            }
        }
    }
    let mut eqs = Vec::new();
    let uses = doc.equations.as_ref().is_some_and(|e| e.use_.is_some());
    let module = names.formulation.as_ref().filter(|_| uses);
    if let Some(m) = module {
        let form = m.form(given, coeffs, &names.tables, (dim, gdim));
        match form.and_then(|f| split_time(&f).map(|t| (f, t))) {
            Ok((form, time)) => eqs.push(Equation {
                key: String::new(),
                form,
                time,
            }),
            Err(e) => {
                d.error(e.code(), "equations.use", e.to_string());
            }
        }
    }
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
        added(&all, &mut sym);
        let Some(form) = reader.form(&text, &mut sym, &at, d) else {
            continue;
        };
        let Some(form) = names.rewrite(form, &mut sym, &mut all, ucx, &at, d) else {
            continue;
        };
        match split_time(&form) {
            Ok(time) => eqs.push(Equation { key, form, time }),
            Err(e) => d.form(&e, &at),
        }
    }
    if let Some(e) = &doc.eigen {
        let mut sym = base.clone();
        for (t, f) in all_tests() {
            sym.test(&t, &f);
        }
        let mut read = |key: &str, text: &str| {
            let at = format!("eigen.{key}");
            added(&all, &mut sym);
            let f = reader.form(text, &mut sym, &at, d)?;
            names.rewrite(f, &mut sym, &mut all, ucx, &at, d)
        };
        let forms = (read("a", &e.a), read("b", &e.b));
        eqs.extend(eigen_forms(forms, d));
    }
    let time_operators = time_operators(&eqs, coeffs, d);
    if eqs.is_empty() || d.has_errors() {
        return None;
    }
    let mut orders: Vec<f64> = eqs
        .iter()
        .flat_map(|e| e.time.atoms.iter().map(|a| a.order))
        .collect();
    orders.sort_by(|a, b| b.total_cmp(a));
    orders.dedup();
    let distributed = eqs.iter().flat_map(|e| &e.time.densities);
    let distributed = distributed.map(|x| x.range.1).fold(0.0, f64::max);
    let nonlinear = eqs.iter().filter_map(|e| e.time.rhs.as_ref()).any(|r| {
        r.terms
            .iter()
            .any(|t| r.graph.node(t.expr).deps.has(DepSet::TRIAL))
    });
    let unknowns: Vec<&str> = all.unknowns.iter().map(|f| f.name.as_str()).collect();
    let linear = module.is_none() && eqs.iter().all(|e| fem_form::is_linear(&e.form, &unknowns));
    all.part(true).declare(&mut base);
    for f in &all.unknowns {
        base.test(&format!("v_{}", f.name), &f.name);
    }
    if let ([f], Some(v)) = (fields, free.first()) {
        base.test(v, &f.name);
    }
    let degree = doc.equations.as_ref().and_then(|e| e.quadrature_degree);
    Some(Forms {
        quadrature_degree: degree.map(|n| n.clamp(0, 100) as u8),
        symbols: base,
        fields: all.unknowns,
        points: all.points,
        eqs,
        max_order: orders.first().copied().unwrap_or(0.0).max(distributed),
        orders,
        nonlinear,
        linear,
        coeffs: coeffs.clone(),
        tables: names.tables.clone(),
        eigen: doc.eigen.is_some(),
        module: module.cloned(),
        time_operators,
    })
}

/// `[operators]`: what a name in a weak form stands for (D-137, D-139).
fn aliases(doc: &ProblemFile, sym: &mut Symbols, d: &mut Diags) {
    let mut names: Vec<(&String, &String)> = doc.operators.iter().collect();
    names.sort();
    for (name, to) in names {
        let at = format!("operators.{name}");
        let word = name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !word && !is_sign(name) {
            let m = format!("{name} cannot name an operator");
            d.error(codes::PLAN_PROBLEM, &at, m).help = Some(
                "a name is a word (letters, digits and _) or a single sign such as Δ; ∇, ·, ×, ⊗ and : have their meaning already"
                    .into(),
            );
            continue;
        }
        let taken = if is_operator(name) {
            Some("a built-in operator")
        } else if sym.macros.contains_key(name) {
            Some("a macro")
        } else {
            None
        };
        if let Some(what) = taken {
            let m = format!("{name} is {what} already");
            d.error(codes::PLAN_PROBLEM, &at, m);
            continue;
        }
        if is_operator(to) {
            sym.alias(name, to);
            continue;
        }
        let found = sym.ops.values().find(|o| o.id == *to || o.name == *to);
        if let Some(full) = found.map(|o| o.name.clone()) {
            sym.alias(name, &full);
            continue;
        }
        let known: Vec<String> = sym.ops.values().map(|o| o.id.clone()).collect();
        let x = d.error(
            codes::FORM_UNKNOWN_OP,
            &at,
            format!("no installed module provides the operator {to}"),
        );
        x.suggestion = suggest(to, &known).map(|s| format!("did you mean `{s}`?"));
        x.help = Some(match known.is_empty() {
            true => "no installed module provides an operator; a built-in one goes by its name, such as \"grad\"".into(),
            false => format!("an operator goes by \"<module id>:<name>\"; installed: {}", closest(to, &known)),
        });
    }
}

/// The time operators of all equations, each once, with their arguments as
/// numbers.
fn time_operators(eqs: &[Equation], coeffs: &Coeffs, d: &mut Diags) -> Vec<TimeOperator> {
    let mut out: Vec<TimeOperator> = Vec::new();
    for (e, u) in eqs
        .iter()
        .flat_map(|e| e.form.time_uses.iter().map(move |u| (e, u)))
    {
        if out.iter().any(|o| o.used == *u) {
            continue;
        }
        let number = |a: &TimeArg| match a {
            TimeArg::Number(x) => Ok(*x),
            TimeArg::Coefficient(c) => match coeffs.get(c).map(|c| &c.1[..]) {
                Some([Val::Const(x, _)]) => Ok(*x),
                _ => Err(c.clone()),
            },
        };
        match u.args.iter().map(number).collect() {
            Ok(args) => out.push(TimeOperator {
                used: u.clone(),
                args,
            }),
            Err(c) => {
                let at = match e.key.is_empty() {
                    true => "equations.weak_form".to_string(),
                    false => format!("equations.weak_form.{}", e.key),
                };
                let op = u.op.trim_start_matches("ext.");
                let m = format!(
                    "{op} takes numbers after the field, and the coefficient {c} is not constant"
                );
                d.error(codes::PLAN_PROBLEM, &at, m);
            }
        }
    }
    out
}

/// Reads the forms of a problem.
struct Reader<'a> {
    ucx: &'a UnitCtx,
    /// Where each of the symbols' defines is in the file.
    places: Vec<String>,
    /// Coefficients whose value could not be read.
    unread: Vec<String>,
    fields: &'a [FieldDef],
    /// The symbols with their units, once a form was read without.
    whole: std::cell::RefCell<Option<Symbols>>,
    /// Mistakes in defines that were shown.
    said: std::cell::RefCell<BTreeSet<String>>,
}

impl Reader<'_> {
    /// Parses one form at `at`. When only its units are wrong and
    /// `[units] check` lets that pass, it is read again with every symbol
    /// dimensionless, and `sym` stays so. "warn" names every term of every
    /// form that does not match.
    fn form(&self, text: &str, sym: &mut Symbols, at: &str, d: &mut Diags) -> Option<WeakForm> {
        let e = match parse_form(text, sym) {
            Ok(f) => {
                if let Some(whole) = &*self.whole.borrow() {
                    self.warn_units(text, whole, at, d);
                }
                return Some(f);
            }
            Err(e) => e,
        };
        let unread = |n: &String| e.message().contains(&format!("unknown name '{n}'"));
        if matches!(e, FormError::UnknownSymbol(_)) && self.unread.iter().any(unread) {
            return None;
        }
        let (message, at) = self.place(&e, at);
        if matches!(e, FormError::Units(_)) && self.ucx.check != Check::Error {
            let plain = sym.without_units();
            if let Ok(f) = parse_form(text, &plain) {
                self.warn_units(text, sym, at, d);
                *self.whole.borrow_mut() = Some(std::mem::replace(sym, plain));
                return Some(f);
            }
        }
        d.error(e.code(), at, message);
        d.point_into_form();
        let help = match e {
            FormError::Units(_) if self.ucx.nondimensional => plain_numbers(sym),
            FormError::Shape(_) if message.contains("matrix(") => self.components(sym.gdim),
            _ => None,
        };
        if let (Some(h), Some(x)) = (help, d.list.0.last_mut()) {
            x.help = Some(h);
        }
        None
    }

    /// The text of a mistake and where it is: one in a define is shown there.
    fn place<'e>(&'e self, e: &'e FormError, at: &'e str) -> (&'e str, &'e str) {
        match e.message().split_once(fem_form::IN_DEFINE) {
            Some((m, k)) => {
                let place = k.parse().ok().and_then(|k: usize| self.places.get(k));
                (m, place.map_or(at, String::as_str))
            }
            None => (e.message(), at),
        }
    }

    /// A warning for each term whose units do not match, unless they are
    /// not to be looked at.
    fn warn_units(&self, text: &str, sym: &Symbols, at: &str, d: &mut Diags) {
        if self.ucx.check != Check::Warn {
            return;
        }
        for e in fem_form::unit_errors(text, sym).unwrap_or_default() {
            let (message, at) = self.place(&e, at);
            // A define is read with every form.
            let define = e.message().contains(fem_form::IN_DEFINE);
            if define && !self.said.borrow_mut().insert(message.to_string()) {
                continue;
            }
            d.warn(warnings::UNITS_MISMATCH, at, message);
            d.point_into_form();
        }
    }

    /// For a shape that is wrong because a displacement has two components
    /// in 3D, or three in 2D.
    fn components(&self, gdim: u8) -> Option<String> {
        let n = usize::from(gdim);
        let odd = |f: &&FieldDef| (2..=3).contains(&f.ncomp) && f.ncomp != n;
        let f = self.fields.iter().find(odd)?;
        Some(format!(
            "the mesh is in {n}D and {name} has {}; for a displacement or a velocity write components = {n} in [fields.{name}] space",
            counted(f.ncomp, "component"),
            name = f.name
        ))
    }
}

/// For a nondimensional problem: the coefficients that have a unit.
fn plain_numbers(sym: &Symbols) -> Option<String> {
    let with = sym.coefficients.iter().filter(|(_, i)| i.unit != Unit::ONE);
    let with: Vec<String> = with.map(|(n, _)| format!("`{n}`")).collect();
    (!with.is_empty()).then(|| {
        format!(
            "[units] system is \"nondimensional\", but {} {} a unit; write plain numbers, or take that line out and give every value its unit",
            with.join(", "),
            if with.len() == 1 { "has" } else { "have" }
        )
    })
}

/// Lets a form name the fields form_transform modules asked for so far.
fn added(all: &Fields, sym: &mut Symbols) {
    let new = all.part(true);
    for f in &new.unknowns {
        if sym.trial_info(&f.name).is_none() {
            sym.trial(&f.name, f.ncomp, f.unit);
            sym.test(&format!("v_{}", f.name), &f.name);
        }
    }
    for f in &new.points {
        sym.known(&f.name, Shape::of_components(f.ncomp), f.unit);
    }
}

/// The two forms of `[eigen]` as one equation, see [`Forms::eigen`].
fn eigen_forms(forms: (Option<WeakForm>, Option<WeakForm>), d: &mut Diags) -> Option<Equation> {
    let mut one = |key: &str, form: Option<WeakForm>| -> Option<(WeakForm, TimeAtom)> {
        let at = format!("eigen.{key}");
        let form = form?;
        let split = split_time(&form).map(|t| (t, form));
        let (time, form) = match split {
            Ok(x) => x,
            Err(e) => {
                d.form(&e, &at);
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
    let (a, b) = (one("a", forms.0), one("b", forms.1));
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
    if forms.module.is_some() {
        return out;
    }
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
