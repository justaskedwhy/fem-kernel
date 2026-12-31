//! The `[expect]` table (D-104, P-10): single values checked at report
//! time, and convergence studies that run the problem at several levels
//! and check how fast an error falls.
//!
//! ```toml
//! [expect.exact]
//! u = { expr = "sin(pi*x)*sin(pi*y)", units = "1" }
//!
//! [expect.convergence]
//! quantity = "error.l2"
//! vary = "mesh.refine"
//! levels = 4
//! rate = { value = 2.0, tol = 0.1 }
//!
//! [expect.convergence.gradient]
//! quantity = "error.grad"
//! rate = { value = 1.0, tol = 0.1 }
//!
//! [expect]
//! "max.u" = { value = 1.0, rtol = 1e-2 }
//! ```
//!
//! Quantities: `error.l2`, `error.grad` (the L2 norm of the error's
//! gradient), `max`, `min`, each with `.<field>` when the problem has
//! several and with `[k]` for one component of a vector, `max.abs` (the
//! largest size), `newton.iterations` (the most any solve took), `energy.drift`
//! (largest relative change of the energy u'Mu'/2 + uKu/2 over the run),
//! `eigen.value[k]`, `error.eigen` (largest relative error of the
//! eigenvalues listed in `[expect.exact] eigen`), and what postprocessors
//! return, as `<module>.<scalar>`, e.g. `probe.T[0]`. A time goes in `at`,
//! or at the end of the name: `"max.T at 600 s"`.

use std::collections::BTreeMap;

use fem_ids::codes;
use fem_schema::generated::problem::{ConvergenceVary, ProblemFile};
use fem_units::Unit;

use crate::diag::Diags;
use crate::lower::Forms;
use crate::resolve::{Pipeline, SlotUse, Times};
use crate::units::{UnitCtx, Val};

/// Key of the exact eigenvalues in `[expect.exact]`.
pub const EIGEN: &str = "eigen";

/// What is measured.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Quantity {
    /// L2 norm of the error of a field.
    ErrorL2(String),
    /// L2 norm of the gradient of the error.
    ErrorGrad(String),
    /// Largest value at the points of the field.
    Max(String, Part),
    /// Smallest value at the points of the field.
    Min(String, Part),
    /// Iterations of the kernel's Newton loop.
    NewtonIterations,
    /// Relative drift of the energy.
    EnergyDrift,
    /// The k-th eigenvalue.
    EigenValue(usize),
    /// Largest relative error of the eigenvalues.
    ErrorEigen,
    /// A scalar of a postprocessor, `<module>.<scalar>`.
    Scalar(String),
}

/// Which number of a field at a point.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    /// The value of a scalar.
    Value,
    /// One component of a vector.
    Component(usize),
    /// The size: the length of a vector, the absolute value of a scalar.
    Size,
}

/// A field with its unit and its number of components.
type Field = (String, Unit, usize);

impl Quantity {
    /// Its field, if it has one.
    pub fn field(&self) -> Option<&str> {
        match self {
            Quantity::ErrorL2(f)
            | Quantity::ErrorGrad(f)
            | Quantity::Max(f, _)
            | Quantity::Min(f, _) => Some(f),
            _ => None,
        }
    }

    fn parse(s: &str, fields: &[Field], modules: &[String]) -> Result<Quantity, String> {
        type Make = fn(String) -> Quantity;
        let kinds: [(&str, Make); 5] = [
            ("error.l2", Quantity::ErrorL2),
            ("error.grad", Quantity::ErrorGrad),
            ("max.abs", |f| Quantity::Max(f, Part::Size)),
            ("max", |f| Quantity::Max(f, Part::Value)),
            ("min", |f| Quantity::Min(f, Part::Value)),
        ];
        match s {
            "newton.iterations" => return Ok(Quantity::NewtonIterations),
            "energy.drift" => return Ok(Quantity::EnergyDrift),
            "error.eigen" => return Ok(Quantity::ErrorEigen),
            _ => {}
        }
        if let Some(k) = s.strip_prefix("eigen.value[") {
            return k
                .strip_suffix(']')
                .and_then(|k| k.parse().ok())
                .map(Quantity::EigenValue)
                .ok_or_else(|| format!("{s}: write eigen.value[k], k = 0, 1, ..."));
        }
        if modules.iter().any(|m| s.split('.').next() == Some(m)) {
            return Ok(Quantity::Scalar(s.into()));
        }
        if let Some(rest) = s.strip_prefix("error.h1") {
            return Err(format!(
                "error.h1 is called error.grad now: write error.grad{rest}"
            ));
        }
        // `[k]` at the end picks a component.
        let (whole, s) = (s, s.split_once('[').map_or(s, |(name, _)| name));
        let component = match &whole[s.len()..] {
            "" => None,
            k => match k.trim_start_matches('[').strip_suffix(']').map(str::parse) {
                Some(Ok(k)) => Some(k),
                _ => return Err(format!("{whole}: write [0], [1] or [2] after the field")),
            },
        };
        for (name, make) in kinds {
            let Some(rest) = s.strip_prefix(name) else {
                continue;
            };
            let field = match rest.strip_prefix('.') {
                Some(f) => f.to_string(),
                None if rest.is_empty() => match fields {
                    [(f, ..)] => f.clone(),
                    _ => return Err(format!("{s}: name the field, e.g. {name}.{}", fields[0].0)),
                },
                None => continue,
            };
            let Some((_, _, n)) = fields.iter().find(|(f, ..)| *f == field) else {
                return Err(format!("{s}: {field} is not an unknown field"));
            };
            let q = make(field);
            let (f, part) = match (&q, component) {
                (Quantity::Max(f, p) | Quantity::Min(f, p), _) => (f, *p),
                (_, None) => return Ok(q),
                (_, Some(_)) => {
                    return Err(format!("{whole}: only max and min take one component"));
                }
            };
            let part = match (part, component) {
                (Part::Size, Some(_)) => {
                    return Err(format!(
                        "{whole}: max.abs is the size of the whole vector; one component is max.{f}[k]"
                    ));
                }
                (Part::Size, None) => part,
                (_, Some(k)) if k < *n && *n > 1 => Part::Component(k),
                (_, Some(_)) if *n == 1 => {
                    return Err(format!("{whole}: {f} is a scalar: write {name}.{f}"));
                }
                (_, Some(_)) => {
                    return Err(format!(
                        "{whole}: {f} has {n} components, [0] to [{}]",
                        n - 1
                    ));
                }
                (_, None) if *n > 1 => {
                    return Err(format!(
                        "{whole}: {f} is a vector: write {name}.{f}[0] for its first component, or max.abs.{f} for its largest size"
                    ));
                }
                (_, None) => part,
            };
            return Ok(match q {
                Quantity::Min(f, _) => Quantity::Min(f, part),
                q => Quantity::Max(q.field().unwrap_or_default().into(), part),
            });
        }
        Err(format!(
            "unknown quantity \"{whole}\" (use error.l2, error.grad, max, max.abs, min, newton.iterations, energy.drift, eigen.value[k], error.eigen or a scalar of a postprocessor)"
        ))
    }
}

impl std::fmt::Display for Quantity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Quantity::ErrorL2(n) => write!(f, "error.l2.{n}"),
            Quantity::ErrorGrad(n) => write!(f, "error.grad.{n}"),
            Quantity::Max(n, Part::Size) => write!(f, "max.abs.{n}"),
            Quantity::Max(n, Part::Component(k)) => write!(f, "max.{n}[{k}]"),
            Quantity::Max(n, Part::Value) => write!(f, "max.{n}"),
            Quantity::Min(n, Part::Component(k)) => write!(f, "min.{n}[{k}]"),
            Quantity::Min(n, _) => write!(f, "min.{n}"),
            Quantity::NewtonIterations => f.write_str("newton.iterations"),
            Quantity::EnergyDrift => f.write_str("energy.drift"),
            Quantity::EigenValue(k) => write!(f, "eigen.value[{k}]"),
            Quantity::ErrorEigen => f.write_str("error.eigen"),
            Quantity::Scalar(n) => f.write_str(n),
        }
    }
}

/// Is `unit` one that `q` can have? A norm is an integral over the mesh: its
/// unit is that of the field times a power of the length, half a power in 1D
/// and 3D, which the grammar of units cannot write; so any whole one will do.
fn has_unit(
    q: &Quantity,
    unit: Unit,
    fields: &[Field],
    eigen: Option<Unit>,
    ucx: &UnitCtx,
    p: &str,
    d: &mut Diags,
) {
    let what = "the expected value";
    let of = |f: &String| fields.iter().find(|n| n.0 == *f).map(|n| n.1);
    match q {
        Quantity::Max(f, _) | Quantity::Min(f, _) => {
            if let Some(want) = of(f) {
                ucx.same(what, unit, want, p, d);
            }
        }
        Quantity::ErrorL2(f) | Quantity::ErrorGrad(f) => {
            let Some(own) = of(f) else { return };
            let length = ucx.length_unit();
            let power = |k: i8| length.powi(k).and_then(|l| own.mul(l)).ok();
            if (-4..=4).any(|k| power(k) == Some(unit)) {
                return;
            }
            // Names both units; where the length is 1 there is no power.
            if ucx.same(what, unit, own, p, d) || length.is_dimensionless() {
                return;
            }
            if let Some(x) = d.list.0.last_mut() {
                x.help = Some(format!(
                    "a norm has the unit of its field times a power of the length, such as {}",
                    [own, power(1).unwrap_or(own)]
                        .map(|u| u.readable())
                        .join(" or ")
                ));
            }
        }
        Quantity::EigenValue(_) => {
            if let Some(want) = eigen {
                ucx.same(what, unit, want, p, d);
            }
        }
        Quantity::NewtonIterations | Quantity::EnergyDrift | Quantity::ErrorEigen => {
            ucx.same(what, unit, Unit::ONE, p, d);
        }
        // Only the module knows.
        Quantity::Scalar(_) => {}
    }
}

/// One expected value.
#[derive(Clone, Debug)]
pub struct Entry {
    /// Its key in `[expect]`.
    pub name: String,
    /// What.
    pub quantity: Quantity,
    /// When; `None` = at the end.
    pub at: Option<f64>,
    /// The expected value.
    pub value: f64,
    /// Its unit.
    pub unit: Unit,
    /// Allowed difference relative to `value`.
    pub rtol: f64,
    /// Allowed difference.
    pub atol: f64,
}

/// What changes from level to level.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Vary {
    /// The mesh is refined once more.
    Mesh,
    /// The time step is halved.
    Dt,
    /// The meshes are those of `[adapt]`.
    Adapt,
}

/// `[adapt] levels`.
fn levels(a: &fem_schema::generated::problem::Adapt) -> usize {
    a.levels.map_or(6, |n| n.get() as usize)
}

/// The `[adapt]` table: smaller cells where the error is large.
#[derive(Clone, Debug)]
pub struct Adapt {
    /// The most meshes.
    pub levels: usize,
    /// Enough when the estimate is this small.
    pub tolerance: Option<f64>,
    /// Enough when the mesh has this many cells.
    pub max_cells: usize,
    /// The slot of the postprocessor whose indicator counts.
    pub slot: String,
    /// The field it is for.
    pub field: String,
}

impl Adapt {
    /// Reads and checks the table.
    pub fn read(doc: &ProblemFile, pipe: &Pipeline, forms: &Forms, d: &mut Diags) -> Option<Adapt> {
        let a = doc.adapt.as_ref()?;
        let gives = |u: &&SlotUse| u.record.capability("indicator") == Some(&true.into());
        let all: Vec<&SlotUse> = pipe.postprocessors.iter().filter(gives).collect();
        let names: Vec<&str> = all.iter().map(|u| u.short()).collect();
        let named = |u: &&&SlotUse| a.indicator.as_deref().is_none_or(|n| n == u.short());
        let found: Vec<&&SlotUse> = all.iter().filter(named).collect();
        let slot = match found[..] {
            [u] => u.slot.clone(),
            _ => {
                let (code, m) = match (&a.indicator, names.is_empty()) {
                    (_, true) => (
                        codes::PLAN_MISSING_KEY,
                        "[adapt] needs a postprocessor that says where the error is large"
                            .to_string(),
                    ),
                    (Some(n), _) => (
                        codes::PLAN_BAD_VALUE,
                        format!(
                            "no one postprocessor called {n} gives an indicator; these do: {}",
                            names.join(", ")
                        ),
                    ),
                    (None, _) => (
                        codes::PLAN_MISSING_KEY,
                        format!(
                            "several postprocessors give an indicator: name one of {}",
                            names.join(", ")
                        ),
                    ),
                };
                let x = d.error(code, "adapt.indicator", m);
                if names.is_empty() {
                    x.help =
                        Some("add one, e.g.\n[[postprocessor]]\nuse = \"fem.ref.zz@^1\"".into());
                }
                return None;
            }
        };
        let fields: Vec<String> = forms.fields.iter().map(|f| f.name.clone()).collect();
        let field = match (&a.field, &fields[..]) {
            (Some(f), _) if fields.contains(f) => f.clone(),
            (Some(f), _) => {
                d.no_field("adapt.field", f, &fields);
                return None;
            }
            (None, [f]) => f.clone(),
            (None, _) => {
                let m = format!("name the field whose error counts: {}", fields.join(", "));
                d.error(codes::PLAN_MISSING_KEY, "adapt.field", m);
                return None;
            }
        };
        Some(Adapt {
            levels: levels(a),
            tolerance: a.tolerance,
            max_cells: a.max_cells.map_or(usize::MAX, |n| n.get() as usize),
            slot,
            field,
        })
    }
}

/// A convergence study.
#[derive(Clone, Debug)]
pub struct Study {
    /// What varies.
    pub vary: Vary,
    /// Levels.
    pub levels: usize,
    /// First levels that the rates leave out.
    pub skip: usize,
    /// Name, quantity, rate and tolerance of each check.
    pub checks: Vec<(String, Quantity, f64, f64)>,
}

/// The whole table, resolved.
#[derive(Clone, Debug, Default)]
pub struct Expectations {
    /// Exact solution per field, one value per component; the exact
    /// eigenvalues under `eigen`.
    pub exact: BTreeMap<String, Vec<Val>>,
    /// The errors count only the points where this is positive.
    pub within: Option<Val>,
    /// Expected values.
    pub entries: Vec<Entry>,
    /// The study, if any.
    pub study: Option<Study>,
}

impl Expectations {
    /// Reads and checks the table; `fields` are the unknowns with their
    /// units and component counts, `modules` the names of the
    /// postprocessors, `eigen` the unit of the eigenvalues.
    pub fn read(
        doc: &ProblemFile,
        ucx: &UnitCtx,
        fields: &[Field],
        modules: &[String],
        times: Option<&Times>,
        eigen: Option<Unit>,
        d: &mut Diags,
    ) -> Expectations {
        let mut out = Expectations::default();
        let Some(table) = &doc.expect else {
            return out;
        };
        if fields.is_empty() {
            return out;
        }
        let mut exact: Vec<_> = table.exact.iter().collect();
        exact.sort_by_key(|e| e.0);
        for (f, v) in exact {
            let p = format!("expect.exact.{f}");
            let Some((_, unit, ncomp)) = fields.iter().find(|x| x.0 == *f) else {
                if f == EIGEN {
                    match ucx.values(v, UnitCtx::components(v)) {
                        Ok(v) => {
                            out.exact.insert(f.clone(), v);
                        }
                        Err(e) => {
                            d.error(codes::PLAN_BAD_VALUE, &p, e);
                        }
                    }
                    continue;
                }
                let known: Vec<String> = fields.iter().map(|n| n.0.clone()).collect();
                d.no_field(&p, f, &known);
                continue;
            };
            match ucx.values(v, *ncomp) {
                Ok(v) => {
                    ucx.same("the exact solution", v[0].unit(), *unit, &p, d);
                    out.exact.insert(f.clone(), v);
                }
                Err(e) => {
                    d.error(codes::PLAN_BAD_VALUE, &p, e);
                }
            }
        }
        if let Some(v) = &table.where_ {
            match ucx.values(v, 1) {
                Ok(v) => out.within = v.into_iter().next(),
                Err(e) => {
                    d.error(codes::PLAN_BAD_VALUE, "expect.where", e);
                }
            }
        }
        let quantity = |s: &str, p: &str, exact: &BTreeMap<_, _>, d: &mut Diags| {
            match Quantity::parse(s, fields, modules) {
                Ok(q) => {
                    let needs = match &q {
                        Quantity::ErrorL2(f) | Quantity::ErrorGrad(f) => Some(f.as_str()),
                        Quantity::ErrorEigen => Some(EIGEN),
                        _ => None,
                    };
                    if let Some(f) = needs {
                        if !exact.contains_key(f) {
                            d.error(
                                codes::PLAN_MISSING_KEY,
                                p,
                                format!("{s} needs the exact solution: add [expect.exact] {f} = {{ expr = ... }}"),
                            );
                        }
                    }
                    Some(q)
                }
                Err(e) => {
                    d.error(codes::PLAN_BAD_VALUE, p, e);
                    None
                }
            }
        };
        let mut entries: Vec<_> = table.extra.iter().collect();
        entries.sort_by_key(|e| e.0);
        for (name, e) in entries {
            let p = format!("expect.\"{name}\"");
            let (key, late) = match name.split_once(" at ") {
                Some((q, t)) => (q.trim(), Some(t.trim())),
                None => (name.as_str(), None),
            };
            let Some(q) = quantity(e.quantity.as_deref().unwrap_or(key), &p, &out.exact, d) else {
                continue;
            };
            let late =
                late.map(|t| fem_schema::generated::problem::Quantity::String(t.to_string()));
            let at = match e.at.as_ref().or(late.as_ref()) {
                None => None,
                Some(q) => match ucx.time(q, &p, d) {
                    Some((t, u)) => {
                        // Load stepping has a unit of its own.
                        let unit = times.map_or(u, |x| x.unit);
                        match ucx.time_in(t, u, unit, &p, d) {
                            Some(t) => Some(t),
                            None => continue,
                        }
                    }
                    None => continue,
                },
            };
            if let (Some(t), Some(ts)) = (at, times) {
                let tol = 1e-9 * (ts.end - ts.start);
                if !ts.outputs.iter().any(|o| (o - t).abs() <= tol) {
                    d.error(
                        codes::PLAN_PROBLEM,
                        &p,
                        format!("t = {t} is not an output time"),
                    )
                    .help = Some("add it to [output] times".into());
                }
            }
            let (value, unit) = match ucx.quantity(&e.value) {
                Ok(v) => v,
                Err(m) => {
                    d.error(codes::PLAN_BAD_VALUE, &p, m);
                    continue;
                }
            };
            let near = match e.atol.as_ref().map(|a| ucx.quantity(a)).transpose() {
                Ok(a) => a,
                Err(m) => {
                    d.error(codes::PLAN_BAD_VALUE, &p, m);
                    continue;
                }
            };
            // 0 is the same in every unit: atol then says which one.
            let bare = value == 0.0 && unit == Unit::ONE;
            let unit = match (bare, near) {
                (true, Some((_, u))) => u,
                _ => unit,
            };
            let atol = near.map(|(a, u)| {
                ucx.same("atol", u, unit, &p, d);
                a
            });
            if !bare || near.is_some() {
                has_unit(&q, unit, fields, eigen, ucx, &p, d);
            }
            if e.rtol.is_none() && atol.is_none() {
                d.error(
                    codes::PLAN_MISSING_KEY,
                    &p,
                    "say how close: add rtol, atol or both",
                );
            }
            out.entries.push(Entry {
                name: name.clone(),
                quantity: q,
                at,
                value,
                unit,
                rtol: e.rtol.unwrap_or(0.0),
                atol: atol.unwrap_or(0.0),
            });
        }
        if let Some(c) = &table.convergence {
            let p = "expect.convergence";
            let vary = match c.vary {
                ConvergenceVary::MeshRefine => Vary::Mesh,
                ConvergenceVary::TimeDt0 => Vary::Dt,
                ConvergenceVary::Adapt => Vary::Adapt,
            };
            let at = "expect.convergence.vary";
            match (vary, &doc.adapt) {
                (Vary::Adapt, None) => {
                    let x = d.error(
                        codes::PLAN_MISSING_KEY,
                        at,
                        "vary = \"adapt\" needs an [adapt] table",
                    );
                    x.help = Some("add [adapt] with levels, the number of meshes".into());
                }
                (Vary::Adapt, Some(_)) if c.levels.is_some() => {
                    let m = "with vary = \"adapt\" the meshes are those of [adapt]: give its levels instead";
                    d.error(codes::PLAN_BAD_VALUE, "expect.convergence.levels", m);
                }
                (Vary::Mesh | Vary::Dt, Some(_)) => {
                    let m = "[adapt] already changes the mesh from level to level: use vary = \"adapt\" or leave the table out";
                    d.error(codes::PLAN_BAD_VALUE, at, m);
                }
                _ => {}
            }
            if vary == Vary::Dt && times.is_none() {
                d.error(
                    codes::PLAN_PROBLEM,
                    "expect.convergence.vary",
                    "time.dt0 needs a problem with time steps",
                );
            }
            let mut checks = Vec::new();
            if let Some(q) = quantity(&c.quantity, p, &out.exact, d) {
                checks.push(("convergence".to_string(), q, c.rate.value, c.rate.tol));
            }
            let mut more: Vec<_> = c.extra.iter().collect();
            more.sort_by_key(|e| e.0);
            for (n, r) in more {
                let p = format!("{p}.{n}");
                if let Some(q) = quantity(&r.quantity, &p, &out.exact, d) {
                    checks.push((format!("convergence.{n}"), q, r.rate.value, r.rate.tol));
                }
            }
            let skip = c.skip.map_or(0, |n| n as usize);
            let levels = match &doc.adapt {
                Some(a) => levels(a),
                None => c.levels.map_or(4, |l| l.max(2) as usize),
            };
            if skip + 2 > levels {
                let m = format!(
                    "a rate needs two levels, and {levels} without the first {skip} are fewer"
                );
                d.error(codes::PLAN_BAD_VALUE, "expect.convergence.skip", m);
            }
            out.study = Some(Study {
                vary,
                skip,
                levels,
                checks,
            });
        }
        out
    }

    /// True when some check needs `q`.
    pub fn measures(&self, q: &Quantity) -> bool {
        let study = self.study.iter().flat_map(|s| &s.checks);
        self.entries.iter().any(|e| e.quantity == *q) || study.into_iter().any(|c| c.1 == *q)
    }

    /// Everything to measure at the end of a level.
    pub fn final_quantities(&self) -> Vec<Quantity> {
        let mut v: Vec<Quantity> = self
            .entries
            .iter()
            .filter(|e| e.at.is_none())
            .map(|e| e.quantity.clone())
            .chain(
                self.study
                    .iter()
                    .flat_map(|s| s.checks.iter().map(|c| c.1.clone())),
            )
            .collect();
        v.sort();
        v.dedup();
        v
    }
}
