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
//! [expect.convergence.h1]
//! quantity = "error.h1"
//! rate = { value = 1.0, tol = 0.1 }
//!
//! [expect]
//! "max.u" = { value = 1.0, rtol = 1e-2 }
//! ```
//!
//! Quantities: `error.l2`, `error.h1` (the L2 norm of the error's
//! gradient), `max`, `min`, each with `.<field>` when the problem has
//! several, `newton.iterations` (the most any solve took), `energy.drift`
//! (largest relative change of the energy u'Mu'/2 + uKu/2 over the run),
//! `eigen.value[k]`, `error.eigen` (largest relative error of the
//! eigenvalues listed in `[expect.exact] eigen`), and what postprocessors
//! return, as `<module>.<scalar>`, e.g. `probe.T[0]`. A time goes in `at`,
//! or at the end of the name: `"max.T at 600 s"`.

use std::collections::BTreeMap;

use fem_ids::codes;
use fem_schema::generated::problem::{ConvergenceVary, ProblemFile};
use fem_units::Unit;
use serde_json::{Value, json};

use crate::diag::Diags;
use crate::resolve::Times;
use crate::units::{Check, UnitCtx, Val};

/// Key of the exact eigenvalues in `[expect.exact]`.
pub const EIGEN: &str = "eigen";

/// What is measured.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Quantity {
    /// L2 norm of the error of a field.
    ErrorL2(String),
    /// L2 norm of the gradient of the error.
    ErrorH1(String),
    /// Largest dof value.
    Max(String),
    /// Smallest dof value.
    Min(String),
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

impl Quantity {
    /// Its field, if it has one.
    pub fn field(&self) -> Option<&str> {
        match self {
            Quantity::ErrorL2(f) | Quantity::ErrorH1(f) | Quantity::Max(f) | Quantity::Min(f) => {
                Some(f)
            }
            _ => None,
        }
    }

    fn parse(s: &str, fields: &[(String, Unit)], modules: &[String]) -> Result<Quantity, String> {
        type Make = fn(String) -> Quantity;
        let kinds: [(&str, Make); 4] = [
            ("error.l2", Quantity::ErrorL2),
            ("error.h1", Quantity::ErrorH1),
            ("max", Quantity::Max),
            ("min", Quantity::Min),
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
        for (name, make) in kinds {
            let Some(rest) = s.strip_prefix(name) else {
                continue;
            };
            let field = match rest.strip_prefix('.') {
                Some(f) => f.to_string(),
                None if rest.is_empty() => match fields {
                    [(f, _)] => f.clone(),
                    _ => return Err(format!("{s}: name the field, e.g. {name}.{}", fields[0].0)),
                },
                None => continue,
            };
            if !fields.iter().any(|(f, _)| *f == field) {
                return Err(format!("{s}: {field} is not an unknown field"));
            }
            return Ok(make(field));
        }
        Err(format!(
            "unknown quantity \"{s}\" (use error.l2, error.h1, max, min, newton.iterations, energy.drift, eigen.value[k], error.eigen or a scalar of a postprocessor)"
        ))
    }
}

impl std::fmt::Display for Quantity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Quantity::ErrorL2(n) => write!(f, "error.l2.{n}"),
            Quantity::ErrorH1(n) => write!(f, "error.h1.{n}"),
            Quantity::Max(n) => write!(f, "max.{n}"),
            Quantity::Min(n) => write!(f, "min.{n}"),
            Quantity::NewtonIterations => f.write_str("newton.iterations"),
            Quantity::EnergyDrift => f.write_str("energy.drift"),
            Quantity::EigenValue(k) => write!(f, "eigen.value[{k}]"),
            Quantity::ErrorEigen => f.write_str("error.eigen"),
            Quantity::Scalar(n) => f.write_str(n),
        }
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
}

/// A convergence study.
#[derive(Clone, Debug)]
pub struct Study {
    /// What varies.
    pub vary: Vary,
    /// Levels.
    pub levels: usize,
    /// Name, quantity, rate and tolerance of each check.
    pub checks: Vec<(String, Quantity, f64, f64)>,
}

/// The whole table, resolved.
#[derive(Clone, Debug, Default)]
pub struct Expectations {
    /// Exact solution per field, one value per component; the exact
    /// eigenvalues under `eigen`.
    pub exact: BTreeMap<String, Vec<Val>>,
    /// Expected values.
    pub entries: Vec<Entry>,
    /// The study, if any.
    pub study: Option<Study>,
}

/// One result, for run.json and the console.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpectResult {
    /// Its name.
    pub name: String,
    /// True when it held.
    pub passed: bool,
    /// What was found.
    pub value: f64,
    /// What was expected.
    pub expected: f64,
    /// |value - expected|.
    pub error: f64,
    /// Largest `error` allowed.
    pub allowed: f64,
}

impl ExpectResult {
    fn new(name: &str, value: f64, expected: f64, allowed: f64) -> ExpectResult {
        let error = (value - expected).abs();
        ExpectResult {
            name: name.into(),
            passed: error <= allowed,
            value,
            expected,
            error,
            allowed,
        }
    }

    /// As in run.json; numbers that are not finite are left out.
    pub fn to_json(&self) -> Value {
        let mut v = json!({"name": self.name, "passed": self.passed});
        for (k, x) in [
            ("value", self.value),
            ("expected", self.expected),
            ("error", self.error),
        ] {
            if x.is_finite() {
                v[k] = json!(x);
            }
        }
        v
    }
}

impl std::fmt::Display for ExpectResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} {}: {:.6} (expected {} within {:.2e})",
            if self.passed { "pass" } else { "FAIL" },
            self.name,
            self.value,
            self.expected,
            self.allowed
        )
    }
}

/// What one level measured.
#[derive(Clone, Debug)]
pub struct Level {
    /// Cells.
    pub cells: usize,
    /// Topological dimension.
    pub dim: u8,
    /// Dofs.
    pub dofs: usize,
    /// First time step, for transient runs.
    pub dt: Option<f64>,
    /// Measured values.
    pub values: BTreeMap<Quantity, f64>,
}

impl Expectations {
    /// Reads and checks the table; `fields` are the unknowns with their
    /// units and component counts, `modules` the names of the
    /// postprocessors.
    pub fn read(
        doc: &ProblemFile,
        ucx: &UnitCtx,
        fields: &[(String, Unit, usize)],
        modules: &[String],
        times: Option<&Times>,
        d: &mut Diags,
    ) -> Expectations {
        let mut out = Expectations::default();
        let Some(table) = &doc.expect else {
            return out;
        };
        let names: Vec<(String, Unit)> = fields.iter().map(|f| (f.0.clone(), f.1)).collect();
        if names.is_empty() {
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
                            d.error(codes::PLAN_PROBLEM, &p, e);
                        }
                    }
                    continue;
                }
                d.error(
                    codes::PLAN_PROBLEM,
                    &p,
                    format!("{f} is not an unknown field"),
                );
                continue;
            };
            match ucx.values(v, *ncomp) {
                Ok(v) => {
                    let u = v[0].unit();
                    if u != *unit && ucx.check == Check::Error {
                        d.error(
                            codes::UNITS_MISMATCH,
                            &p,
                            format!(
                                "the exact solution has unit {}, the field has {}",
                                u.canonical(),
                                unit.canonical()
                            ),
                        );
                    }
                    out.exact.insert(f.clone(), v);
                }
                Err(e) => {
                    d.error(codes::PLAN_PROBLEM, &p, e);
                }
            }
        }
        let quantity = |s: &str, p: &str, exact: &BTreeMap<_, _>, d: &mut Diags| {
            match Quantity::parse(s, &names, modules) {
                Ok(q) => {
                    let needs = match &q {
                        Quantity::ErrorL2(f) | Quantity::ErrorH1(f) => Some(f.as_str()),
                        Quantity::ErrorEigen => Some(EIGEN),
                        _ => None,
                    };
                    if let Some(f) = needs {
                        if !exact.contains_key(f) {
                            d.error(
                                codes::PLAN_PROBLEM,
                                p,
                                format!("{s} needs the exact solution: add [expect.exact] {f} = {{ expr = ... }}"),
                            );
                        }
                    }
                    Some(q)
                }
                Err(e) => {
                    d.error(codes::PLAN_PROBLEM, p, e);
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
            let at = match (&e.at, late) {
                (Some(t), _) => Some(ucx.time(t)),
                (None, Some(t)) => Some(ucx.time(
                    &fem_schema::generated::problem::Quantity::String(t.to_string()),
                )),
                _ => None,
            };
            let at = match at.transpose() {
                Ok(t) => t.map(|t| t.0),
                Err(m) => {
                    d.error(codes::PLAN_PROBLEM, &p, m);
                    continue;
                }
            };
            if let (Some(t), Some(ts)) = (at, times) {
                let tol = 1e-9 * (ts.end - ts.start);
                if !ts.outputs.iter().any(|o| (o - t).abs() <= tol) {
                    d.error(
                        codes::PLAN_PROBLEM,
                        &p,
                        format!("t = {t} is not an output time; add it to [output] times"),
                    );
                }
            }
            let (value, unit) = match ucx.quantity(&e.value) {
                Ok(v) => v,
                Err(m) => {
                    d.error(codes::PLAN_PROBLEM, &p, m);
                    continue;
                }
            };
            let atol = match e.atol.as_ref().map(|a| ucx.quantity(a)).transpose() {
                Ok(a) => a.map(|a| a.0),
                Err(m) => {
                    d.error(codes::PLAN_PROBLEM, &p, m);
                    continue;
                }
            };
            // Norms of a dimensional field have units with half powers of
            // the length, which the grammar cannot write: only point values
            // are compared.
            if let Quantity::Max(f) | Quantity::Min(f) = &q {
                let want = names.iter().find(|n| n.0 == *f).map(|n| n.1);
                if want != Some(unit) && ucx.check == Check::Error {
                    d.error(
                        codes::UNITS_MISMATCH,
                        &p,
                        format!("value has unit {}, unlike the field {f}", unit.canonical()),
                    );
                }
            }
            if e.rtol.is_none() && atol.is_none() {
                d.error(
                    codes::PLAN_PROBLEM,
                    &p,
                    "say how close: add rtol, atol or both",
                );
            }
            out.entries.push(Entry {
                name: name.clone(),
                quantity: q,
                at,
                value,
                rtol: e.rtol.unwrap_or(0.0),
                atol: atol.unwrap_or(0.0),
            });
        }
        if let Some(c) = &table.convergence {
            let p = "expect.convergence";
            let vary = match c.vary {
                ConvergenceVary::MeshRefine => Vary::Mesh,
                ConvergenceVary::TimeDt0 => Vary::Dt,
            };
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
            out.study = Some(Study {
                vary,
                levels: c.levels.map_or(4, |l| l.max(2) as usize),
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

    /// Checks everything. `at` gives the values of entries with a time.
    pub fn check(&self, levels: &[Level], at: &BTreeMap<String, f64>) -> Vec<ExpectResult> {
        let mut out = Vec::new();
        for e in &self.entries {
            let value = match e.at {
                Some(_) => at.get(&e.name).copied(),
                None => levels
                    .last()
                    .and_then(|l| l.values.get(&e.quantity).copied()),
            };
            out.push(ExpectResult::new(
                &e.name,
                value.unwrap_or(f64::NAN),
                e.value,
                e.atol + e.rtol * e.value.abs(),
            ));
        }
        for (name, q, rate, tol) in self.study.iter().flat_map(|s| &s.checks) {
            let vary = self.study.as_ref().map(|s| s.vary);
            let points: Vec<(f64, f64)> = levels
                .iter()
                .filter_map(|l| {
                    let h = match vary {
                        Some(Vary::Dt) => l.dt?,
                        _ => (l.cells as f64).powf(-1.0 / f64::from(l.dim.max(1))),
                    };
                    Some((h.ln(), l.values.get(q)?.ln()))
                })
                .collect();
            out.push(ExpectResult::new(name, slope(&points), *rate, *tol));
        }
        out
    }
}

/// Least-squares slope of `y` over `x`: the observed order.
fn slope(p: &[(f64, f64)]) -> f64 {
    let n = p.len() as f64;
    let (mx, my) = (
        p.iter().map(|q| q.0).sum::<f64>() / n,
        p.iter().map(|q| q.1).sum::<f64>() / n,
    );
    let sxy: f64 = p.iter().map(|q| (q.0 - mx) * (q.1 - my)).sum();
    let sxx: f64 = p.iter().map(|q| (q.0 - mx).powi(2)).sum();
    sxy / sxx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fitted_rate_is_the_order() {
        let q = Quantity::ErrorL2("u".into());
        let levels: Vec<Level> = (0..4)
            .map(|k| Level {
                cells: 4usize.pow(k + 1),
                dim: 2,
                dofs: 0,
                dt: None,
                values: [(q.clone(), 3.0 * 0.5f64.powi(3 * k as i32))].into(),
            })
            .collect();
        let e = Expectations {
            study: Some(Study {
                vary: Vary::Mesh,
                levels: 4,
                checks: vec![("a".into(), q.clone(), 3.0, 0.1), ("b".into(), q, 2.0, 0.1)],
            }),
            ..Expectations::default()
        };
        let r = e.check(&levels, &BTreeMap::new());
        assert!((r[0].value - 3.0).abs() < 1e-12);
        assert!(r[0].passed && !r[1].passed);
    }

    #[test]
    fn a_missing_or_non_finite_value_fails() {
        let e = Expectations {
            entries: vec![Entry {
                name: "max.u".into(),
                quantity: Quantity::Max("u".into()),
                at: None,
                value: 1.0,
                rtol: 1.0,
                atol: 1.0,
            }],
            ..Expectations::default()
        };
        let r = e.check(&[], &BTreeMap::new());
        assert!(!r[0].passed);
        assert_eq!(
            r[0].to_json(),
            json!({"name": "max.u", "passed": false, "expected": 1.0})
        );
    }
}
