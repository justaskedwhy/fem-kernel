//! Evaluates the `[expect]` table at report time: single values, and the
//! rates of convergence studies. fem-plan reads and checks the table.

use std::collections::BTreeMap;

use fem_plan::expect::{Expectations, Quantity, Vary};
use fem_units::Unit;
use serde_json::{Value, json};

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
    /// The unit of these, when they have one.
    pub unit: Option<Unit>,
    /// In a study: which of its levels a single value is from.
    pub level: Option<String>,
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
            unit: None,
            level: None,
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
        if let Some(u) = self.unit {
            v["unit"] = json!(u.canonical());
        }
        if let Some(l) = &self.level {
            v["level"] = json!(l);
        }
        v
    }
}

impl std::fmt::Display for ExpectResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let unit = self.unit.map(|u| format!(" {}", u.readable()));
        let unit = unit.unwrap_or_default();
        write!(
            f,
            "{} {}: {}{unit} (expected {}{unit} within {:.2e}",
            if self.passed { "pass" } else { "FAIL" },
            self.name,
            number(self.value),
            fem_schema::words::number(self.expected),
            self.allowed
        )?;
        match &self.level {
            Some(l) => write!(f, "; {l})"),
            None => write!(f, ")"),
        }
    }
}

/// Six decimals, with a power of ten for the very small and the very large.
fn number(v: f64) -> String {
    match v.abs() {
        a if a == 0.0 || (1e-3..1e6).contains(&a) => format!("{v:.6}"),
        _ => format!("{v:.6e}"),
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

/// Checks everything. `at` gives the values of entries with a time.
pub fn check(
    expect: &Expectations,
    levels: &[Level],
    at: &BTreeMap<String, f64>,
) -> Vec<ExpectResult> {
    let mut out = Vec::new();
    for e in &expect.entries {
        let value = match e.at {
            Some(_) => at.get(&e.name).copied(),
            None => levels
                .last()
                .and_then(|l| l.values.get(&e.quantity).copied()),
        };
        let mut r = ExpectResult::new(
            &e.name,
            value.unwrap_or(f64::NAN),
            e.value,
            e.atol + e.rtol * e.value.abs(),
        );
        r.unit = Some(e.unit).filter(|u| *u != Unit::ONE);
        r.level = expect.study.as_ref().map(|s| {
            let n = levels.len();
            match s.vary {
                Vary::Dt => format!("level {n} of {n}, the smallest step"),
                _ => format!("level {n} of {n}, the finest mesh"),
            }
        });
        out.push(r);
    }
    for (name, q, rate, tol) in expect.study.iter().flat_map(|s| &s.checks) {
        let vary = expect.study.as_ref().map(|s| s.vary);
        let skip = expect.study.as_ref().map_or(0, |s| s.skip);
        let points: Vec<(f64, f64)> = levels
            .iter()
            .skip(skip)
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
    use fem_plan::expect::{Entry, Study};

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
                skip: 0,
                checks: vec![("a".into(), q.clone(), 3.0, 0.1), ("b".into(), q, 2.0, 0.1)],
            }),
            ..Expectations::default()
        };
        let r = check(&e, &levels, &BTreeMap::new());
        assert!((r[0].value - 3.0).abs() < 1e-12);
        assert!(r[0].passed && !r[1].passed);
    }

    #[test]
    fn a_missing_or_non_finite_value_fails() {
        let e = Expectations {
            entries: vec![Entry {
                name: "max.u".into(),
                quantity: Quantity::Max("u".into(), fem_plan::expect::Part::Value),
                at: None,
                value: 1.0,
                unit: Unit::ONE,
                rtol: 1.0,
                atol: 1.0,
            }],
            ..Expectations::default()
        };
        let r = check(&e, &[], &BTreeMap::new());
        assert!(!r[0].passed);
        assert_eq!(
            r[0].to_json(),
            json!({"name": "max.u", "passed": false, "expected": 1.0})
        );
    }
}
