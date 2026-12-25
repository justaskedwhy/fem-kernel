//! Weak forms and manufactured solutions, from `data/forms.toml` and
//! `data/solutions.toml`.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde::Deserialize;
use toml::{Table, Value};

use crate::build::SIDES;

/// The components of a coefficient, as expressions; one for a scalar.
pub type Coefficient = Vec<String>;

/// A weak form that works on any mesh.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Form {
    /// Its name.
    pub name: String,
    /// What it is.
    pub about: String,
    /// The unknown has one component per dimension.
    #[serde(default)]
    pub vector: bool,
    /// Helper definitions.
    #[serde(default)]
    pub define: Vec<String>,
    /// The form, without `= 0`.
    pub weak_form: String,
    /// Its matrix is symmetric.
    #[serde(default)]
    pub symmetric: bool,
    /// It is not linear in the unknown.
    #[serde(default)]
    pub nonlinear: bool,
    /// Orders of its time derivatives, if it has any.
    #[serde(default)]
    pub orders: Vec<f64>,
    /// Its coefficients.
    #[serde(default)]
    pub coefficients: BTreeMap<String, Coefficient>,
}

impl Form {
    /// The form in a space of dimension `dim`: definitions, weak form and
    /// coefficients with that many components.
    pub fn at(&self, dim: usize) -> Form {
        let fill = |s: &String| s.replace("{dim}", &dim.to_string());
        let mut f = self.clone();
        f.define = self.define.iter().map(fill).collect();
        f.weak_form = fill(&self.weak_form);
        for c in f.coefficients.values_mut().filter(|c| c.len() == 3) {
            c.truncate(dim);
        }
        f
    }

    /// The form `= 0` as a problem file on the unit square or cube without
    /// boundary conditions, for its matrices; not made to be solved. The
    /// caller adds the modules as for [`Solution::problem`].
    pub fn problem(&self, dim: usize) -> Table {
        let f = self.at(dim);
        let n = if self.vector { dim } else { 1 };
        let still = vec!["0".to_string(); n];
        let s = Solution {
            name: f.name,
            about: f.about,
            form: self.name.clone(),
            dim,
            define: f.define,
            weak_form: format!("{} = 0", f.weak_form),
            coefficients: f.coefficients,
            exact: still.clone(),
            free: true,
            order: usize::from(self.orders.iter().any(|o| *o > 0.0)),
            initial: still,
            rate: Vec::new(),
            end: 1.0,
            example: None,
        };
        let mut p = s.problem();
        p.remove("expect");
        p
    }
}

/// An equation with a known solution.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Solution {
    /// Its name.
    pub name: String,
    /// What it is.
    pub about: String,
    /// The form of the pack it is made for.
    pub form: String,
    /// Dimension of the space.
    pub dim: usize,
    /// Helper definitions.
    #[serde(default)]
    pub define: Vec<String>,
    /// The equation.
    pub weak_form: String,
    /// Its coefficients, sources included.
    #[serde(default)]
    pub coefficients: BTreeMap<String, Coefficient>,
    /// The solution, one expression per component.
    pub exact: Vec<String>,
    /// It needs no boundary conditions.
    #[serde(default)]
    pub free: bool,
    /// Highest order of a time derivative; 0 when there is none.
    #[serde(default)]
    pub order: usize,
    /// The solution at time 0, for equations with a time derivative.
    #[serde(default)]
    pub initial: Vec<String>,
    /// Its first derivative there, when `order` is 2.
    #[serde(default)]
    pub rate: Vec<String>,
    /// Time at which a run may end.
    #[serde(default)]
    pub end: f64,
    /// The standard example with the same solution.
    pub example: Option<String>,
}

/// `{ expr = ... }`: text for a scalar, a list for a vector.
fn expr(c: &Coefficient) -> Value {
    let one = match c.as_slice() {
        [x] => Value::String(x.clone()),
        _ => c.clone().into(),
    };
    Table::from_iter([("expr".to_string(), one)]).into()
}

impl Solution {
    /// The equation as a problem file on the unit square or cube, linear
    /// elements, sides named as in [`crate::build::SIDES`], with `[expect.exact]`. The
    /// caller adds the modules: `[mesher]`, `[linalg.default]` and, for a
    /// time-dependent one, `[time_integrator]` and `time.dt0`.
    pub fn problem(&self) -> Table {
        let n = self.exact.len();
        let map = |v: Vec<(&str, Value)>| {
            Value::Table(v.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
        };
        let mut space = vec![("degree", 1.into())];
        if n > 1 {
            space.push(("components", (n as i64).into()));
        }
        let shape = if self.dim == 2 { "square" } else { "cube" };
        let mut equations = vec![("weak_form", self.weak_form.clone().into())];
        if !self.define.is_empty() {
            equations.push(("define", self.define.clone().into()));
        }
        let coefficients = self.coefficients.iter();
        let coefficients = coefficients.map(|(k, c)| (k.as_str(), expr(c))).collect();
        let mut p = vec![
            ("schema", "fem.problem/1.0".into()),
            ("meta", map(vec![("name", self.name.clone().into())])),
            ("units", map(vec![("system", "nondimensional".into())])),
            ("geometry", map(vec![("shape", shape.into())])),
            (
                "fields",
                map(vec![(
                    "u",
                    map(vec![("units", "1".into()), ("space", map(space))]),
                )]),
            ),
            ("coefficients", map(coefficients)),
            ("equations", map(equations)),
            (
                "expect",
                map(vec![("exact", map(vec![("u", expr(&self.exact))]))]),
            ),
        ];
        if !self.free {
            let on: Vec<String> = SIDES[..2 * self.dim]
                .iter()
                .map(|s| s.to_string())
                .collect();
            let bc = map(vec![
                ("field", "u".into()),
                ("on", on.into()),
                ("value", expr(&self.exact)),
            ]);
            p.push(("bc", vec![bc].into()));
        }
        if self.order > 0 {
            let mut start = vec![("value", expr(&self.initial))];
            if self.order > 1 {
                start.push(("rate", expr(&self.rate)));
            }
            p.push(("initial", map(vec![("u", map(start))])));
            p.push(("time", map(vec![("end", self.end.into())])));
        }
        p.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
    }
}

#[derive(Deserialize)]
struct Forms {
    form: Vec<Form>,
}

#[derive(Deserialize)]
struct Solutions {
    solution: Vec<Solution>,
}

static FORMS: LazyLock<Vec<Form>> = LazyLock::new(|| {
    let f: Forms = toml::from_str(include_str!("../data/forms.toml")).expect("the pack's forms");
    f.form
});

static SOLUTIONS: LazyLock<Vec<Solution>> = LazyLock::new(|| {
    let text = include_str!("../data/solutions.toml");
    let s: Solutions = toml::from_str(text).expect("the pack's solutions");
    s.solution
});

/// Every weak form.
pub fn forms() -> &'static [Form] {
    &FORMS
}

/// The weak form called `name`.
pub fn form(name: &str) -> Option<&'static Form> {
    FORMS.iter().find(|f| f.name == name)
}

/// Every manufactured solution.
pub fn solutions() -> &'static [Solution] {
    &SOLUTIONS
}

/// The manufactured solution called `name`.
pub fn solution(name: &str) -> Option<&'static Solution> {
    SOLUTIONS.iter().find(|s| s.name == name)
}
