//! The quadrature degree of every integral, as far as the problem file says
//! it, for `fem check`. The run decides with the same rule
//! (`System::degree`), from the elements it has.

use std::collections::{BTreeMap, BTreeSet};

use fem_form::{ExprId, GeomQty, Graph, Measure, NodeKind, WeakForm, derivative};

use crate::files::Place;
use crate::lower::Forms;
use crate::units::Val;

/// What a term is made of, as far as it counts for the degree.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Parts {
    /// The unknown fields in it, the one it is tested with included.
    pub fields: BTreeSet<String>,
    /// It has the position `x`.
    pub x: bool,
}

/// The parts of a term of `form`.
pub fn parts(form: &WeakForm, id: ExprId) -> Parts {
    fn walk(g: &Graph, form: &WeakForm, id: ExprId, seen: &mut BTreeSet<ExprId>, out: &mut Parts) {
        if !seen.insert(id) {
            return;
        }
        match &g.node(id).kind {
            NodeKind::Trial(f) | NodeKind::Known(f) => _ = out.fields.insert(f.clone()),
            NodeKind::Test(v) => out.fields.extend(form.test_fields.get(v).cloned()),
            NodeKind::Geom(GeomQty::X) => out.x = true,
            _ => {}
        }
        g.args(id)
            .into_iter()
            .for_each(|a| walk(g, form, a, seen, out));
    }
    let mut out = Parts::default();
    walk(&form.graph, form, id, &mut BTreeSet::new(), &mut out);
    out
}

/// The fields that hang together through the terms, each with itself:
/// `rows` has the fields of each row.
pub fn coupled(rows: &[(usize, BTreeSet<usize>)], from: usize) -> BTreeSet<usize> {
    let mut out = BTreeSet::from([from]);
    loop {
        let n = out.len();
        for (row, fields) in rows {
            if out.contains(row) || fields.iter().any(|f| out.contains(f)) {
                out.insert(*row);
                out.extend(fields);
            }
        }
        if out.len() == n {
            return out;
        }
    }
}

/// Test field and measure.
type Key = (usize, String);

/// The integrals with one test function and one measure.
struct Sum {
    fields: BTreeSet<usize>,
    /// The highest degree of a coefficient, a known field or `x`.
    coefficient: u8,
    /// That of an unknown.
    unknown: u8,
    /// The degree of the qp_state field that it reads.
    points: Option<u8>,
}

impl Sum {
    fn degree(&self, forms: &Forms, other: u8) -> u8 {
        (self.points.or(forms.quadrature_degree)).unwrap_or(other)
    }
}

/// `dx`, `ds("left", "right")`.
fn text(m: &Measure) -> String {
    let tags: Vec<String> = m.tags.iter().map(|t| format!("\"{t}\"")).collect();
    match tags.is_empty() {
        true => m.kind.name().into(),
        false => format!("{}({})", m.kind.name(), tags.join(", ")),
    }
}

impl Forms {
    fn order_of(&self, name: &str, test: u8) -> u8 {
        if let Some((_, v)) = self.coeffs.get(name) {
            return match v.iter().any(|v| matches!(v, Val::Expr(..))) {
                true => test + 1,
                false => 0,
            };
        }
        if let Some(f) = self.tables.get(name) {
            return match f.place {
                Place::Cells | Place::Points => 0,
                Place::Dofs => test,
                Place::Nodes | Place::ByCount => 1,
            };
        }
        let of = self.fields.iter().find(|f| f.name == name);
        of.map_or(0, |f| f.degree)
    }

    fn sums(&self, form: &WeakForm) -> BTreeMap<Key, Sum> {
        let at = |n: &str| self.fields.iter().position(|f| f.name == n);
        let mut out: BTreeMap<Key, Sum> = BTreeMap::new();
        for t in &form.terms {
            let g = &form.graph;
            let has = parts(form, t.expr);
            let test = find(g, t.expr, &|k| match k {
                NodeKind::Test(v) => form.test_fields.get(v).cloned(),
                _ => None,
            });
            let Some(row) = test.into_iter().next().and_then(|n| at(&n)) else {
                continue;
            };
            let order = self.fields[row].degree;
            let known = find(g, t.expr, &|k| match k {
                NodeKind::Coef(n) | NodeKind::Known(n) => Some(n.clone()),
                _ => None,
            });
            let point = |n: &String| self.points.iter().find(|p| p.name == *n);
            let points = known.iter().find_map(point).map(|p| p.degree);
            let known = known.iter().map(|n| self.order_of(n, order));
            let trial = find(g, t.expr, &|k| match k {
                NodeKind::Trial(n) => Some(n.clone()),
                _ => None,
            });
            let trial = trial.iter().map(|n| self.order_of(n, order)).max();
            let x = if has.x { order + 1 } else { 0 };
            let sum = out.entry((row, text(&t.measure))).or_insert_with(|| Sum {
                fields: BTreeSet::new(),
                coefficient: 0,
                unknown: 0,
                points: None,
            });
            sum.fields.extend(has.fields.iter().filter_map(|n| at(n)));
            sum.unknown = sum.unknown.max(trial.unwrap_or(0));
            sum.points = sum.points.or(points);
            sum.coefficient = known.chain([x, sum.coefficient]).max().unwrap_or(0);
        }
        out
    }

    /// One line for each integral: `quadrature of dx for u: degree 2`.
    /// `straight`: every cell is a simplex with straight sides.
    pub fn degrees(&self, straight: bool) -> Vec<String> {
        if self.module.is_some() {
            return Vec::new();
        }
        let mut found: BTreeMap<Key, [Option<u8>; 2]> = BTreeMap::new();
        let mut note = |key: &Key, k: usize, degree: u8| {
            let e = &mut found.entry(key.clone()).or_default()[k];
            *e = (*e).max(Some(degree));
        };
        let order = |i: usize| self.fields[i].degree;
        // Matrices with a rule of their own.
        let matrix = |form: &WeakForm, note: &mut dyn FnMut(&Key, usize, u8)| {
            for (j, u) in self.fields.iter().enumerate() {
                let Ok(df) = derivative(form, &u.name) else {
                    continue;
                };
                for (key, s) in self.sums(&df) {
                    let own = order(key.0) + order(j) + s.coefficient;
                    note(&key, 0, s.degree(self, own));
                }
            }
        };
        let mut vectors: BTreeMap<Key, (BTreeSet<usize>, u8)> = BTreeMap::new();
        for e in &self.eqs {
            let form = match self.transient() {
                true => e.time.rhs.as_ref(),
                false => Some(&e.form),
            };
            for a in &e.time.atoms {
                if self.transient() {
                    matrix(&a.form, &mut note);
                }
            }
            for (key, s) in form.into_iter().flat_map(|f| self.sums(f)) {
                let own = order(key.0) + s.unknown.max(s.coefficient);
                let e = vectors.entry(key).or_default();
                e.1 = e.1.max(s.degree(self, own));
                e.0.extend(s.fields);
            }
            if let Some(f) = form.filter(|_| !self.nonlinear && straight) {
                matrix(f, &mut note);
            }
        }
        // The derivative of a vector has the rule of the vector, and rows
        // that hang together have the same one.
        for key in vectors.keys() {
            let same = |k: &&Key| k.1 == key.1;
            let rows: Vec<(usize, BTreeSet<usize>)> = (vectors.keys().filter(same))
                .map(|k| (k.0, vectors[k].0.clone()))
                .collect();
            let with = coupled(&rows, key.0);
            let all = (vectors.iter()).filter(|(k, _)| k.1 == key.1 && with.contains(&k.0));
            let degree = all.map(|(_, v)| v.1).max().unwrap_or(0);
            note(key, 1, degree);
        }
        let line = |(key, [matrix, vector]): (Key, [Option<u8>; 2])| {
            let degree = match (matrix, vector) {
                (Some(a), Some(b)) if a != b => {
                    format!("{a} for the matrix, {b} for the vector")
                }
                (a, b) => a.or(b).unwrap_or(0).to_string(),
            };
            let field = &self.fields[key.0].name;
            format!("quadrature of {} for {field}: degree {degree}", key.1)
        };
        found.into_iter().map(line).collect()
    }
}

/// What `f` finds in an expression.
fn find(g: &Graph, id: ExprId, f: &dyn Fn(&NodeKind) -> Option<String>) -> BTreeSet<String> {
    let (mut out, mut todo, mut seen) = (BTreeSet::new(), vec![id], BTreeSet::new());
    while let Some(id) = todo.pop() {
        if seen.insert(id) {
            out.extend(f(&g.node(id).kind));
            todo.extend(g.args(id));
        }
    }
    out
}
