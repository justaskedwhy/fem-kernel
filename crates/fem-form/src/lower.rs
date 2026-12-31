//! Lowering: AST -> checked graph. Expands defines and macros (D-031,
//! D-032), resolves names, infers shapes and units, splits the form into
//! terms with one measure each, and checks every term (D-028, D-015).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::Arc;

use fem_units::Unit;

use crate::check::{Deg, degree};
use crate::error::{FormError, Result, Span, did_you_mean};
use crate::graph::{ExprId, GeomQty, Graph, GraphCtx, NodeKind, Side, TimeOp};
use crate::ops::{BUILTINS, Op};
use crate::parse::{Ast, AstKind, BinOp, parse, parse_expr, split_define};
use crate::shape::Shape;
use crate::symbols::{FieldInfo, OpSig, Symbols, TimeArg, TimeUse};

/// Where a term is integrated.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MeasureKind {
    /// Cells.
    Dx,
    /// Boundary facets.
    Ds,
    /// Interior facets.
    #[allow(clippy::upper_case_acronyms)]
    DS,
}

impl MeasureKind {
    /// `dx`, `ds` or `dS`.
    pub fn name(self) -> &'static str {
        match self {
            MeasureKind::Dx => "dx",
            MeasureKind::Ds => "ds",
            MeasureKind::DS => "dS",
        }
    }

    pub(crate) fn from_name(n: &str) -> Option<MeasureKind> {
        match n {
            "dx" => Some(MeasureKind::Dx),
            "ds" => Some(MeasureKind::Ds),
            "dS" => Some(MeasureKind::DS),
            _ => None,
        }
    }
}

/// A measure with optional tags, e.g. `ds("left")`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Measure {
    /// Cells, boundary or interior facets.
    pub kind: MeasureKind,
    /// Region tags; empty = everywhere.
    pub tags: Vec<String>,
}

/// One integral: `expr * measure`.
#[derive(Clone, Debug, PartialEq)]
pub struct Term {
    /// Where.
    pub measure: Measure,
    /// The integrand (sign included).
    pub expr: ExprId,
}

/// A checked weak form: every term is a scalar, linear in the test
/// function, and all terms have the same unit.
#[derive(Clone, Debug, PartialEq)]
pub struct WeakForm {
    /// The graph (compact: only what the terms reach).
    pub graph: Arc<Graph>,
    /// Trial fields.
    pub trial: Vec<String>,
    /// Test functions.
    pub test: Vec<String>,
    /// The field of each test function.
    pub test_fields: BTreeMap<String, String>,
    /// Shape and unit of every trial field.
    pub fields: BTreeMap<String, FieldInfo>,
    /// The terms.
    pub terms: Vec<Term>,
    /// Unit of every integrated term (integrand unit times measure unit).
    pub unit: Unit,
    /// The time operators it uses (D-139), each once.
    pub time_uses: Vec<TimeUse>,
}

impl WeakForm {
    /// One term as text, e.g. `rho_c*dt(u)*v*dx`.
    pub fn term_text(&self, i: usize) -> String {
        let t = &self.terms[i];
        // A sum without parentheses would leave its first parts without a measure.
        let mut s = wrap(&self.graph, t.expr, 20);
        s.push('*');
        s.push_str(t.measure.kind.name());
        if !t.measure.tags.is_empty() {
            let tags: Vec<String> = t.measure.tags.iter().map(|x| format!("\"{x}\"")).collect();
            let _ = write!(s, "({})", tags.join(", "));
        }
        s
    }

    /// The whole form as text.
    pub fn text(&self) -> String {
        let parts: Vec<String> = (0..self.terms.len()).map(|i| self.term_text(i)).collect();
        if parts.is_empty() {
            "0".into()
        } else {
            parts.join(" + ")
        }
    }

    /// The form with the other sign, as when it goes to the right of `=`.
    pub fn negated(&self) -> Result<WeakForm> {
        let mut g = (*self.graph).clone();
        let mut terms = self.terms.clone();
        for t in &mut terms {
            t.expr = match &g.node(t.expr).kind {
                NodeKind::Op(Op::Neg, x) => x[0],
                _ => g.op(Op::Neg, &[t.expr])?,
            };
        }
        WeakForm::rebuild(&g, terms, self.trial.clone(), self)
    }

    /// Builds a form from terms in `graph`, compacting the graph and
    /// running the term checks again (used after rewrites).
    pub(crate) fn rebuild(
        graph: &Graph,
        terms: Vec<Term>,
        trial: Vec<String>,
        base: &WeakForm,
    ) -> Result<WeakForm> {
        let roots: Vec<ExprId> = terms.iter().map(|t| t.expr).collect();
        let (g, new_roots) = graph.compact(&roots);
        let terms: Vec<Term> = terms
            .into_iter()
            .zip(new_roots)
            .map(|(t, e)| Term {
                measure: t.measure,
                expr: e,
            })
            .collect();
        let mut form = WeakForm {
            graph: Arc::new(g),
            trial,
            test: base.test.clone(),
            test_fields: base.test_fields.clone(),
            fields: base.fields.clone(),
            terms,
            unit: base.unit,
            time_uses: base.time_uses.clone(),
        };
        form.check_terms(None)?;
        form.unit = form.first_unit()?.unwrap_or(base.unit);
        Ok(form)
    }

    /// Unit of the first integrated term.
    pub(crate) fn first_unit(&self) -> Result<Option<Unit>> {
        let Some(t) = self.terms.first() else {
            return Ok(None);
        };
        let u = self
            .graph
            .node(t.expr)
            .unit
            .mul(measure_unit(self.graph.ctx(), t.measure.kind)?)
            .map_err(|e| FormError::Units(e.to_string()))?;
        Ok(Some(u))
    }

    /// Checks every term: scalar, linear in the test function, units.
    pub(crate) fn check_terms(&self, spans: Option<(&str, &[Span])>) -> Result<()> {
        let g = &self.graph;
        let mut first: Option<(ExprId, Unit)> = None;
        for (i, t) in self.terms.iter().enumerate() {
            let at = |e: FormError| match spans {
                Some((src, sp)) => e.with_message(sp[i].render(src, e.message())),
                None => e.with_message(format!(
                    "{} (term {}: {})",
                    e.message(),
                    i + 1,
                    self.term_text(i)
                )),
            };
            let n = g.node(t.expr);
            if n.shape != Shape::Scalar {
                return Err(at(FormError::Shape(format!(
                    "a term must be a scalar, but this one is a {}",
                    n.shape
                ))));
            }
            match degree(g, t.expr, &|_, node| matches!(node.kind, NodeKind::Test(_))) {
                Deg::Lin => {}
                Deg::Zero => {
                    return Err(at(FormError::NotLinearInTest(
                        "this term has no test function".into(),
                    )));
                }
                Deg::Other => {
                    return Err(at(FormError::NotLinearInTest(
                        "this term is not linear in the test function".into(),
                    )));
                }
            }
            let u = n
                .unit
                .mul(measure_unit(g.ctx(), t.measure.kind)?)
                .map_err(|e| FormError::Units(e.to_string()))?;
            match first {
                None => first = Some((t.expr, u)),
                Some(f) if f.1 != u => {
                    let e = at(FormError::Units(format!(
                        "this term is in {} but the first term is in {}",
                        u.canonical(),
                        f.1.canonical()
                    )));
                    return Err(match spans {
                        Some(_) => {
                            let help = units_help(g, f, (t.expr, u));
                            e.with_message(format!("{}{help}", e.message()))
                        }
                        None => e,
                    });
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Unit of a measure: length^dim for dx, length^(dim-1) for facets.
pub(crate) fn measure_unit(ctx: &GraphCtx, k: MeasureKind) -> Result<Unit> {
    let p = match k {
        MeasureKind::Dx => ctx.dim as i8,
        _ => ctx.dim as i8 - 1,
    };
    ctx.length
        .powi(p)
        .map_err(|e| FormError::Units(e.to_string()))
}

/// Parses and lowers in one step.
pub fn parse_form(src: &str, sym: &Symbols) -> Result<WeakForm> {
    let ast = parse(src)?;
    lower(&ast, src, sym)
}

struct Lower<'a> {
    sym: &'a Symbols,
    g: Graph,
    defines: HashMap<String, ExprId>,
    env: Vec<HashMap<String, ExprId>>,
    time_uses: Vec<TimeUse>,
}

const MAX_MACRO_DEPTH: usize = 32;

fn at(src: &str, span: Span, e: FormError) -> FormError {
    // Messages already rendered with a location keep it.
    if e.message().contains('\n') {
        e
    } else {
        e.with_message(span.render(src, e.message()))
    }
}

/// Ends the message about a mistake in a define, before its place in
/// [`Symbols::defines`]: the text above is not that of the form.
pub const IN_DEFINE: &str = "\n  = in define ";

/// What people write for something that has another name here.
const OTHER_NAMES: [(&str, &str); 9] = [
    // Its name before D-170; an indicator is the error of each cell.
    ("indicator", "between"),
    ("ln", "log"),
    ("trace", "tr"),
    ("ddot", "inner"),
    ("nabla", "grad"),
    ("gradient", "grad"),
    ("divergence", "div"),
    ("eye", "Identity"),
    ("identity", "Identity"),
];

/// The coefficients in an expression, each once.
fn coefficients(g: &Graph, id: ExprId, out: &mut Vec<(String, Unit)>) {
    let n = g.node(id);
    match &n.kind {
        NodeKind::Coef(c) => {
            if !out.iter().any(|(k, _)| k == c) {
                out.push((c.clone(), n.unit));
            }
        }
        NodeKind::Op(_, args) => args.iter().for_each(|a| coefficients(g, *a, out)),
        NodeKind::Time(_, x) => coefficients(g, *x, out),
        _ => {}
    }
}

/// Whether the unit of an expression goes with that of the coefficient
/// `name` in it: it is a factor, once.
fn is_factor(g: &Graph, id: ExprId, name: &str) -> bool {
    let has = |id: ExprId| {
        let mut all = Vec::new();
        coefficients(g, id, &mut all);
        all.iter().any(|(n, _)| n == name)
    };
    match &g.node(id).kind {
        NodeKind::Coef(c) => c == name,
        NodeKind::Op(Op::Mul | Op::Inner | Op::Dot | Op::Outer | Op::Cross, a) => {
            match (has(a[0]), has(a[1])) {
                (true, false) => is_factor(g, a[0], name),
                (false, true) => is_factor(g, a[1], name),
                _ => false,
            }
        }
        NodeKind::Op(Op::Divide, a) => !has(a[1]) && is_factor(g, a[0], name),
        NodeKind::Op(Op::Neg | Op::Tr | Op::Transpose | Op::Sym | Op::Skew | Op::Dev, a) => {
            is_factor(g, a[0], name)
        }
        _ => false,
    }
}

/// What to look at when two parts of a sum have different units: the
/// coefficient that has none, a number, or else the factor between the two.
/// `first` and `this` are the parts with their units.
fn units_help(g: &Graph, first: (ExprId, Unit), this: (ExprId, Unit)) -> String {
    let mut bare: Vec<(String, Option<Unit>)> = Vec::new();
    let mut given: Vec<(String, Unit)> = Vec::new();
    for (own, other) in [(this, first), (first, this)] {
        let mut all = Vec::new();
        coefficients(g, own.0, &mut all);
        for (name, unit) in all {
            if unit == Unit::ONE && !bare.iter().any(|b| b.0 == name) {
                let want = other.1.div(own.1).ok();
                let want = want.filter(|_| is_factor(g, own.0, &name));
                bare.push((name, want));
            } else if unit != Unit::ONE && !given.iter().any(|b| b.0 == name) {
                given.push((name, unit));
            }
        }
    }
    let number = |x: (ExprId, Unit)| matches!(g.node(x.0).kind, NodeKind::Const(_));
    let help = match &bare[..] {
        [(name, Some(u))] => {
            let u = u.readable();
            format!(
                "`{name}` has no unit; the two agree with {name} = \"<number> {u}\" in [coefficients]; 0 needs a unit too: \"0 {u}\""
            )
        }
        [(name, None)] => format!("`{name}` has no unit; give it one in [coefficients], a 0 too"),
        [_, ..] => {
            let all: Vec<String> = bare.iter().map(|(n, _)| format!("`{n}`")).collect();
            format!("{} have no unit; give them theirs in [coefficients], a 0 too", all.join(", "))
        }
        [] if number(first) || number(this) => {
            "a number in a form has no unit; make it a coefficient that has one, such as T0 = \"300 K\""
                .into()
        }
        [] => {
            let by = first.1.div(this.1).map(Unit::canonical).unwrap_or_default();
            let all: Vec<String> = given
                .iter()
                .map(|(n, u)| format!("`{n}` in {}", u.canonical()))
                .collect();
            match all.is_empty() {
                true => format!("a factor of {by} is missing in this one"),
                false => format!(
                    "a factor of {by} is missing in this one, or its inverse in the other; check {}",
                    all.join(", ")
                ),
            }
        }
    };
    format!("\n  = help: {help}")
}

impl Lower<'_> {
    /// Reads `name = expression`.
    fn define(&mut self, d: &str) -> Result<()> {
        let (name, body) = split_define(d)?;
        if self.name(&name).is_some() || self.defines.contains_key(&name) {
            return Err(FormError::Parse(Span::new(0, d.len()).render(
                d,
                &format!("define '{name}' reuses a name that is already defined"),
            )));
        }
        let ast = parse_expr(body)?;
        let id = self.expr(body, &ast)?;
        self.defines.insert(name, id);
        Ok(())
    }

    /// `F^-T`, `F^T` and `F^-1` of a matrix: what to write for them here.
    fn matrix_power(&mut self, src: &str, sp: Span, l: &Ast, r: &Ast) -> Result<()> {
        let is_t = |a: &Ast| matches!(&a.kind, AstKind::Name(n) if n == "T");
        let base = src[l.span.start..l.span.end].trim();
        let plain = matches!(l.kind, AstKind::Name(_) | AstKind::Call { .. });
        let own = |s: &str| match plain {
            true => s.to_string(),
            false => format!("({s})"),
        };
        let (sign, better) = match &r.kind {
            AstKind::Neg(x) if is_t(x) => ("^-T", format!("inv({base}).T")),
            AstKind::Neg(x) if matches!(x.kind, AstKind::Num(n) if n == 1.0) => {
                ("^-1", format!("inv({base})"))
            }
            _ if is_t(r) => ("^T", format!("{}.T", own(base))),
            _ => return Ok(()),
        };
        let id = self.expr(src, l)?;
        let matrix = matches!(self.g.node(id).shape, Shape::Matrix(..));
        if matrix || (sign != "^-1" && self.name("T").is_none()) {
            return Err(FormError::Parse(sp.render(
                src,
                &format!("'{sign}' is not written so here; did you mean '{better}'?"),
            )));
        }
        Ok(())
    }

    fn names(&self) -> Vec<String> {
        let mut v: Vec<String> = Vec::new();
        v.extend(self.defines.keys().cloned());
        v.extend(self.sym.trial.iter().map(|(n, _)| n.clone()));
        v.extend(self.sym.tests.iter().map(|(n, _)| n.clone()));
        v.extend(self.sym.coefficients.keys().cloned());
        v.extend(self.sym.knowns.keys().cloned());
        v.extend(["x", "n", "cell_size", "t", "alpha", "dx", "ds", "dS"].map(String::from));
        v.sort();
        v
    }

    fn name(&mut self, n: &str) -> Option<ExprId> {
        if let Some(env) = self.env.last() {
            if let Some(id) = env.get(n) {
                return Some(*id);
            }
        }
        if let Some(id) = self.defines.get(n) {
            return Some(*id);
        }
        if let Some(info) = self.sym.trial_info(n) {
            return Some(
                self.g
                    .leaf(NodeKind::Trial(n.into()), info.shape, info.unit),
            );
        }
        if let Some(field) = self.sym.test_field(n) {
            let shape = self
                .sym
                .trial_info(field)
                .map(|i| i.shape)
                .unwrap_or(Shape::Scalar);
            return Some(self.g.leaf(NodeKind::Test(n.into()), shape, Unit::ONE));
        }
        if let Some(i) = self.sym.coefficients.get(n) {
            return Some(self.g.leaf(NodeKind::Coef(n.into()), i.shape, i.unit));
        }
        if let Some(i) = self.sym.knowns.get(n) {
            return Some(self.g.leaf(NodeKind::Known(n.into()), i.shape, i.unit));
        }
        GeomQty::from_name(n).map(|q| self.g.geom(q))
    }

    fn number(&self, src: &str, a: &Ast, what: &str) -> Result<f64> {
        match &a.kind {
            AstKind::Num(x) => Ok(*x),
            AstKind::Neg(inner) => match inner.kind {
                AstKind::Num(x) => Ok(-x),
                _ => Err(FormError::Parse(
                    a.span.render(src, &format!("{what} must be a number")),
                )),
            },
            _ => Err(FormError::Parse(
                a.span.render(src, &format!("{what} must be a number")),
            )),
        }
    }

    fn expr(&mut self, src: &str, a: &Ast) -> Result<ExprId> {
        let sp = a.span;
        match &a.kind {
            AstKind::Num(x) => Ok(self.g.constant(*x)),
            AstKind::Str(_) => Err(FormError::Parse(sp.render(
                src,
                "a string is only allowed as a measure tag or a side ('+' or '-')",
            ))),
            AstKind::Name(n) => {
                if MeasureKind::from_name(n).is_some() {
                    return Err(FormError::Parse(sp.render(
                        src,
                        &format!("the measure '{n}' must multiply a whole term"),
                    )));
                }
                match self.name(n) {
                    Some(id) => Ok(id),
                    None => {
                        let names = self.names();
                        let near = match n.as_str() {
                            "I" | "Id" | "eye" | "identity" => {
                                Some(format!("Identity({})", self.sym.gdim))
                            }
                            "h" => None,
                            _ => did_you_mean(n, names.iter().map(String::as_str)),
                        };
                        let hint = near
                            .map(|s| format!("; did you mean '{s}'?"))
                            .unwrap_or_default();
                        let mut m = sp.render(src, &format!("unknown name '{n}'{hint}"));
                        if n == "h" {
                            m += "\n  = help: the size of a cell is `cell_size` (it was `h` before); a value of your own goes into [coefficients]";
                        }
                        Err(FormError::UnknownSymbol(m))
                    }
                }
            }
            AstKind::Neg(x) => {
                let x = self.expr(src, x)?;
                self.g.op(Op::Neg, &[x]).map_err(|e| at(src, sp, e))
            }
            AstKind::Bin(op, l, r) => {
                if *op == BinOp::Pow {
                    self.matrix_power(src, sp, l, r)?;
                }
                let l = self.expr(src, l)?;
                let r = self.expr(src, r)?;
                let res = match op {
                    BinOp::Add => self.g.op(Op::Add, &[l, r]),
                    BinOp::Sub => {
                        let nr = self.g.op(Op::Neg, &[r]).map_err(|e| at(src, sp, e))?;
                        self.g.op(Op::Add, &[l, nr])
                    }
                    BinOp::Mul => self.g.op(Op::Mul, &[l, r]),
                    BinOp::Div => self.g.op(Op::Divide, &[l, r]),
                    BinOp::Pow => self.g.op(Op::Pow, &[l, r]),
                };
                let sum = matches!(op, BinOp::Add | BinOp::Sub);
                res.map_err(|e| {
                    let units = matches!(e, FormError::Units(_)) && sum;
                    let e = at(src, sp, e);
                    let with = |id: ExprId| (id, self.g.node(id).unit);
                    match units {
                        true => e.with_message(format!(
                            "{}{}",
                            e.message(),
                            units_help(&self.g, with(l), with(r))
                        )),
                        false => e,
                    }
                })
            }
            AstKind::Transpose(x) => {
                let x = self.expr(src, x)?;
                self.g.op(Op::Transpose, &[x]).map_err(|e| at(src, sp, e))
            }
            AstKind::Apply(target, args) => match args.as_slice() {
                [
                    Ast {
                        kind: AstKind::Str(s),
                        ..
                    },
                ] if s == "+" || s == "-" => {
                    let side = if s == "+" { Side::Plus } else { Side::Minus };
                    let x = self.expr(src, target)?;
                    self.g
                        .op(Op::Restrict(side), &[x])
                        .map_err(|e| at(src, sp, e))
                }
                _ => Err(FormError::Parse(sp.render(
                    src,
                    "only a side ('+' or '-') may follow an expression in parentheses",
                ))),
            },
            AstKind::Equation(..) => Err(FormError::Parse(
                sp.render(src, "'=' is only allowed once, at the top"),
            )),
            AstKind::Call {
                name,
                name_span,
                args,
            } => self.call(src, sp, name, *name_span, args),
        }
    }

    fn call(
        &mut self,
        src: &str,
        sp: Span,
        name: &str,
        name_span: Span,
        args: &[Ast],
    ) -> Result<ExprId> {
        let arity = |want: usize| -> Result<()> {
            if args.len() == want {
                Ok(())
            } else {
                Err(FormError::Parse(sp.render(
                    src,
                    &format!("{name} takes {want} argument(s), found {}", args.len()),
                )))
            }
        };
        // Macros first: they may shadow nothing built in, but are checked first.
        if let Some(m) = self.sym.macros.get(name) {
            arity(m.params.len())?;
            if self.env.len() >= MAX_MACRO_DEPTH {
                return Err(FormError::Parse(sp.render(
                    src,
                    &format!("macro '{name}' expands too deeply (recursion?)"),
                )));
            }
            let mut env = HashMap::new();
            for (p, a) in m.params.iter().zip(args) {
                env.insert(p.clone(), self.expr(src, a)?);
            }
            self.env.push(env);
            let body = m.body.clone();
            let text = m.text.clone();
            let r = self.expr(&text, &body).map_err(|e| {
                e.with_message(format!(
                    "{}\nin macro '{name}', used here:\n{}",
                    e.message(),
                    sp.render(src, "")
                ))
            });
            self.env.pop();
            return r;
        }
        if let Some(mk) = MeasureKind::from_name(name) {
            let _ = mk;
            return Err(FormError::Parse(sp.render(
                src,
                &format!("the measure '{name}' must multiply a whole term"),
            )));
        }
        // Side restriction written as a call on a name: u('+').
        if let [
            Ast {
                kind: AstKind::Str(s),
                ..
            },
        ] = args
        {
            if (s == "+" || s == "-") && self.name(name).is_some() {
                let x = self.name(name).expect("checked");
                let side = if s == "+" { Side::Plus } else { Side::Minus };
                return self
                    .g
                    .op(Op::Restrict(side), &[x])
                    .map_err(|e| at(src, sp, e));
            }
        }
        let name = match self.sym.aliases.get(name) {
            Some(n) => n.as_str(),
            None => name,
        };
        match name {
            "dt" | "dt2" => {
                arity(1)?;
                let x = self.expr(src, &args[0])?;
                let k = if name == "dt" { 1 } else { 2 };
                self.g.time(TimeOp::Dt(k), x).map_err(|e| at(src, sp, e))
            }
            "dt_frac" => {
                arity(2)?;
                let x = self.expr(src, &args[0])?;
                let a = self.number(src, &args[1], "the order of dt_frac")?;
                if a <= 0.0 {
                    return Err(FormError::Parse(
                        args[1]
                            .span
                            .render(src, "the order of dt_frac must be positive"),
                    ));
                }
                self.g.time(TimeOp::Frac(a), x).map_err(|e| at(src, sp, e))
            }
            "dt_dist" => {
                arity(4)?;
                let x = self.expr(src, &args[0])?;
                let w = self.expr(src, &args[1])?;
                let a = self.number(src, &args[2], "the lower order of dt_dist")?;
                let b = self.number(src, &args[3], "the upper order of dt_dist")?;
                if !(0.0 <= a && a < b) {
                    return Err(FormError::Parse(
                        sp.render(src, "dt_dist needs 0 <= lower < upper"),
                    ));
                }
                self.g
                    .time(TimeOp::Dist { weight: w, a, b }, x)
                    .map_err(|e| at(src, sp, e))
            }
            "Identity" => {
                arity(1)?;
                let d = self.number(src, &args[0], "the size of Identity")?;
                if !(d == 1.0 || d == 2.0 || d == 3.0) {
                    return Err(FormError::Parse(
                        args[0].span.render(src, "Identity(d) needs d = 1, 2 or 3"),
                    ));
                }
                self.g
                    .op(Op::Identity(d as u8), &[])
                    .map_err(|e| at(src, sp, e))
            }
            _ => {
                let op = match Op::from_name(name) {
                    Some(op) => Some(op),
                    None => {
                        module_op(self.sym, src, name, name_span)?.map(|o| Op::Ext(o.name.clone()))
                    }
                };
                let Some(op) = op else {
                    let mut cands: Vec<&str> = BUILTINS.iter().map(|(n, _)| *n).collect();
                    cands.extend(self.sym.macros.keys().map(String::as_str));
                    cands.extend(self.sym.aliases.keys().map(String::as_str));
                    match name.starts_with("ext.") {
                        true => cands.extend(self.sym.ops.keys().map(String::as_str)),
                        false => cands.extend(self.sym.ops.values().map(OpSig::short)),
                    }
                    cands.extend(["dx", "ds", "dS"]);
                    let other = OTHER_NAMES.iter().find(|(n, _)| *n == name);
                    let near = match other {
                        Some((_, to)) => Some(to.to_string()),
                        None => did_you_mean(name, cands.into_iter()),
                    };
                    let hint = near
                        .map(|s| format!("; did you mean '{s}'?"))
                        .unwrap_or_default();
                    return Err(FormError::UnknownOp(
                        name_span.render(src, &format!("unknown operator '{name}'{hint}")),
                    ));
                };
                let mut ids = Vec::with_capacity(args.len());
                for a in args {
                    ids.push(self.expr(src, a)?);
                }
                if let Op::Ext(n) = &op {
                    let sig = &self.sym.ops[n];
                    if sig.in_time() {
                        return self.in_time(sig, &ids).map_err(|e| at(src, sp, e));
                    }
                }
                self.g.op(op, &ids).map_err(|e| at(src, sp, e))
            }
        }
    }

    /// A use of a time operator: `memory + weight * u` (D-139).
    fn in_time(&mut self, sig: &OpSig, ids: &[ExprId]) -> Result<ExprId> {
        let name = &sig.id;
        let node = |id: &ExprId| self.g.node(*id);
        if ids.len() != sig.args.len() || ids.is_empty() {
            return Err(FormError::Shape(format!(
                "{name} takes {} argument(s), found {}",
                sig.args.len(),
                ids.len()
            )));
        }
        let NodeKind::Trial(field) = node(&ids[0]).kind.clone() else {
            let s = sig.short();
            return Err(FormError::TimeTerm(format!(
                "{name} acts on the history of an unknown field, which its first argument has to be; for a derivative in space write grad({s}(u)), not {s}(grad(u))"
            )));
        };
        let (shape, unit) = (node(&ids[0]).shape, node(&ids[0]).unit);
        let mut args = Vec::new();
        for (i, (id, want)) in ids.iter().zip(&sig.args).enumerate().skip(1) {
            let n = node(id);
            args.push(match &n.kind {
                NodeKind::Const(x) => TimeArg::Number(*x),
                NodeKind::Coef(c) if n.shape == Shape::Scalar => TimeArg::Coefficient(c.clone()),
                _ => {
                    return Err(FormError::TimeTerm(format!(
                        "{name}: argument {} must be a number or a constant coefficient",
                        i + 1
                    )));
                }
            });
            if n.unit != want.unit {
                return Err(FormError::Units(format!(
                    "{name}: argument {} must be in {}, found {}",
                    i + 1,
                    want.unit.canonical(),
                    n.unit.canonical()
                )));
            }
        }
        // The operator is linear, so its units say what it multiplies by.
        let units = |e: fem_units::UnitsError| FormError::Units(e.to_string());
        let weight_unit = sig.result.unit.div(sig.args[0].unit).map_err(units)?;
        let value = FieldInfo {
            shape,
            unit: unit.mul(weight_unit).map_err(units)?,
        };
        // One name per operator, field and arguments: every equation that
        // has the same reads the same.
        let mut key = format!("{}_{field}", sig.name.trim_start_matches("ext."));
        for a in &args {
            let _ = match a {
                TimeArg::Number(x) => write!(key, "_{x}"),
                TimeArg::Coefficient(c) => write!(key, "_{c}"),
            };
        }
        let key: String = key
            .chars()
            .map(|c| match c {
                '.' | ':' => '_',
                '-' => 'm',
                c => c,
            })
            .collect();
        let used = TimeUse {
            op: sig.name.clone(),
            field,
            args,
            memory: format!("{key}_memory"),
            weight: format!("{key}_weight"),
            value,
            weight_unit,
        };
        let g = &mut self.g;
        let memory = g.leaf(NodeKind::Known(used.memory.clone()), shape, used.value.unit);
        let weight = NodeKind::Known(used.weight.clone());
        let weight = g.leaf(weight, Shape::Scalar, weight_unit);
        let now = g.op(Op::Mul, &[weight, ids[0]])?;
        let sum = g.op(Op::Add, &[memory, now])?;
        if !self.time_uses.contains(&used) {
            self.time_uses.push(used);
        }
        Ok(sum)
    }
}

/// The module operator a form calls `name`: its full name, or its short
/// one when only one module has it.
fn module_op<'a>(sym: &'a Symbols, src: &str, name: &str, span: Span) -> Result<Option<&'a OpSig>> {
    if let Some(o) = sym.ops.get(name) {
        return Ok(Some(o));
    }
    let all: Vec<&'a OpSig> = sym.ops_called(name);
    if all.len() < 2 {
        return Ok(all.first().copied());
    }
    let many = match all.len() {
        2 => "two".into(),
        3 => "three".into(),
        n => n.to_string(),
    };
    let wide = all.iter().map(|o| o.id.len()).max().unwrap_or(0);
    let mut m = span.render(
        src,
        &format!("{many} modules provide the operator `{name}`"),
    );
    for o in &all {
        let _ = write!(m, "\n  = {:wide$}   (class {})", o.id, o.class);
    }
    m.push_str("\n  = help: name each one in [operators], e.g.\n          [operators]");
    for (i, o) in all.iter().enumerate() {
        // Two owners may start with the same letter.
        let key = match i {
            0 => name.to_string(),
            1 => format!("{name}_{}", o.id.chars().next().unwrap_or('2')),
            _ => format!("{name}_{}", i + 1),
        };
        let pad = name.len() + 2;
        let _ = write!(m, "\n          {key:pad$} = \"{}\"", o.id);
    }
    Err(FormError::AmbiguousOp(m))
}

fn flatten_sum<'a>(a: &'a Ast, sign: bool, out: &mut Vec<(bool, &'a Ast)>) {
    match &a.kind {
        AstKind::Bin(BinOp::Add, l, r) => {
            flatten_sum(l, sign, out);
            flatten_sum(r, sign, out);
        }
        AstKind::Bin(BinOp::Sub, l, r) => {
            flatten_sum(l, sign, out);
            flatten_sum(r, !sign, out);
        }
        AstKind::Neg(x) => flatten_sum(x, !sign, out),
        AstKind::Num(z) if *z == 0.0 => {}
        _ => out.push((sign, a)),
    }
}

fn flatten_product<'a>(a: &'a Ast, out: &mut Vec<&'a Ast>) {
    match &a.kind {
        AstKind::Bin(BinOp::Mul, l, r) => {
            flatten_product(l, out);
            flatten_product(r, out);
        }
        _ => out.push(a),
    }
}

fn as_measure(src: &str, a: &Ast) -> Result<Option<Measure>> {
    match &a.kind {
        AstKind::Name(n) => {
            Ok(MeasureKind::from_name(n).map(|kind| Measure { kind, tags: vec![] }))
        }
        AstKind::Call { name, args, .. } => {
            match MeasureKind::from_name(name) {
                None => Ok(None),
                Some(kind) => {
                    let mut tags = Vec::new();
                    for x in args {
                        match &x.kind {
                            AstKind::Str(s) => tags.push(s.clone()),
                            AstKind::Num(v) if v.fract() == 0.0 => tags.push(format!("{v}")),
                            _ => {
                                return Err(FormError::Parse(x.span.render(
                                    src,
                                    "a measure tag must be a string or a whole number",
                                )));
                            }
                        }
                    }
                    Ok(Some(Measure { kind, tags }))
                }
            }
        }
        _ => Ok(None),
    }
}

/// Lowers a parsed weak form: expands defines and macros, builds the
/// checked graph and splits it into terms. `src` is the text the AST came
/// from (for messages).
pub fn lower(ast: &Ast, src: &str, sym: &Symbols) -> Result<WeakForm> {
    let parts = parts(ast);
    if parts.is_empty() {
        return Err(FormError::Parse(
            ast.span.render(src, "the weak form has no terms"),
        ));
    }
    lower_parts(&parts, src, sym)
}

/// The terms of a form, with their signs once all are on the left.
fn parts(ast: &Ast) -> Vec<(bool, &Ast)> {
    let mut parts = Vec::new();
    match &ast.kind {
        AstKind::Equation(l, r) => {
            flatten_sum(l, true, &mut parts);
            flatten_sum(r, false, &mut parts);
        }
        _ => flatten_sum(ast, true, &mut parts),
    }
    parts
}

/// Every define and every term of a form whose units are wrong, where
/// [`parse_form`] stops at the first: for `[units] check = "warn"`. A term
/// that uses such a define is not looked at.
pub fn unit_errors(src: &str, sym: &Symbols) -> Result<Vec<FormError>> {
    let ast = parse(src)?;
    let mut found = Vec::new();
    let mut sym = sym.clone();
    let mut defines: Vec<(usize, String)> = std::mem::take(&mut sym.defines)
        .into_iter()
        .enumerate()
        .collect();
    let mut k = 0;
    while k < defines.len() {
        sym.defines = defines[..=k].iter().map(|(_, d)| d.clone()).collect();
        let place = defines[k].0;
        match lower_parts(&[], src, &sym) {
            Ok(_) => {
                k += 1;
                continue;
            }
            Err(e @ FormError::Units(_)) => {
                let m = e.message();
                let m = m.split_once(IN_DEFINE).map_or(m, |(m, _)| m);
                found.push(e.with_message(format!("{m}{IN_DEFINE}{place}")));
            }
            // It uses one of those.
            Err(_) => {}
        }
        defines.remove(k);
    }
    sym.defines = defines.into_iter().map(|(_, d)| d).collect();
    let mut first = None;
    for p in parts(&ast) {
        match lower_parts(&[p], src, &sym) {
            Err(e @ FormError::Units(_)) => found.push(e),
            Err(_) => {}
            Ok(_) => match first {
                None => first = Some(p),
                Some(f) => {
                    if let Err(e @ FormError::Units(_)) = lower_parts(&[f, p], src, &sym) {
                        found.push(e);
                    }
                }
            },
        }
    }
    Ok(found)
}

fn lower_parts(parts: &[(bool, &Ast)], src: &str, sym: &Symbols) -> Result<WeakForm> {
    let ctx = Arc::new(GraphCtx {
        dim: sym.dim,
        gdim: sym.gdim,
        length: sym.length_unit,
        time: sym.time_unit,
        ops: sym.ops.clone(),
    });
    let mut lw = Lower {
        sym,
        g: Graph::new(ctx),
        defines: HashMap::new(),
        env: Vec::new(),
        time_uses: Vec::new(),
    };
    for (k, d) in sym.defines.iter().enumerate() {
        lw.define(d)
            .map_err(|e| e.with_message(format!("{}{IN_DEFINE}{k}", e.message())))?;
    }
    let mut terms = Vec::new();
    let mut spans = Vec::new();
    for &(sign, t) in parts {
        let mut factors = Vec::new();
        flatten_product(t, &mut factors);
        let mut measure = None;
        let mut rest = Vec::new();
        for f in factors {
            match as_measure(src, f)? {
                Some(m) => {
                    if measure.is_some() {
                        return Err(FormError::Parse(
                            f.span.render(src, "this term has more than one measure"),
                        ));
                    }
                    measure = Some(m);
                }
                None => rest.push(f),
            }
        }
        let Some(measure) = measure else {
            return Err(FormError::Parse(t.span.render(
                src,
                "this term has no measure; multiply it by dx, ds or dS",
            )));
        };
        let mut acc: Option<ExprId> = None;
        for f in rest {
            let id = lw.expr(src, f)?;
            acc = Some(match acc {
                None => id,
                Some(a) => lw.g.op(Op::Mul, &[a, id]).map_err(|e| at(src, t.span, e))?,
            });
        }
        let mut e = match acc {
            Some(e) => e,
            None => lw.g.constant(1.0),
        };
        if !sign {
            e = lw.g.op(Op::Neg, &[e]).map_err(|er| at(src, t.span, er))?;
        }
        terms.push(Term { measure, expr: e });
        spans.push(t.span);
    }
    let roots: Vec<ExprId> = terms.iter().map(|t| t.expr).collect();
    let (g, new_roots) = lw.g.compact(&roots);
    let terms: Vec<Term> = terms
        .into_iter()
        .zip(new_roots)
        .map(|(t, e)| Term {
            measure: t.measure,
            expr: e,
        })
        .collect();
    let fields: BTreeMap<String, FieldInfo> = sym.trial.iter().cloned().collect();
    let mut form = WeakForm {
        graph: Arc::new(g),
        trial: sym.trial.iter().map(|(n, _)| n.clone()).collect(),
        test: sym.tests.iter().map(|(n, _)| n.clone()).collect(),
        test_fields: sym.tests.iter().cloned().collect(),
        fields,
        terms,
        unit: Unit::ONE,
        time_uses: lw.time_uses,
    };
    form.check_terms(Some((src, &spans)))?;
    form.unit = form.first_unit()?.unwrap_or(Unit::ONE);
    Ok(form)
}

fn prec(g: &Graph, id: ExprId) -> u8 {
    match &g.node(id).kind {
        NodeKind::Op(Op::Add, _) => 10,
        NodeKind::Op(Op::Mul | Op::Divide, _) => 20,
        NodeKind::Op(Op::Neg, _) => 30,
        NodeKind::Op(Op::Pow, _) => 40,
        NodeKind::Const(x) if *x < 0.0 => 30,
        _ => 50,
    }
}

fn wrap(g: &Graph, id: ExprId, min: u8) -> String {
    let s = text(g, id);
    if prec(g, id) < min {
        format!("({s})")
    } else {
        s
    }
}

/// An expression as text, in the syntax of the problem file.
pub fn text(g: &Graph, id: ExprId) -> String {
    match &g.node(id).kind {
        NodeKind::Const(x) => format!("{x}"),
        NodeKind::Coef(n) | NodeKind::Trial(n) | NodeKind::Test(n) | NodeKind::Known(n) => {
            n.clone()
        }
        NodeKind::Geom(q) => q.name().into(),
        NodeKind::Time(t, x) => match t {
            TimeOp::Dt(1) => format!("dt({})", text(g, *x)),
            TimeOp::Dt(k) => format!("dt{k}({})", text(g, *x)),
            TimeOp::Frac(a) => format!("dt_frac({}, {a})", text(g, *x)),
            TimeOp::Dist { weight, a, b } => {
                format!("dt_dist({}, {}, {a}, {b})", text(g, *x), text(g, *weight))
            }
        },
        NodeKind::Op(op, args) => match op {
            Op::Add => {
                let r = args[1];
                if let NodeKind::Op(Op::Neg, inner) = &g.node(r).kind {
                    format!("{} - {}", wrap(g, args[0], 10), wrap(g, inner[0], 11))
                } else {
                    format!("{} + {}", wrap(g, args[0], 10), wrap(g, r, 11))
                }
            }
            Op::Neg => format!("-{}", wrap(g, args[0], 31)),
            Op::Mul => format!("{}*{}", wrap(g, args[0], 20), wrap(g, args[1], 21)),
            Op::Divide => format!("{}/{}", wrap(g, args[0], 20), wrap(g, args[1], 21)),
            Op::Pow => format!("{}^{}", wrap(g, args[0], 41), wrap(g, args[1], 40)),
            Op::Identity(d) => format!("Identity({d})"),
            Op::Fd(n, k) => {
                let a: Vec<String> = args.iter().map(|a| text(g, *a)).collect();
                format!("fd[{n}, {}]({})", k + 1, a.join(", "))
            }
            Op::Restrict(s) => format!(
                "{}('{}')",
                wrap(g, args[0], 50),
                if *s == Side::Plus { "+" } else { "-" }
            ),
            _ => {
                let a: Vec<String> = args.iter().map(|a| text(g, *a)).collect();
                format!("{}({})", op.json_name(), a.join(", "))
            }
        },
    }
}
