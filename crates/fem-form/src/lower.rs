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
use crate::symbols::{FieldInfo, Symbols};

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
}

impl WeakForm {
    /// One term as text, e.g. `rho_c*dt(u)*v*dx`.
    pub fn term_text(&self, i: usize) -> String {
        let t = &self.terms[i];
        let mut s = text(&self.graph, t.expr);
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
        let mut first: Option<Unit> = None;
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
                None => first = Some(u),
                Some(f) if f != u => {
                    return Err(at(FormError::Units(format!(
                        "this term is in {} but the first term is in {}",
                        u.canonical(),
                        f.canonical()
                    ))));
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

impl Lower<'_> {
    fn names(&self) -> Vec<String> {
        let mut v: Vec<String> = Vec::new();
        v.extend(self.defines.keys().cloned());
        v.extend(self.sym.trial.iter().map(|(n, _)| n.clone()));
        v.extend(self.sym.tests.iter().map(|(n, _)| n.clone()));
        v.extend(self.sym.coefficients.keys().cloned());
        v.extend(self.sym.knowns.keys().cloned());
        v.extend(["x", "n", "h", "t", "alpha", "dx", "ds", "dS"].map(String::from));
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
                        let hint = did_you_mean(n, names.iter().map(String::as_str))
                            .map(|s| format!("; did you mean '{s}'?"))
                            .unwrap_or_default();
                        Err(FormError::UnknownSymbol(
                            sp.render(src, &format!("unknown name '{n}'{hint}")),
                        ))
                    }
                }
            }
            AstKind::Neg(x) => {
                let x = self.expr(src, x)?;
                self.g.op(Op::Neg, &[x]).map_err(|e| at(src, sp, e))
            }
            AstKind::Bin(op, l, r) => {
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
                res.map_err(|e| at(src, sp, e))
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
                let op = if name.starts_with("ext.") {
                    if self.sym.ops.contains_key(name) {
                        Some(Op::Ext(name.into()))
                    } else {
                        None
                    }
                } else {
                    Op::from_name(name)
                };
                let Some(op) = op else {
                    let mut cands: Vec<&str> = BUILTINS.iter().map(|(n, _)| *n).collect();
                    cands.extend(self.sym.macros.keys().map(String::as_str));
                    cands.extend(self.sym.ops.keys().map(String::as_str));
                    cands.extend(["dx", "ds", "dS"]);
                    let hint = did_you_mean(name, cands.into_iter())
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
                self.g.op(op, &ids).map_err(|e| at(src, sp, e))
            }
        }
    }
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
    };
    for d in &sym.defines {
        let (name, body) = split_define(d)?;
        if lw.name(&name).is_some() || lw.defines.contains_key(&name) {
            return Err(FormError::Parse(Span::new(0, d.len()).render(
                d,
                &format!("define '{name}' reuses a name that is already defined"),
            )));
        }
        let ast = parse_expr(body)?;
        let id = lw.expr(body, &ast)?;
        lw.defines.insert(name, id);
    }
    let mut parts = Vec::new();
    match &ast.kind {
        AstKind::Equation(l, r) => {
            flatten_sum(l, true, &mut parts);
            flatten_sum(r, false, &mut parts);
        }
        _ => flatten_sum(ast, true, &mut parts),
    }
    if parts.is_empty() {
        return Err(FormError::Parse(
            ast.span.render(src, "the weak form has no terms"),
        ));
    }
    let mut terms = Vec::new();
    let mut spans = Vec::new();
    for (sign, t) in parts {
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
