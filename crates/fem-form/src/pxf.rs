//! The `WeakForm/1.0` encoding: a JSON tree that modules read and rewrite
//! (D-028). The header's meta holds `trial`, `test`, `test_fields` and
//! `terms`; the object has no arrays.
//!
//! ```text
//! {"trial": ["u"], "test": ["v"], "test_fields": {"v": "u"},
//!  "terms": [{"measure": {"kind": "dx", "tags": []},
//!             "expr": {"op": "mul", "args": [{"coef": "k"}, {"test": "v"}]}}]}
//! ```
//!
//! Leaves: `{"const": x}`, `{"coef": n}`, `{"trial": n}`, `{"test": n}`,
//! `{"known": n}`, `{"geom": "x"|"n"|"h"|"t"|"alpha"}`. Operators:
//! `{"op": name, "args": [...]}`; `add` and `mul` chains are n-ary;
//! `restrict` carries `"side": "+"|"-"`; `Identity`, `dt_frac` and
//! `dt_dist` carry their numbers as `{"const": x}` arguments.

use std::collections::BTreeMap;
use std::sync::Arc;

use fem_pxf::{PxfBuilder, PxfObject};
use fem_shm::Allocator;
use fem_units::Unit;
use serde_json::{Map, Value, json};

use crate::error::{FormError, Result};
use crate::graph::{ExprId, GeomQty, Graph, GraphCtx, NodeKind, Side, TimeOp};
use crate::lower::{Measure, MeasureKind, Term, WeakForm};
use crate::ops::Op;
use crate::symbols::Symbols;

/// The schema name of the object.
pub const SCHEMA: &str = "WeakForm/1.0";

fn flatten(g: &Graph, id: ExprId, op: &Op, out: &mut Vec<Value>) {
    match &g.node(id).kind {
        NodeKind::Op(o, args) if o == op => {
            flatten(g, args[0], op, out);
            out.push(expr(g, args[1]));
        }
        _ => out.push(expr(g, id)),
    }
}

fn expr(g: &Graph, id: ExprId) -> Value {
    match &g.node(id).kind {
        NodeKind::Const(x) => json!({ "const": x }),
        NodeKind::Coef(n) => json!({ "coef": n }),
        NodeKind::Trial(n) => json!({ "trial": n }),
        NodeKind::Test(n) => json!({ "test": n }),
        NodeKind::Known(n) => json!({ "known": n }),
        NodeKind::Geom(q) => json!({ "geom": q.name() }),
        NodeKind::Time(t, x) => match t {
            TimeOp::Dt(1) => json!({"op": "dt", "args": [expr(g, *x)]}),
            TimeOp::Dt(k) => json!({"op": format!("dt{k}"), "args": [expr(g, *x)]}),
            TimeOp::Frac(a) => json!({"op": "dt_frac", "args": [expr(g, *x), {"const": a}]}),
            TimeOp::Dist { weight, a, b } => json!({
                "op": "dt_dist",
                "args": [expr(g, *x), expr(g, *weight), {"const": a}, {"const": b}]
            }),
        },
        NodeKind::Op(op, args) => match op {
            Op::Add | Op::Mul => {
                let mut v = Vec::new();
                flatten(g, args[0], op, &mut v);
                v.push(expr(g, args[1]));
                json!({"op": op.json_name(), "args": v})
            }
            Op::Identity(d) => json!({"op": "Identity", "args": [{"const": d}]}),
            Op::Fd(n, k) => json!({
                "op": "fd",
                "of": n,
                "arg": k,
                "args": args.iter().map(|a| expr(g, *a)).collect::<Vec<_>>()
            }),
            Op::Restrict(s) => json!({
                "op": "restrict",
                "side": if *s == Side::Plus { "+" } else { "-" },
                "args": [expr(g, args[0])]
            }),
            _ => {
                json!({"op": op.json_name(), "args": args.iter().map(|a| expr(g, *a)).collect::<Vec<_>>()})
            }
        },
    }
}

/// The form as `WeakForm/1.0` meta JSON. The same form always gives the
/// same JSON, byte for byte.
pub fn to_json(form: &WeakForm) -> Value {
    let terms: Vec<Value> = form
        .terms
        .iter()
        .map(|t| {
            json!({
                "measure": {"kind": t.measure.kind.name(), "tags": t.measure.tags},
                "expr": expr(&form.graph, t.expr),
            })
        })
        .collect();
    json!({
        "trial": form.trial,
        "test": form.test,
        "test_fields": form.test_fields,
        "terms": terms,
    })
}

/// The form as a PXF object (header only, no arrays).
pub fn to_pxf(form: &WeakForm, alloc: &Allocator) -> Result<PxfObject> {
    PxfBuilder::new(alloc, SCHEMA, to_json(form))
        .finish()
        .map_err(|e| FormError::Parse(format!("WeakForm/1.0: {e}")))
}

fn bad(msg: impl Into<String>) -> FormError {
    FormError::Parse(format!("WeakForm/1.0: {}", msg.into()))
}

struct Reader<'a> {
    sym: &'a Symbols,
    g: Graph,
}

impl Reader<'_> {
    fn num(&self, v: &Value) -> Result<f64> {
        v.get("const")
            .and_then(Value::as_f64)
            .ok_or_else(|| bad(format!("expected {{\"const\": number}}, found {v}")))
    }

    fn name<'v>(&self, v: &'v Value, key: &str) -> Result<&'v str> {
        v.get(key)
            .and_then(Value::as_str)
            .ok_or_else(|| bad(format!("'{key}' must be a string in {v}")))
    }

    fn expr(&mut self, v: &Value) -> Result<ExprId> {
        let obj = v
            .as_object()
            .ok_or_else(|| bad(format!("expected an object, found {v}")))?;
        if obj.contains_key("const") {
            return Ok(self.g.constant(self.num(v)?));
        }
        let unknown = |kind: &str, n: &str| {
            FormError::UnknownSymbol(format!("WeakForm/1.0: unknown {kind} '{n}'"))
        };
        if obj.contains_key("coef") {
            let n = self.name(v, "coef")?;
            let i = self
                .sym
                .coefficients
                .get(n)
                .ok_or_else(|| unknown("coefficient", n))?;
            return Ok(self.g.leaf(NodeKind::Coef(n.into()), i.shape, i.unit));
        }
        if obj.contains_key("trial") {
            let n = self.name(v, "trial")?;
            let i = self
                .sym
                .trial_info(n)
                .ok_or_else(|| unknown("trial field", n))?;
            return Ok(self.g.leaf(NodeKind::Trial(n.into()), i.shape, i.unit));
        }
        if obj.contains_key("test") {
            let n = self.name(v, "test")?;
            let f = self
                .sym
                .test_field(n)
                .ok_or_else(|| unknown("test function", n))?;
            let shape = self
                .sym
                .trial_info(f)
                .map(|i| i.shape)
                .ok_or_else(|| unknown("trial field", f))?;
            return Ok(self.g.leaf(NodeKind::Test(n.into()), shape, Unit::ONE));
        }
        if obj.contains_key("known") {
            let n = self.name(v, "known")?;
            // A Jacobian reads the current iterate of a field as a known.
            let i = self
                .sym
                .knowns
                .get(n)
                .or_else(|| self.sym.trial_info(n))
                .ok_or_else(|| unknown("known value", n))?;
            return Ok(self.g.leaf(NodeKind::Known(n.into()), i.shape, i.unit));
        }
        if obj.contains_key("geom") {
            let n = self.name(v, "geom")?;
            let q = GeomQty::from_name(n).ok_or_else(|| unknown("geometric quantity", n))?;
            return Ok(self.g.geom(q));
        }
        let op = self.name(v, "op")?.to_string();
        let args = v
            .get("args")
            .and_then(Value::as_array)
            .ok_or_else(|| bad(format!("'args' must be a list in {v}")))?;
        let want = |n: usize| -> Result<()> {
            if args.len() == n {
                Ok(())
            } else {
                Err(bad(format!(
                    "{op} takes {n} argument(s), found {}",
                    args.len()
                )))
            }
        };
        match op.as_str() {
            "dt" | "dt2" => {
                want(1)?;
                let x = self.expr(&args[0])?;
                self.g.time(TimeOp::Dt(if op == "dt" { 1 } else { 2 }), x)
            }
            "dt_frac" => {
                want(2)?;
                let x = self.expr(&args[0])?;
                let a = self.num(&args[1])?;
                self.g.time(TimeOp::Frac(a), x)
            }
            "dt_dist" => {
                want(4)?;
                let x = self.expr(&args[0])?;
                let w = self.expr(&args[1])?;
                let (a, b) = (self.num(&args[2])?, self.num(&args[3])?);
                self.g.time(TimeOp::Dist { weight: w, a, b }, x)
            }
            "Identity" => {
                want(1)?;
                let d = self.num(&args[0])?;
                self.g.op(Op::Identity(d as u8), &[])
            }
            "fd" => {
                let of = v
                    .get("of")
                    .and_then(Value::as_str)
                    .ok_or_else(|| bad("fd needs \"of\": the operator name"))?;
                let k = v
                    .get("arg")
                    .and_then(Value::as_u64)
                    .filter(|k| *k < 256)
                    .ok_or_else(|| bad("fd needs \"arg\": the argument index"))?;
                let sig = self.sym.ops.get(of).ok_or_else(|| {
                    FormError::UnknownOp(format!("WeakForm/1.0: unknown operator '{of}'"))
                })?;
                if !sig.allow_fd {
                    return Err(FormError::NoDerivative(format!(
                        "WeakForm/1.0: fd of '{of}', which does not set allow_fd (D-086)"
                    )));
                }
                let mut ids = Vec::with_capacity(args.len());
                for a in args {
                    ids.push(self.expr(a)?);
                }
                self.g.op(Op::Fd(of.into(), k as u8), &ids)
            }
            "restrict" => {
                want(1)?;
                let side = match v.get("side").and_then(Value::as_str) {
                    Some("+") => Side::Plus,
                    Some("-") => Side::Minus,
                    _ => return Err(bad("restrict needs \"side\": \"+\" or \"-\"")),
                };
                let x = self.expr(&args[0])?;
                self.g.op(Op::Restrict(side), &[x])
            }
            "add" | "mul" => {
                if args.len() < 2 {
                    return Err(bad(format!("{op} takes at least 2 arguments")));
                }
                let o = if op == "add" { Op::Add } else { Op::Mul };
                let mut acc = self.expr(&args[0])?;
                for a in &args[1..] {
                    let x = self.expr(a)?;
                    acc = self.g.op(o.clone(), &[acc, x])?;
                }
                Ok(acc)
            }
            name => {
                let o = Op::from_json_name(name).ok_or_else(|| {
                    FormError::UnknownOp(format!("WeakForm/1.0: unknown operator '{name}'"))
                })?;
                if let Op::Ext(n) = &o {
                    let sig = self.sym.ops.get(n).ok_or_else(|| {
                        FormError::UnknownOp(format!("WeakForm/1.0: unknown operator '{n}'"))
                    })?;
                    if sig.in_time() {
                        return Err(FormError::Unsupported(format!(
                            "WeakForm/1.0: '{n}' acts on the history of a field: a rewritten form can keep one, but not add one"
                        )));
                    }
                }
                let mut ids = Vec::with_capacity(args.len());
                for a in args {
                    ids.push(self.expr(a)?);
                }
                self.g.op(o, &ids)
            }
        }
    }
}

fn strings(meta: &Value, key: &str) -> Result<Vec<String>> {
    meta.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| bad(format!("'{key}' must be a list")))?
        .iter()
        .map(|x| {
            x.as_str()
                .map(String::from)
                .ok_or_else(|| bad(format!("'{key}' must list strings")))
        })
        .collect()
}

/// Reads `WeakForm/1.0` meta JSON and runs every parse check again (a
/// form_transform module's output is checked like the user's text).
pub fn from_json(meta: &Value, sym: &Symbols) -> Result<WeakForm> {
    let ctx = Arc::new(GraphCtx {
        dim: sym.dim,
        gdim: sym.gdim,
        length: sym.length_unit,
        time: sym.time_unit,
        ops: sym.ops.clone(),
    });
    let mut r = Reader {
        sym,
        g: Graph::new(ctx),
    };
    let trial = strings(meta, "trial")?;
    let test = strings(meta, "test")?;
    let mut test_fields = BTreeMap::new();
    if let Some(m) = meta.get("test_fields").and_then(Value::as_object) {
        for (k, v) in m {
            test_fields.insert(
                k.clone(),
                v.as_str()
                    .ok_or_else(|| bad("test_fields values must be strings"))?
                    .to_string(),
            );
        }
    } else {
        for t in &test {
            if let Some(f) = sym.test_field(t) {
                test_fields.insert(t.clone(), f.to_string());
            }
        }
    }
    let empty = Map::new();
    let mut terms = Vec::new();
    for t in meta
        .get("terms")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("'terms' must be a list"))?
    {
        let m = t
            .get("measure")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let kind = m
            .get("kind")
            .and_then(Value::as_str)
            .and_then(MeasureKind::from_name)
            .ok_or_else(|| bad(format!("a term needs a measure kind dx, ds or dS: {t}")))?;
        let tags = match m.get("tags") {
            None => Vec::new(),
            Some(v) => v
                .as_array()
                .ok_or_else(|| bad("measure tags must be a list"))?
                .iter()
                .map(|x| {
                    x.as_str()
                        .map(String::from)
                        .ok_or_else(|| bad("measure tags must be strings"))
                })
                .collect::<Result<_>>()?,
        };
        let e = r.expr(
            t.get("expr")
                .ok_or_else(|| bad(format!("a term needs an 'expr': {t}")))?,
        )?;
        terms.push(Term {
            measure: Measure { kind, tags },
            expr: e,
        });
    }
    let roots: Vec<ExprId> = terms.iter().map(|t| t.expr).collect();
    let (g, new_roots) = r.g.compact(&roots);
    let terms = terms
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
        test,
        test_fields,
        fields: sym.trial.iter().cloned().collect(),
        terms,
        unit: Unit::ONE,
        time_uses: vec![],
    };
    form.check_terms(None)?;
    form.unit = form.first_unit()?.unwrap_or(Unit::ONE);
    Ok(form)
}
