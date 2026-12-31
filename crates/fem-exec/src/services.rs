//! The core.* services (D-029, D-115), each a small provider over the
//! system (fem-assembly), the store (fem-store) or a linalg slot. Their
//! parameters were already checked against schemas/msg/services/core by
//! fem-host before they get here.

use std::sync::Arc;

use fem_assembly::{CsrMatrix, vector_from_pxf};
use fem_host::{FnService, Host, ServiceCtx};
use fem_ids::{HistoryId, codes};
use fem_pxf::{ArrayMeta, DType, PxfObject};
use fem_schema::ErrorObject;
use fem_store::{CacheKey, Owner, SumMode};
use fem_units::Unit;
use serde_json::{Value, json};

use crate::engine::{Engine, Handle, Res, store_err};
use crate::step::{StepEquation, Sum};
use crate::system::{At, Op, System};
use fem_plan::expr::Expr;
use fem_plan::resolve::time_tolerance;
use fem_plan::units::Val;

/// The names registered here.
pub const NAMES: &[&str] = &[
    "core.assemble.matrix",
    "core.assemble.force",
    "core.assemble.jacobian",
    "core.assemble.term",
    "core.assemble.action",
    "core.assemble.combination",
    "core.assemble.lumped",
    "core.linalg.factorize",
    "core.linalg.solve",
    "core.linalg.matvec",
    "core.linalg.eigen",
    "core.nonlinear.solve",
    "core.vector.combine",
    "core.vector.dot",
    "core.vector.norm",
    "core.constraints.values",
    "core.constraints.apply",
    "core.history.open",
    "core.history.append",
    "core.history.read",
    "core.history.combine",
    "core.history.drop_oldest",
    "core.history.drop_newest",
    "core.history.info",
    "core.history.times",
    "core.history.close",
    "core.cache.put",
    "core.cache.get",
    "core.output.emit",
    "core.form.eval",
];

fn bad(code: fem_ids::ErrorCode, m: impl Into<String>) -> ErrorObject {
    ErrorObject::new(code, m)
}

fn pxf_err(e: impl std::fmt::Display + HasCode) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

/// Error types with a catalog code.
pub trait HasCode {
    /// The code.
    fn code(&self) -> fem_ids::ErrorCode;
}
impl HasCode for fem_assembly::AssemblyError {
    fn code(&self) -> fem_ids::ErrorCode {
        fem_assembly::AssemblyError::code(self)
    }
}
impl HasCode for fem_pxf::PxfError {
    fn code(&self) -> fem_ids::ErrorCode {
        fem_pxf::PxfError::code(self)
    }
}

fn values(cx: &ServiceCtx<'_>, v: &Value) -> Res<Vec<f64>> {
    let o = cx.object(v)?;
    vector_from_pxf(&o).map_err(pxf_err)
}

fn opt_values(cx: &ServiceCtx<'_>, v: &Value) -> Res<Option<Vec<f64>>> {
    if v.is_null() {
        Ok(None)
    } else {
        values(cx, v).map(Some)
    }
}

fn t_of(args: &Value) -> f64 {
    args["t"].as_f64().unwrap_or(0.0)
}

/// The time a service works at. A problem whose time runs has no default
/// for it: the wrong one gives a wrong result without a word.
fn need_t(eng: &Engine, name: &str, args: &Value) -> Res<f64> {
    let Some(clock) = eng.clock.get() else {
        return Ok(t_of(args));
    };
    match args["t"].as_f64() {
        Some(t) => Ok(t),
        None if !clock.runs => Ok(clock.start),
        None => Err(bad(
            codes::BATCH_TYPE_MISMATCH,
            format!(
                "{name} needs a time in a problem with [time]: give t, such as t + dt for the end of the step"
            ),
        )),
    }
}

/// `[c, op]` terms: op names (M, C, K) or matrix objects.
enum OpRef {
    Named(String),
    Matrix(Arc<CsrMatrix>),
}

fn op_ref(cx: &ServiceCtx<'_>, v: &Value) -> Res<OpRef> {
    match v.as_str() {
        Some(s) if !s.starts_with("obj:") => Ok(OpRef::Named(s.to_string())),
        _ => {
            let o = cx.object(v)?;
            Ok(OpRef::Matrix(Arc::new(
                CsrMatrix::from_pxf(&o).map_err(pxf_err)?,
            )))
        }
    }
}

fn check_len(sys: &System, x: &[f64], what: &str) -> Res<()> {
    if x.len() != sys.n() {
        return Err(bad(
            codes::BATCH_TYPE_MISMATCH,
            format!(
                "{what} has {} values, the space has {} dofs",
                x.len(),
                sys.n()
            ),
        ));
    }
    Ok(())
}

fn unit_of(o: &PxfObject) -> Option<Unit> {
    o.array("values").ok().and_then(|a| a.meta().unit)
}

/// Relative and absolute tolerance per dof for the wrms norm.
fn tolerance(cx: &ServiceCtx<'_>, a: &Value, key: &str, n: usize) -> Res<Vec<f64>> {
    let per_dof = format!("{key}_dofs");
    let Some(v) = opt_values(cx, &a[per_dof.as_str()])? else {
        return Ok(vec![a[key].as_f64().unwrap_or(0.0); n]);
    };
    if v.len() != n {
        return Err(bad(
            codes::BATCH_TYPE_MISMATCH,
            format!("{per_dof} has {} values, x has {n}", v.len()),
        ));
    }
    Ok(v)
}

/// The vectors of an entry to append, by name: `values`, or `x` alone.
fn entry(cx: &ServiceCtx<'_>, a: &Value) -> Res<Vec<(String, Vec<f64>, Unit)>> {
    let one = |name: &str, v: &Value| -> Res<(String, Vec<f64>, Unit)> {
        let o = cx.object(v)?;
        let unit = unit_of(&o).unwrap_or(Unit::ONE);
        Ok((name.into(), vector_from_pxf(&o).map_err(pxf_err)?, unit))
    };
    match (a["x"].is_null(), a["values"].as_object()) {
        (false, None) => Ok(vec![one("x", &a["x"])?]),
        (true, Some(m)) if !m.is_empty() => m.iter().map(|(k, v)| one(k, v)).collect(),
        _ => Err(bad(
            codes::BATCH_TYPE_MISMATCH,
            "core.history.append needs either x or values",
        )),
    }
}

impl Engine {
    /// Where the named vectors of an entry go. The first entry says which
    /// names a history has; the first vector as long as the history says
    /// lives in the history itself.
    fn history_targets(
        &self,
        cx: &ServiceCtx<'_>,
        h: HistoryId,
        given: &[(String, Vec<f64>, Unit)],
    ) -> Res<Vec<HistoryId>> {
        let info = self.store().history_info(h).map_err(store_err)?;
        let parts = self.history_parts(h);
        let plain = matches!(given, [(n, ..)] if n == "x");
        let known: Vec<&str> = parts.iter().map(|p| p.0.as_str()).collect();
        let names: Vec<&str> = given.iter().map(|g| g.0.as_str()).collect();
        if parts.is_empty() && (plain || info.len > 0) {
            if !plain {
                return Err(bad(
                    codes::BATCH_TYPE_MISMATCH,
                    format!("the entries of this history are single vectors, not {names:?}"),
                ));
            }
            return Ok(vec![h]);
        }
        if !parts.is_empty() {
            let mut sorted = names.clone();
            sorted.sort_unstable();
            if sorted != known {
                return Err(bad(
                    codes::BATCH_TYPE_MISMATCH,
                    format!("the entries of this history hold {known:?}, this one {names:?}"),
                ));
            }
            let id = |n: &str| parts.iter().find(|p| p.0 == n).expect("same names").1;
            return Ok(names.iter().map(|n| id(n)).collect());
        }
        let own = given.iter().position(|g| g.1.len() == info.entry_len);
        let mut out = Vec::new();
        for (k, (name, v, unit)) in given.iter().enumerate() {
            let id = match own == Some(k) {
                true => h,
                false => self.open_part(cx, info.capacity, v.len(), *unit)?,
            };
            out.push(id);
            self.add_history_part(h, Some(name), id);
        }
        Ok(out)
    }

    fn open_part(
        &self,
        cx: &ServiceCtx<'_>,
        capacity: Option<usize>,
        len: usize,
        unit: Unit,
    ) -> Res<HistoryId> {
        let meta = ArrayMeta {
            dtype: DType::F64,
            shape: [len].into_iter().collect(),
            unit: Some(unit),
        };
        let owner = Owner::Module(cx.module.clone());
        let mut st = self.store();
        st.history_open(meta, capacity, owner).map_err(store_err)
    }

    /// Appends step and time of an entry, when the history keeps them: from
    /// its first entry on, or not at all.
    fn append_stamp(&self, cx: &ServiceCtx<'_>, h: HistoryId, a: &Value, first: bool) -> Res<()> {
        let (step, t) = (a["step"].as_f64(), a["t"].as_f64());
        let given = step.is_some() || t.is_some();
        let id = match (self.history_stamps(h), given, first) {
            (Some(id), ..) => id,
            (None, false, _) => return Ok(()),
            (None, true, true) => {
                let cap = self.store().history_info(h).map_err(store_err)?.capacity;
                let id = self.open_part(cx, cap, 2, Unit::ONE)?;
                self.add_history_part(h, None, id);
                id
            }
            (None, true, false) => {
                return Err(bad(
                    codes::BATCH_TYPE_MISMATCH,
                    "give step and t with every entry of a history from its first on, or with none",
                ));
            }
        };
        let v = [step.unwrap_or(f64::NAN), t.unwrap_or(f64::NAN)];
        self.with_store_ctx("history.append", move |st, ctx| {
            st.history_append(ctx, id, &v).map_err(store_err)
        })
    }

    /// The vector `name` of the entries of `h`; without a name the only one,
    /// or an error when there are more.
    fn history_part(&self, h: HistoryId, name: Option<&str>) -> Res<HistoryId> {
        let parts = self.history_parts(h);
        let names: Vec<&str> = parts.iter().map(|p| p.0.as_str()).collect();
        match name {
            None | Some("x") if parts.is_empty() => Ok(h),
            None if parts.len() == 1 => Ok(parts[0].1),
            None => Err(bad(
                codes::BATCH_TYPE_MISMATCH,
                format!("the entries of this history hold {names:?}: say which one with name"),
            )),
            Some(n) => match parts.iter().find(|p| p.0 == n) {
                Some(p) => Ok(p.1),
                None => Err(bad(
                    codes::BATCH_TYPE_MISMATCH,
                    format!("no vector {n} in the entries of this history; it has {names:?}"),
                )),
            },
        }
    }

    fn reply_vec(&self, cx: &ServiceCtx<'_>, v: &[f64], unit: Unit) -> Res<Value> {
        Ok(cx.reply_obj(self.vector(v, unit)?))
    }

    fn reply_mat(&self, cx: &ServiceCtx<'_>, m: &CsrMatrix, unit: Unit) -> Res<Value> {
        let o = m.to_pxf(&self.alloc, unit).map_err(pxf_err)?;
        Ok(cx.reply_obj(Arc::new(o)))
    }

    fn sum(&self, sys: &System, terms: &[(f64, OpRef)]) -> Res<Sum> {
        let (mut named, mut given) = (vec![], vec![]);
        for (c, o) in terms {
            match o {
                OpRef::Named(n) => named.push((*c, n.clone())),
                OpRef::Matrix(m) => given.push((*c, m.clone())),
            }
        }
        Sum::new(sys, named, given)
    }

    /// `sum c_k op_k` as a matrix or its action on `x`.
    fn combination(
        &self,
        cx: &ServiceCtx<'_>,
        terms: &[(f64, OpRef)],
        x: Option<Vec<f64>>,
        t: f64,
    ) -> Res<Value> {
        let sys = self.system()?;
        let unit = sys.forms.unit();
        let sum = self.sum(&sys, terms)?;
        let s = sys.clone();
        match x {
            Some(x) => {
                check_len(&sys, &x, "x")?;
                let y = self.par("assemble.action", move |ctx| sum.action(&s, ctx, &x, t))?;
                self.reply_vec(cx, &y, unit)
            }
            None => {
                let a = self.par("assemble.matrix", move |ctx| sum.matrix(&s, ctx))?;
                self.reply_mat(cx, &a, unit)
            }
        }
    }
}

fn terms(cx: &ServiceCtx<'_>, args: &Value) -> Res<Vec<(f64, OpRef)>> {
    let list = args["terms"].as_array().cloned().unwrap_or_default();
    list.iter()
        .map(|t| {
            let c = t[0].as_f64().unwrap_or(0.0);
            Ok((c, op_ref(cx, &t[1])?))
        })
        .collect()
}

fn slot(args: &Value) -> String {
    args["slot"].as_str().unwrap_or("default").to_string()
}

fn history(eng: &Engine, v: &Value) -> Res<HistoryId> {
    match eng.get_handle(v)? {
        Handle::History(h) | Handle::Past(h) => Ok(h),
        _ => Err(bad(
            codes::BATCH_BAD_REF,
            format!("{v} is not a history handle"),
        )),
    }
}

/// A history the module may change: one it opened itself.
fn own_history(eng: &Engine, v: &Value) -> Res<HistoryId> {
    match eng.get_handle(v)? {
        Handle::Past(_) => Err(bad(
            codes::BATCH_BAD_REF,
            format!("{v} is the kernel's history of a field: a module can only read it"),
        )),
        _ => history(eng, v),
    }
}

/// What helps against a step whose Newton loop fails.
const IN_STEP: &str = "take a smaller [time] dt0, or set on_numerical = \"retry_smaller_dt\" in [failure]; an integrator that chooses the smaller step itself calls core.nonlinear.solve with allow_failure = true";

type ServiceFn = Box<dyn Fn(&Engine, &ServiceCtx<'_>, Value) -> Res<Value> + Send + Sync>;

/// Registers every core.* service on `host`.
pub fn register(host: &Host, eng: &Arc<Engine>) -> Res<()> {
    let e = eng.clone();
    let add = |name: &'static str, f: ServiceFn| -> Res<()> {
        let e = e.clone();
        host.register_service(FnService::new(name, move |cx, args| f(&e, cx, args)))
    };

    add(
        "core.assemble.matrix",
        Box::new(|e, cx, a| {
            let op = op_ref(cx, &a["op"])?;
            let u = opt_values(cx, &a["u"])?;
            let raw = a["constraints"] == "none";
            let n = match op {
                OpRef::Named(n) => n,
                OpRef::Matrix(_) if raw || u.is_some() => {
                    return Err(bad(
                        codes::BATCH_TYPE_MISMATCH,
                        "constraints = \"none\" and u need an operator name: a matrix object is already assembled",
                    ));
                }
                op => return e.combination(cx, &[(1.0, op)], None, t_of(&a)),
            };
            let sys = e.system()?;
            sys.named(&n)?;
            if let Some(u) = &u {
                check_len(&sys, u, "u")?;
            } else if !raw {
                return e.combination(cx, &[(1.0, OpRef::Named(n))], None, t_of(&a));
            }
            let (s, t) = (sys.clone(), t_of(&a));
            let m = e.par("assemble.matrix", move |ctx| {
                let (terms, at) = ([(1.0, &s.named[&n])], At::new(t, u.as_deref()));
                match raw {
                    true => s.raw_matrix(ctx, &terms, at),
                    false => s.matrix(ctx, &terms, at),
                }
            })?;
            e.reply_mat(cx, &m, sys.forms.unit())
        }),
    )?;
    add(
        "core.assemble.force",
        Box::new(|e, cx, a| {
            let sys = e.system()?;
            let u = opt_values(cx, &a["u"])?;
            let t = need_t(e, "core.assemble.force", &a)?;
            e.time_operators(cx.host, &sys, t)?;
            let s = sys.clone();
            let raw = a["constraints"] == "none";
            // The system keeps the rest f of its left side; the force is -f.
            let mut y = e.par("assemble.force", move |ctx| match &s.rhs {
                Some(op) if raw => s.raw_vector(ctx, op, At::new(t, u.as_deref())),
                Some(op) => s.vector(ctx, op, At::new(t, u.as_deref())),
                None => Ok(vec![0.0; s.n()]),
            })?;
            y.iter_mut().for_each(|v| *v = 0.0 - *v);
            e.reply_vec(cx, &y, sys.forms.unit())
        }),
    )?;
    add(
        "core.assemble.jacobian",
        Box::new(|e, cx, a| {
            let sys = e.system()?;
            let u = values(cx, &a["u"])?;
            let t = need_t(e, "core.assemble.jacobian", &a)?;
            e.time_operators(cx.host, &sys, t)?;
            let unit = sys.forms.unit();
            let action = a["mode"] == "action";
            let v = opt_values(cx, &a["v"])?;
            let s = sys.clone();
            if action {
                let v =
                    v.ok_or_else(|| bad(codes::BATCH_TYPE_MISMATCH, "mode = action needs v"))?;
                let y = e.par("assemble.jacobian", move |ctx| match &s.rhs_jacobian {
                    Some(j) => s.action(ctx, &[(1.0, j)], &v, At::state(t, &u)),
                    None => Ok(vec![0.0; s.n()]),
                })?;
                e.reply_vec(cx, &y, unit)
            } else {
                let m = e.par("assemble.jacobian", move |ctx| {
                    let ops: Vec<(f64, &Op)> = s.rhs_jacobian.iter().map(|j| (1.0, j)).collect();
                    s.matrix(ctx, &ops, At::state(t, &u))
                })?;
                e.reply_mat(cx, &m, unit)
            }
        }),
    )?;
    add(
        "core.assemble.term",
        Box::new(|e, cx, a| {
            let sys = e.system()?;
            let mut given = std::collections::BTreeMap::new();
            let mut sizes = std::collections::BTreeMap::new();
            for (n, v) in a["coefficients"].as_object().into_iter().flatten() {
                let x = values(cx, v)?;
                let unit = cx
                    .object(v)?
                    .array("values")
                    .ok()
                    .and_then(|a| a.meta().unit);
                sizes.insert(n.clone(), (x.len(), unit.unwrap_or(Unit::ONE)));
                given.insert(n.clone(), x);
            }
            let text = a["term"].as_str().unwrap_or_default();
            let vector = a["out"] == "vector";
            let out = if vector {
                fem_form::OutKind::Vector
            } else {
                fem_form::OutKind::Matrix
            };
            let op = sys.term(text, &sizes, None, out)?;
            if let Some(name) = sys.time_in(&op).filter(|_| a["t"].is_null()) {
                return Err(bad(
                    codes::BATCH_TYPE_MISMATCH,
                    format!("\"{text}\" depends on the time, through {name}: give t"),
                ));
            }
            let (s, t) = (sys.clone(), t_of(&a));
            if vector {
                let y = e.par("assemble.term", move |ctx| {
                    s.term_vector(ctx, &op, At::with(t, &given))
                })?;
                e.reply_vec(cx, &y, sys.forms.unit())
            } else {
                let m = e.par("assemble.term", move |ctx| {
                    s.term_matrix(ctx, &op, At::with(t, &given))
                })?;
                e.reply_mat(cx, &m, sys.forms.unit())
            }
        }),
    )?;
    add(
        "core.assemble.action",
        Box::new(|e, cx, a| {
            let op = op_ref(cx, &a["op"])?;
            let x = values(cx, &a["x"])?;
            let c = a["scale"].as_f64().unwrap_or(1.0);
            e.combination(cx, &[(c, op)], Some(x), t_of(&a))
        }),
    )?;
    add(
        "core.assemble.combination",
        Box::new(|e, cx, a| {
            let ts = terms(cx, &a)?;
            let x = if a["mode"] == "action" {
                Some(
                    values(cx, &a["x"])
                        .map_err(|_| bad(codes::BATCH_TYPE_MISMATCH, "mode = action needs x"))?,
                )
            } else {
                None
            };
            e.combination(cx, &ts, x, t_of(&a))
        }),
    )?;
    add(
        "core.assemble.lumped",
        Box::new(|e, cx, a| {
            let op = op_ref(cx, &a["op"])?;
            let sys = e.system()?;
            if a["method"] == "hrz" {
                let OpRef::Named(n) = op else {
                    return Err(bad(
                        codes::BATCH_TYPE_MISMATCH,
                        "HRZ lumping works cell by cell and needs an operator name, not a matrix",
                    ));
                };
                sys.named(&n)?;
                let s = sys.clone();
                let d = e.par("assemble.lumped", move |ctx| {
                    s.lumped(ctx, &s.named[&n], 0.0)
                })?;
                return e.reply_vec(cx, &d, sys.forms.unit());
            }
            let m = match op {
                OpRef::Matrix(m) => (*m).clone(),
                OpRef::Named(n) => {
                    sys.named(&n)?;
                    let s = sys.clone();
                    let d = e.par("assemble.lumped", move |ctx| s.row_sums(ctx, &s.named[&n]))?;
                    return e.reply_vec(cx, &d, sys.forms.unit());
                }
            };
            let p = &m.pattern;
            let d: Vec<f64> = (0..p.rows)
                .map(|r| {
                    (p.indptr[r] as usize..p.indptr[r + 1] as usize)
                        .map(|k| m.data[k])
                        .sum()
                })
                .collect();
            e.reply_vec(cx, &d, sys.forms.unit())
        }),
    )?;

    // ------------------------------------------------------------ linalg
    add(
        "core.linalg.factorize",
        Box::new(|e, cx, a| {
            let m = cx.object(&a["a"])?;
            let s = slot(&a);
            e.linalg_setup(cx.host, Some(cx), &s, &m)?;
            Ok(json!({"handle": e.handle(Handle::Factor(s, m))}))
        }),
    )?;
    add(
        "core.linalg.solve",
        Box::new(|e, cx, a| {
            let (s, m) = if !a["handle"].is_null() {
                match e.get_handle(&a["handle"])? {
                    Handle::Factor(s, m) => (s, m),
                    _ => return Err(bad(codes::BATCH_BAD_REF, "not a factorization handle")),
                }
            } else if !a["a"].is_null() {
                (slot(&a), cx.object(&a["a"])?)
            } else {
                return Err(bad(
                    codes::BATCH_TYPE_MISMATCH,
                    "core.linalg.solve needs a or handle",
                ));
            };
            let b = cx.object(&a["b"])?;
            let x0 = if a["x0"].is_null() {
                None
            } else {
                Some(cx.object(&a["x0"])?)
            };
            let (x, report) = e.linalg_solve(cx.host, Some(cx), &s, &m, b, x0)?;
            Ok(json!({"ref": cx.put_as(&a["out"], x)?, "report": report}))
        }),
    )?;
    add(
        "core.linalg.matvec",
        Box::new(|e, cx, a| {
            let (ao, xo) = (cx.object(&a["a"])?, cx.object(&a["x"])?);
            let m = CsrMatrix::from_pxf(&ao).map_err(pxf_err)?;
            let x = vector_from_pxf(&xo).map_err(pxf_err)?;
            if x.len() != m.pattern.cols {
                return Err(bad(
                    codes::BATCH_TYPE_MISMATCH,
                    "x does not match the matrix",
                ));
            }
            // The unit of A x: that of the data times that of x.
            let data = ao.array("data").ok().and_then(|a| a.meta().unit);
            let units = data.unwrap_or(Unit::ONE);
            let unit = units.mul(unit_of(&xo).unwrap_or(Unit::ONE));
            let unit = unit.map_err(|e| bad(e.code(), e.to_string()))?;
            e.reply_vec(cx, &m.matvec(&x), unit)
        }),
    )?;
    add(
        "core.linalg.eigen",
        Box::new(|e, cx, a| {
            let s = slot(&a);
            let am = cx.object(&a["a"])?;
            let bm = match a["b"].is_null() {
                true => None,
                false => Some(cx.object(&a["b"])?),
            };
            let params = a.as_object().cloned().unwrap_or_default();
            let (r, report) = e.linalg_eigen(cx.host, Some(cx), &s, am, bm, &params)?;
            Ok(json!({"ref": cx.put(r), "report": report}))
        }),
    )?;
    add(
        "core.nonlinear.solve",
        Box::new(|e, cx, a| {
            let sys = e.system()?;
            let u = values(cx, &a["u"])?;
            check_len(&sys, &u, "u")?;
            let given = !a["terms"].is_null() || !a["b"].is_null();
            let step = match (sys.forms.transient(), given) {
                (false, false) => None,
                (true, true) => {
                    let sum = e.sum(&sys, &terms(cx, &a)?)?;
                    let b = opt_values(cx, &a["b"])?.unwrap_or_else(|| vec![0.0; sys.n()]);
                    check_len(&sys, &b, "b")?;
                    Some(StepEquation { sum, b })
                }
                (true, false) => {
                    return Err(bad(
                        codes::BATCH_TYPE_MISMATCH,
                        "with time derivatives core.nonlinear.solve needs terms, the matrices of the step with their factors, and b, what the step knows already: it solves sum c_k op_k u + b = F(t, u), F being core.assemble.force",
                    ));
                }
                (false, true) => {
                    return Err(bad(
                        codes::BATCH_TYPE_MISMATCH,
                        "terms and b are for problems with time derivatives: this one has a residual of its own",
                    ));
                }
            };
            // What the call leaves out comes from [nonlinear] (D-128).
            let mut limits = e.newton_settings();
            limits.atol = a["atol"].as_f64().unwrap_or(limits.atol);
            limits.rtol = a["rtol"].as_f64().unwrap_or(limits.rtol);
            if let Some(n) = a["max_iterations"].as_u64() {
                limits.max_iterations = u32::try_from(n).unwrap_or(u32::MAX);
            }
            limits.line_search = a["line_search"].as_bool().unwrap_or(limits.line_search);
            if let Some(n) = a["jacobian_every"].as_u64() {
                limits.jacobian_every = u32::try_from(n).unwrap_or(u32::MAX);
            }
            let t = need_t(e, "core.nonlinear.solve", &a)?;
            let in_step = step.is_some();
            let (n, ok) = e.newton(cx.host, Some(cx), &slot(&a), &u, t, step, limits)?;
            if !ok && a["allow_failure"] != true {
                let e = n.gave_up(t);
                // [nonlinear] is not for integrators.
                return Err(match in_step {
                    true => e.with_hint(IN_STEP),
                    false => e,
                });
            }
            let r = cx.put_as(&a["out"], e.vector(&n.u, sys.forms.state_unit())?)?;
            Ok(
                json!({"ref": r, "converged": ok, "iterations": n.iterations(), "residuals": n.norms}),
            )
        }),
    )?;

    // ------------------------------------------------------------ vectors
    add(
        "core.vector.combine",
        Box::new(|e, cx, a| {
            let list = a["terms"].as_array().cloned().unwrap_or_default();
            let mut y: Option<Vec<f64>> = None;
            let mut unit = Unit::ONE;
            for (k, t) in list.iter().enumerate() {
                let c = t[0].as_f64().unwrap_or(0.0);
                let o = cx.object(&t[1])?;
                if k == 0 {
                    unit = o
                        .array("values")
                        .ok()
                        .and_then(|a| a.meta().unit)
                        .unwrap_or(Unit::ONE);
                }
                let x = vector_from_pxf(&o).map_err(pxf_err)?;
                match &mut y {
                    None => y = Some(x.iter().map(|v| c * v).collect()),
                    Some(y) => {
                        if y.len() != x.len() {
                            return Err(bad(
                                codes::BATCH_TYPE_MISMATCH,
                                "vectors of different lengths",
                            ));
                        }
                        for (p, q) in y.iter_mut().zip(&x) {
                            *p += c * q;
                        }
                    }
                }
            }
            let y = e.vector(&y.unwrap_or_default(), unit)?;
            Ok(json!({"ref": cx.put_as(&a["out"], y)?}))
        }),
    )?;
    add(
        "core.vector.dot",
        Box::new(|e, cx, a| {
            let (x, y) = (values(cx, &a["x"])?, values(cx, &a["y"])?);
            let free = e.free_mask(x.len())?;
            // Fixed order, one pass (D-054).
            let v: f64 = x
                .iter()
                .zip(&y)
                .zip(&free)
                .filter(|(_, f)| **f)
                .map(|((p, q), _)| p * q)
                .sum();
            Ok(json!({"value": v}))
        }),
    )?;
    add(
        "core.vector.norm",
        Box::new(|e, cx, a| {
            let x = values(cx, &a["x"])?;
            let free = e.free_mask(x.len())?;
            let it = x.iter().zip(&free).filter(|(_, f)| **f).map(|(v, _)| *v);
            let v = match a["kind"].as_str().unwrap_or("l2") {
                "max" => it.fold(0.0f64, |m, v| m.max(v.abs())),
                "wrms" => {
                    let atol = tolerance(cx, &a, "atol", x.len())?;
                    let rtol = tolerance(cx, &a, "rtol", x.len())?;
                    let r = opt_values(cx, &a["ref"])?.unwrap_or_else(|| vec![0.0; x.len()]);
                    let (mut s, mut n) = (0.0, 0usize);
                    for (i, v) in x.iter().enumerate() {
                        if free[i] {
                            let w = atol[i] + rtol[i] * r.get(i).copied().unwrap_or(0.0).abs();
                            let q = if w > 0.0 { v / w } else { *v };
                            s += q * q;
                            n += 1;
                        }
                    }
                    (s / n.max(1) as f64).sqrt()
                }
                _ => it.map(|v| v * v).sum::<f64>().sqrt(),
            };
            Ok(json!({"value": v}))
        }),
    )?;

    // ------------------------------------------------------------ constraints
    add(
        "core.constraints.values",
        Box::new(|e, cx, a| {
            let sys = e.system()?;
            let k = a["derivative"].as_u64().unwrap_or(0) as u8;
            let c = sys.constraints(need_t(e, "core.constraints.values", &a)?, k)?;
            let mut rows: Vec<(i32, f64)> = (0..c.len())
                .map(|i| (c.row(i).0, c.rhs.as_ref().map_or(0.0, |r| r[i])))
                .collect();
            rows.sort_by_key(|r| r.0);
            let vals: Vec<f64> = rows.iter().map(|r| r.1).collect();
            let dofs: Vec<f64> = rows.iter().map(|r| r.0 as f64).collect();
            let v = cx.put(e.vector(&vals, sys.forms.state_unit())?);
            let d = cx.put(e.vector(&dofs, Unit::ONE)?);
            Ok(json!({"ref": v, "dofs": d}))
        }),
    )?;
    add(
        "core.constraints.apply",
        Box::new(|e, cx, a| {
            let sys = e.system()?;
            let x = values(cx, &a["x"])?;
            check_len(&sys, &x, "x")?;
            let k = a["derivative"].as_u64().unwrap_or(0) as u8;
            // Without their values the constraints are those of any time.
            let zero = a["homogeneous"] == true;
            let t = match zero {
                true => t_of(&a),
                false => need_t(e, "core.constraints.apply", &a)?,
            };
            let y = sys.apply_constraints(&x, t, k, zero)?;
            let unit = cx
                .object(&a["x"])?
                .array("values")
                .ok()
                .and_then(|a| a.meta().unit)
                .unwrap_or(sys.forms.state_unit());
            Ok(json!({"ref": cx.put_as(&a["out"], e.vector(&y, unit)?)?}))
        }),
    )?;

    // ------------------------------------------------------------ history
    add(
        "core.history.open",
        Box::new(|e, cx, a| {
            let sys = e.system()?;
            let name = a["name"].as_str().unwrap_or_default();
            if let Some(h) = e.named_history(cx.module.as_str(), name) {
                return Ok(json!({"handle": e.handle(Handle::History(h))}));
            }
            let len = a["len"].as_u64().map(|n| n as usize).unwrap_or(sys.n());
            let cap = a["capacity"].as_u64().map(|n| n as usize);
            let meta = ArrayMeta {
                dtype: DType::F64,
                shape: [len].into_iter().collect(),
                unit: Some(sys.forms.state_unit()),
            };
            let owner = Owner::Module(cx.module.clone());
            let h = e
                .store()
                .history_open(meta, cap, owner)
                .map_err(store_err)?;
            e.name_history(cx.module.as_str(), name, h);
            Ok(json!({"handle": e.handle(Handle::History(h))}))
        }),
    )?;
    add(
        "core.history.append",
        Box::new(|e, cx, a| {
            let h = own_history(e, &a["handle"])?;
            let given = entry(cx, &a)?;
            let targets = e.history_targets(cx, h, &given)?;
            let first = targets.first().copied().unwrap_or(h);
            let first = e.store().history_info(first).map_err(store_err)?.len == 0;
            // All of them can take it, or none does.
            for (id, (name, v, _)) in targets.iter().zip(&given) {
                let i = e.store().history_info(*id).map_err(store_err)?;
                if i.entry_len != v.len() {
                    let m = format!(
                        "{name} has {} values, the entries before {}",
                        v.len(),
                        i.entry_len
                    );
                    return Err(bad(codes::STORE_HISTORY_SHAPE, m));
                }
            }
            e.append_stamp(cx, h, &a, first)?;
            for (id, (_, v, _)) in targets.into_iter().zip(given) {
                e.with_store_ctx("history.append", move |st, ctx| {
                    st.history_append(ctx, id, &v).map_err(store_err)
                })?;
            }
            Ok(json!({}))
        }),
    )?;
    add(
        "core.history.read",
        Box::new(|e, cx, a| {
            let h = history(e, &a["handle"])?;
            let first = a["k"].as_u64().unwrap_or(0);
            let count = a["count"].as_u64().unwrap_or(1).max(1);
            let names: Vec<&str> = a["names"]
                .as_array()
                .map_or(vec![], |l| l.iter().filter_map(Value::as_str).collect());
            let mut parts = e.history_parts(h);
            if parts.is_empty() {
                parts.push(("x".into(), h));
            }
            if !names.is_empty() {
                parts = names
                    .iter()
                    .map(|n| Ok((n.to_string(), e.history_part(h, Some(n))?)))
                    .collect::<Res<_>>()?;
            }
            let read = |id: HistoryId, k: u64| {
                e.with_store_ctx("history.read", move |st, ctx| {
                    st.history_read(ctx, id, k as usize).map_err(store_err)
                })
            };
            let stamps = e.history_stamps(h);
            let mut entries = Vec::new();
            for k in first..first + count {
                let mut values = serde_json::Map::new();
                for (name, id) in &parts {
                    let v = read(*id, k)?;
                    let unit = e.store().history_info(*id).ok().and_then(|i| i.unit);
                    let v = e.vector(&v, unit.unwrap_or(Unit::ONE))?;
                    values.insert(name.clone(), json!({"ref": cx.put(v)}));
                }
                let mut one = json!({"k": k, "values": values});
                if let Some(id) = stamps {
                    let s = read(id, k)?;
                    if s[0].is_finite() {
                        one["step"] = json!(s[0] as u64);
                    }
                    if s[1].is_finite() {
                        one["t"] = json!(s[1]);
                    }
                }
                entries.push(one);
            }
            let newest = entries[0]["values"][parts[0].0.as_str()]["ref"].clone();
            Ok(json!({"ref": newest, "entries": entries}))
        }),
    )?;
    add(
        "core.history.combine",
        Box::new(|e, cx, a| {
            let h = history(e, &a["handle"])?;
            let h = e.history_part(h, a["name"].as_str())?;
            let first = a["first"].as_u64().unwrap_or(0) as usize;
            let mut w = vec![0.0; first];
            w.extend(
                a["weights"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
                    .iter()
                    .map(|v| v.as_f64().unwrap_or(0.0)),
            );
            let mode = match a["sum"].as_str() {
                Some("plain") => SumMode::Plain,
                _ => SumMode::Kahan,
            };
            let arr = e.with_store_ctx("history.combine", move |st, ctx| {
                st.history_combine(ctx, h, &w, mode).map_err(store_err)
            })?;
            let unit = arr.meta().unit.unwrap_or(Unit::ONE);
            let v: Vec<f64> = arr.to_vec().map_err(pxf_err)?;
            e.reply_vec(cx, &v, unit)
        }),
    )?;
    add(
        "core.history.drop_oldest",
        Box::new(|e, _, a| {
            let h = own_history(e, &a["handle"])?;
            let n = a["n"].as_u64().unwrap_or(0) as usize;
            for id in e.history_group(h) {
                e.store().history_drop_oldest(id, n).map_err(store_err)?;
            }
            Ok(json!({}))
        }),
    )?;
    add(
        "core.history.drop_newest",
        Box::new(|e, _, a| {
            let h = own_history(e, &a["handle"])?;
            let n = a["n"].as_u64().unwrap_or(0) as usize;
            for id in e.history_group(h) {
                e.store().history_drop_newest(id, n).map_err(store_err)?;
            }
            Ok(json!({}))
        }),
    )?;
    add(
        "core.history.info",
        Box::new(|e, _, a| {
            let h = history(e, &a["handle"])?;
            let group = e.history_group(h);
            let st = e.store();
            let one = |id: &HistoryId| st.history_info(*id).map_err(store_err);
            let all = group.iter().map(one).collect::<Res<Vec<_>>>()?;
            let bytes = |chunks: &dyn Fn(&fem_store::HistoryInfo) -> usize| -> u64 {
                let one = |i| (chunks(i) * i.entry_len * 8 * i.per_chunk) as u64;
                all.iter().map(one).sum()
            };
            // The stamps are the kernel's own; the length is that of all
            // named vectors together.
            let own = all.len() - usize::from(e.history_stamps(h).is_some());
            let len: usize = all[..own].iter().map(|i| i.entry_len).sum();
            Ok(json!({
                "entries": all[0].len, "len": len,
                "bytes_ram": bytes(&|i| i.chunks_ram), "bytes_disk": bytes(&|i| i.chunks_disk),
            }))
        }),
    )?;
    add(
        "core.history.times",
        Box::new(|e, _, a| {
            let h = history(e, &a["handle"])?;
            let n = e.history_group(h).first().copied().unwrap_or(h);
            let n = e.store().history_info(n).map_err(store_err)?.len;
            let id = match e.history_stamps(h) {
                Some(id) => id,
                None if n == 0 => return Ok(json!({"times": [], "steps": []})),
                None => {
                    return Err(bad(
                        codes::BATCH_TYPE_MISMATCH,
                        "the entries of this history have no times: give step and t to core.history.append",
                    ));
                }
            };
            let all = e.with_store_ctx("history.times", move |st, ctx| {
                let read = |k| st.history_read(ctx, id, k).map_err(store_err);
                (0..n).map(read).collect::<Res<Vec<_>>>()
            })?;
            let times: Vec<f64> = all.iter().map(|s| s[1]).collect();
            let steps: Vec<u64> = all.iter().map(|s| s[0].max(0.0) as u64).collect();
            Ok(json!({"times": times, "steps": steps}))
        }),
    )?;
    add(
        "core.history.close",
        Box::new(|e, _, a| {
            let h = own_history(e, &a["handle"])?;
            let mut all = e.history_group(h);
            if !all.contains(&h) {
                all.push(h);
            }
            for id in all {
                e.store().history_close(id).map_err(store_err)?;
                e.forget_history(id);
            }
            Ok(json!({}))
        }),
    )?;

    // ------------------------------------------------------------ cache
    let key = |cx: &ServiceCtx<'_>, a: &Value| -> CacheKey {
        // While a module is developed its version stays and its code does not.
        let version = cx.host.instance(cx.instance).map(|i| {
            let r = &i.record;
            if cx.host.dev() {
                format!("{} {}", r.version, r.hash.to_hex())
            } else {
                r.version.to_string()
            }
        });
        let version = version.unwrap_or_default();
        CacheKey::new(&cx.module, &version, &a["key"])
    };
    add(
        "core.cache.put",
        Box::new(move |e, cx, a| {
            let o = cx.object(&a["x"])?;
            let k = key(cx, &a);
            let stored = e.store().cache_put(&k, &o).map_err(store_err)?;
            Ok(json!({"stored": stored}))
        }),
    )?;
    add(
        "core.cache.get",
        Box::new(move |e, cx, a| {
            let k = key(cx, &a);
            match e.store().cache_get(&k).map_err(store_err)? {
                Some(o) => Ok(json!({"hit": true, "ref": cx.put(Arc::new(o))})),
                None => Ok(json!({"hit": false})),
            }
        }),
    )?;
    add(
        "core.output.emit",
        Box::new(|e, cx, a| {
            let t = need_t(e, "core.output.emit", &a)?;
            let refused = |m: String| Err(bad(codes::BATCH_TYPE_MISMATCH, m));
            let emits = e.clock.get().and_then(|c| c.solver.as_ref());
            if emits != Some(&cx.module) {
                return refused(format!(
                    "core.output.emit is for a module that replaces the solve, one of type monolithic or with a span: the kernel writes the outputs of the steps of {} itself, as [output] asks",
                    cx.module
                ));
            }
            if let Some(c) = e.clock.get().filter(|c| c.runs) {
                let tol = time_tolerance(c.start, c.end);
                if !(c.start - tol..=c.end + tol).contains(&t) {
                    return refused(format!(
                        "core.output.emit at t = {t}, outside of the run from {} to {}",
                        c.start, c.end
                    ));
                }
            }
            let u = values(cx, &a["u"])?;
            // A module that replaces the solve runs before there is a
            // system; what it emits is checked with its solution.
            if let Ok(sys) = e.system() {
                check_len(&sys, &u, "u")?;
            }
            let mut all = e.emitted.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((last, _)) = all.last().filter(|(last, _)| t <= *last) {
                return refused(format!(
                    "core.output.emit at t = {t} after one at t = {last}: the times must increase"
                ));
            }
            all.push((t, u));
            Ok(json!({}))
        }),
    )?;
    add(
        "core.form.eval",
        Box::new(|e, _, a| {
            let sys = e.system()?;
            let mut vars: Vec<(String, Vec<f64>)> = Vec::new();
            let list = |v: &Value| -> Vec<f64> {
                let l = v.as_array().into_iter().flatten();
                l.map(|x| x.as_f64().unwrap_or(f64::NAN)).collect()
            };
            if let Some(v) = a["of"].as_str() {
                vars.push((v.into(), list(&a["at"])));
            }
            for (n, v) in a["vars"].as_object().into_iter().flatten() {
                vars.push((n.clone(), list(v)));
            }
            let n = vars.iter().map(|v| v.1.len()).max().unwrap_or(1).max(1);
            if let Some((name, v)) = vars.iter().find(|v| v.1.len() != 1 && v.1.len() != n) {
                return Err(bad(
                    codes::BATCH_TYPE_MISMATCH,
                    format!("{name} has {} values, others have {n}", v.len()),
                ));
            }
            // Position is not given: x, y and z are variables like others.
            // Coefficients of the problem may depend on it and on t.
            let xyz = ["x", "y", "z"];
            let place = |name: &str| xyz.iter().position(|x| *x == name);
            let mut slots = xyz.len();
            let mut names: Vec<(String, Expr)> = Vec::new();
            let mut at: Vec<usize> = Vec::new();
            for (name, _) in &vars {
                let slot = place(name).unwrap_or_else(|| {
                    slots += 1;
                    slots - 1
                });
                at.push(slot);
                names.push((name.clone(), Expr::X(slot)));
            }
            for (n, (_, v)) in &sys.forms.coeffs {
                if names.iter().any(|x| x.0 == *n) {
                    continue;
                }
                match &v[..] {
                    [Val::Const(c, _)] => names.push((n.clone(), Expr::Num(*c))),
                    [Val::Expr(e, _)] => names.push((n.clone(), e.clone())),
                    // Vectors and tensors have no place in a scalar one.
                    _ => {}
                }
            }
            let text = a["expr"].as_str().unwrap_or_default();
            let f = Expr::parse_with(text, &names)
                .map_err(|e| bad(codes::FORM_PARSE, format!("\"{text}\": {e}")))?;
            let given = |k: usize| at.contains(&k);
            if let Some(k) = (0..xyz.len()).find(|&k| f.depends_on_x(k) && !given(k)) {
                return Err(bad(
                    codes::BATCH_TYPE_MISMATCH,
                    format!("\"{text}\" depends on {}: give its values in vars", xyz[k]),
                ));
            }
            let t = a["t"].as_f64();
            if f.depends_on_t() && t.is_none() {
                return Err(bad(
                    codes::BATCH_TYPE_MISMATCH,
                    format!("\"{text}\" depends on the time: give t"),
                ));
            }
            let mut x = vec![0.0; slots];
            let out: Vec<f64> = (0..n)
                .map(|i| {
                    for (slot, (_, v)) in at.iter().zip(&vars) {
                        x[*slot] = v[if v.len() == 1 { 0 } else { i }];
                    }
                    f.eval(&x, t.unwrap_or(0.0))
                })
                .collect();
            Ok(json!({"values": out}))
        }),
    )?;
    Ok(())
}

impl Engine {
    /// True for free (unconstrained) dofs.
    pub fn free_mask(&self, n: usize) -> Res<Vec<bool>> {
        let sys = self.system()?;
        let mut f = vec![true; n];
        for d in sys.constrained()? {
            if let Some(x) = f.get_mut(d as usize) {
                *x = false;
            }
        }
        Ok(f)
    }
}

/// A stand-in object type check (kept for the module-facing API).
pub fn is_vector(o: &PxfObject) -> bool {
    o.object_type() == "Vector"
}
