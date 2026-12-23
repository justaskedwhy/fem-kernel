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
use crate::system::{At, Op, System};
use fem_plan::expr::Expr;
use fem_plan::units::Val;

/// The names registered here.
pub const NAMES: &[&str] = &[
    "core.assemble.matrix",
    "core.assemble.rhs",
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

impl Engine {
    fn reply_vec(&self, cx: &ServiceCtx<'_>, v: &[f64], unit: Unit) -> Res<Value> {
        Ok(cx.reply_obj(self.vector(v, unit)?))
    }

    fn reply_mat(&self, cx: &ServiceCtx<'_>, m: &CsrMatrix, unit: Unit) -> Res<Value> {
        let o = m.to_pxf(&self.alloc, unit, false).map_err(pxf_err)?;
        Ok(cx.reply_obj(Arc::new(o)))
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
        let named: Vec<(f64, String)> = terms
            .iter()
            .filter_map(|(c, o)| match o {
                OpRef::Named(n) => Some((*c, n.clone())),
                _ => None,
            })
            .collect();
        for (_, n) in &named {
            sys.named(n)?;
        }
        let mats: Vec<(f64, Arc<CsrMatrix>)> = terms
            .iter()
            .filter_map(|(c, o)| match o {
                OpRef::Matrix(m) => Some((*c, m.clone())),
                _ => None,
            })
            .collect();
        match x {
            Some(x) => {
                check_len(&sys, &x, "x")?;
                let s = sys.clone();
                let xx = x.clone();
                let mut y = self.par("assemble.action", move |ctx| {
                    let ops: Vec<(f64, &str)> =
                        named.iter().map(|(c, n)| (*c, n.as_str())).collect();
                    s.named_action(ctx, &ops, &xx, t)
                })?;
                for (c, m) in &mats {
                    let mx = fem_assembly::fold_vector(&sys.constraints(t, 0)?, &m.matvec(&x))
                        .map_err(pxf_err)?;
                    for (a, b) in y.iter_mut().zip(mx) {
                        *a += c * b;
                    }
                }
                self.reply_vec(cx, &y, unit)
            }
            None => {
                let s = sys.clone();
                let only_objects = named.is_empty();
                let mut a = self.par("assemble.matrix", move |ctx| s.named_matrix(ctx, named))?;
                if !mats.is_empty() && only_objects {
                    // Only objects: start from zero.
                    a.data.iter_mut().for_each(|v| *v = 0.0);
                }
                for (c, m) in &mats {
                    if m.pattern.indptr != a.pattern.indptr
                        || m.pattern.indices != a.pattern.indices
                    {
                        return Err(bad(
                            codes::ASSEMBLY_PATTERN_MISS,
                            "a matrix object in a combination must have the system's pattern",
                        ));
                    }
                    for (p, q) in a.data.iter_mut().zip(&m.data) {
                        *p += c * q;
                    }
                }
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
        Handle::History(h) => Ok(h),
        _ => Err(bad(
            codes::BATCH_BAD_REF,
            format!("{v} is not a history handle"),
        )),
    }
}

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
            if a["constraints"] == "none" {
                let OpRef::Named(n) = op else {
                    return Err(bad(
                        codes::BATCH_TYPE_MISMATCH,
                        "constraints = \"none\" needs an operator name: a matrix object is already assembled",
                    ));
                };
                let sys = e.system()?;
                sys.named(&n)?;
                let (s, t) = (sys.clone(), t_of(&a));
                let m = e.par("assemble.matrix", move |ctx| {
                    s.raw_matrix(ctx, &[(1.0, &s.named[&n])], At::new(t, u.as_deref()))
                })?;
                return e.reply_mat(cx, &m, sys.forms.unit());
            }
            e.combination(cx, &[(1.0, op)], None, t_of(&a))
        }),
    )?;
    add(
        "core.assemble.rhs",
        Box::new(|e, cx, a| {
            let sys = e.system()?;
            let u = opt_values(cx, &a["u"])?;
            let t = t_of(&a);
            let s = sys.clone();
            let y = e.par("assemble.rhs", move |ctx| match &s.rhs {
                Some(op) => s.vector(ctx, op, At::new(t, u.as_deref())),
                None => Ok(vec![0.0; s.n()]),
            })?;
            e.reply_vec(cx, &y, sys.forms.unit())
        }),
    )?;
    add(
        "core.assemble.jacobian",
        Box::new(|e, cx, a| {
            let sys = e.system()?;
            let u = values(cx, &a["u"])?;
            let t = t_of(&a);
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
                    e.par("assemble.lumped", move |ctx| {
                        s.matrix(ctx, &[(1.0, &s.named[&n])], At::time(0.0))
                    })?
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
            Ok(json!({"ref": cx.put(x), "report": report}))
        }),
    )?;
    add(
        "core.linalg.matvec",
        Box::new(|e, cx, a| {
            let m = CsrMatrix::from_pxf(&*cx.object(&a["a"])?).map_err(pxf_err)?;
            let x = values(cx, &a["x"])?;
            if x.len() != m.pattern.cols {
                return Err(bad(
                    codes::BATCH_TYPE_MISMATCH,
                    "x does not match the matrix",
                ));
            }
            e.reply_vec(cx, &m.matvec(&x), Unit::ONE)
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
            if sys.forms.transient() {
                return Err(bad(
                    codes::FORM_UNSUPPORTED,
                    "core.nonlinear.solve serves the stationary residual; time integrators build their Newton loop from core.assemble.*",
                ));
            }
            let u = values(cx, &a["u"])?;
            // What the call leaves out comes from [nonlinear] (D-128).
            let mut limits = e.newton_settings();
            limits.atol = a["atol"].as_f64().unwrap_or(limits.atol);
            limits.rtol = a["rtol"].as_f64().unwrap_or(limits.rtol);
            if let Some(n) = a["max_iters"].as_u64() {
                limits.max_iterations = u32::try_from(n).unwrap_or(u32::MAX);
            }
            let (n, ok) = e.newton(cx.host, Some(cx), &slot(&a), &u, t_of(&a), limits)?;
            let r = cx.put(e.vector(&n.u, sys.forms.state_unit())?);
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
            e.reply_vec(cx, &y.unwrap_or_default(), unit)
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
                    let atol = a["atol"].as_f64().unwrap_or(0.0);
                    let rtol = a["rtol"].as_f64().unwrap_or(0.0);
                    let r = opt_values(cx, &a["ref"])?.unwrap_or_else(|| vec![0.0; x.len()]);
                    let (mut s, mut n) = (0.0, 0usize);
                    for (i, v) in x.iter().enumerate() {
                        if free[i] {
                            let w = atol + rtol * r.get(i).copied().unwrap_or(0.0).abs();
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
            let c = sys.constraints(t_of(&a), k)?;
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
            let y = sys.apply_constraints(&x, t_of(&a), k, a["homogeneous"] == true)?;
            let unit = cx
                .object(&a["x"])?
                .array("values")
                .ok()
                .and_then(|a| a.meta().unit)
                .unwrap_or(sys.forms.state_unit());
            e.reply_vec(cx, &y, unit)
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
            let h = history(e, &a["handle"])?;
            let x = values(cx, &a["x"])?;
            e.with_store_ctx("history.append", move |st, ctx| {
                st.history_append(ctx, h, &x).map_err(store_err)
            })?;
            Ok(json!({}))
        }),
    )?;
    add(
        "core.history.read",
        Box::new(|e, cx, a| {
            let h = history(e, &a["handle"])?;
            let k = a["k"].as_u64().unwrap_or(0) as usize;
            let v = e.with_store_ctx("history.read", move |st, ctx| {
                st.history_read(ctx, h, k).map_err(store_err)
            })?;
            let unit = e
                .store()
                .history_info(h)
                .ok()
                .and_then(|i| i.unit)
                .unwrap_or(Unit::ONE);
            e.reply_vec(cx, &v, unit)
        }),
    )?;
    add(
        "core.history.combine",
        Box::new(|e, cx, a| {
            let h = history(e, &a["handle"])?;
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
            let arr = e.with_store_ctx("history.combine", move |st, ctx| {
                st.history_combine(ctx, h, &w, SumMode::Kahan)
                    .map_err(store_err)
            })?;
            let unit = arr.meta().unit.unwrap_or(Unit::ONE);
            let v: Vec<f64> = arr.to_vec().map_err(pxf_err)?;
            e.reply_vec(cx, &v, unit)
        }),
    )?;
    add(
        "core.history.drop_oldest",
        Box::new(|e, _, a| {
            let h = history(e, &a["handle"])?;
            e.store()
                .history_drop_oldest(h, a["n"].as_u64().unwrap_or(0) as usize)
                .map_err(store_err)?;
            Ok(json!({}))
        }),
    )?;
    add(
        "core.history.drop_newest",
        Box::new(|e, _, a| {
            let h = history(e, &a["handle"])?;
            e.store()
                .history_drop_newest(h, a["n"].as_u64().unwrap_or(0) as usize)
                .map_err(store_err)?;
            Ok(json!({}))
        }),
    )?;
    add(
        "core.history.info",
        Box::new(|e, _, a| {
            let h = history(e, &a["handle"])?;
            let i = e.store().history_info(h).map_err(store_err)?;
            let per = (i.entry_len * 8) as u64 * i.per_chunk as u64;
            Ok(
                json!({"entries": i.len, "len": i.entry_len, "bytes_ram": per * i.chunks_ram as u64, "bytes_disk": per * i.chunks_disk as u64}),
            )
        }),
    )?;
    add(
        "core.history.close",
        Box::new(|e, _, a| {
            let h = history(e, &a["handle"])?;
            e.store().history_close(h).map_err(store_err)?;
            e.forget_history(h);
            Ok(json!({}))
        }),
    )?;

    // ------------------------------------------------------------ cache
    let key = |cx: &ServiceCtx<'_>, a: &Value| -> CacheKey {
        let version = cx
            .host
            .instance(cx.instance)
            .map(|i| i.record.version.to_string())
            .unwrap_or_default();
        CacheKey::new(&cx.module, &version, &a["key"])
    };
    add(
        "core.cache.put",
        Box::new(move |e, cx, a| {
            let o = cx.object(&a["x"])?;
            let k = key(cx, &a);
            e.store().cache_put(&k, &o).map_err(store_err)?;
            Ok(json!({}))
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
            let u = values(cx, &a["u"])?;
            // A module that replaces the solve runs before there is a
            // system; what it emits is checked with its solution.
            if let Ok(sys) = e.system() {
                check_len(&*sys, &u, "u")?;
            }
            e.emitted
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((t_of(&a), u));
            Ok(json!({}))
        }),
    )?;
    add(
        "core.form.eval",
        Box::new(|e, _, a| {
            let sys = e.system()?;
            let mut names: Vec<(String, Expr)> = Vec::new();
            if let Some(v) = a["of"].as_str() {
                names.push((v.into(), Expr::X(0)));
            }
            for (n, (_, v)) in &sys.forms.coeffs {
                if let [Val::Const(c, _)] = v[..] {
                    names.push((n.clone(), Expr::Num(c)));
                }
            }
            let text = a["expr"].as_str().unwrap_or_default();
            let f = Expr::parse_with(text, &names)
                .map_err(|e| bad(codes::FORM_PARSE, format!("\"{text}\": {e}")))?;
            let at = a["at"].as_array().cloned().unwrap_or_default();
            let out: Vec<f64> = if at.is_empty() {
                vec![f.eval(&[0.0], 0.0)]
            } else {
                at.iter()
                    .map(|x| f.eval(&[x.as_f64().unwrap_or(f64::NAN)], 0.0))
                    .collect()
            };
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
