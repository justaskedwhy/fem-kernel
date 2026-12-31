//! The solve stage: stationary problems, load steps, eigenvalue problems
//! and the time loop (D-099 to D-103). Each function is one box of the
//! graph; the solution goes to `due`, from where the output boxes take it.

use std::collections::VecDeque;

use fem_host::{CallOutput, InstanceId, TimeStep};
use fem_ids::ObjectId;
use fem_plan::resolve::{INITIAL, time_tolerance};
use fem_store::{StateSet, StepStage};

use super::*;
use crate::engine::{Newton, NewtonStep};
use crate::files::Data;
use crate::sched::{Flow, Work};
use crate::system::{At, StartValues};
use fem_schema::words::number;

/// The time loop between two of its nodes.
pub(super) struct TimeLoop {
    /// The kernel owns the state: steps read the committed slots, the new
    /// state goes into the scratch slots, accepting swaps them (D-101).
    pub state: StateSet,
    pub t: f64,
    pub dt: f64,
    /// The next of the requested output times.
    pub next_out: usize,
    /// Time and step of the last checkpoint.
    pub last_checkpoint: (f64, u64),
    pub checkpoints: Vec<std::path::PathBuf>,
    /// Two times closer than this are the same.
    pub tol: f64,
    rejects: u64,
    pub integrator: Option<InstanceId>,
    /// What `step` gave, until `commit_step` takes it.
    step: Option<(StepStage, CallOutput)>,
    /// The integrator ended the run.
    stopped: bool,
    /// Steps rejected in all, by the integrator or after a failure.
    rejected: u64,
    /// The smallest and the largest step taken.
    sizes: Option<(f64, f64)>,
    /// What the integrator calls its scheme.
    method: Option<String>,
    /// The energy at the start and its largest relative change, when asked
    /// for.
    pub energy: Option<(f64, f64)>,
    /// When and with how many steps the loop began.
    began: (f64, u64),
    /// Of the state with the largest `u^T M u` so far: that, and the square
    /// of its frequency.
    swing: (f64, f64),
    pub trend: watch::Trend,
    /// The last accepted states for the hook `output.interpolate`, the
    /// newest first; empty when nothing asks for them. A run that goes on
    /// from a checkpoint and one on a new mesh start with one.
    past: VecDeque<Past>,
}

/// An accepted state in the store.
struct Past {
    t: f64,
    /// u, and u' and u'' when the state has them.
    parts: Vec<ObjectId>,
}

/// Their ports.
const PAST: [&str; 3] = ["values", "rates", "d2"];

/// Fewer steps to a period get a warning.
const STEPS_PER_PERIOD: f64 = 10.0;

/// The load loop.
#[derive(Default)]
pub(super) struct Loads {
    k: u64,
    n: u64,
    next_out: usize,
    /// The largest first residual of the steps so far.
    first: f64,
}

/// Where a time loop starts: at the initial data, or at a checkpoint.
pub(super) struct Start {
    pub states: Vec<Vec<f64>>,
    pub t: f64,
    pub dt: f64,
    pub next_out: usize,
    /// The energy at the very start and its largest change up to here, from
    /// a checkpoint.
    pub energy: Option<(f64, f64)>,
}

pub(super) fn no_loop() -> ErrorObject {
    ErrorObject::new(codes::PLAN_PROBLEM, "a step outside of the time loop")
}

/// Whether a smaller time step may cure an error: what the error says
/// itself (`recoverable`), else numerical ones. The kernel's wrappers carry
/// the module's own error.
fn may_retry(e: &ErrorObject) -> bool {
    match (e.recoverable, e.cause.as_deref()) {
        (Some(r), _) => r,
        (None, Some(c)) => may_retry(c),
        (None, None) => e.category == fem_schema::generated::error::Category::Numerical,
    }
}

/// `(dt_taken, dt_next)` of a step that was asked for `dt`, or what is wrong
/// with them. One that is rejected takes no time; one that stops the run
/// may, and has no next step.
fn check_result(r: &Value, dt: f64, tol: f64) -> Result<(f64, f64), String> {
    let status = r["status"].as_str().unwrap_or_default();
    // JSON has no NaN: it arrives as null.
    let finite = |k: &str| r[k].as_f64().filter(|x| x.is_finite());
    let is = |k: &str| match &r[k] {
        Value::Null => "is missing or not a number".to_string(),
        x => format!("= {}", x.as_f64().map_or(x.to_string(), number)),
    };
    let next = finite("dt_next").filter(|x| *x > 0.0);
    let next = || match next {
        Some(x) => Ok(x),
        None => Err(format!(
            "returned {status}, and dt_next {}: give the size of the next step, above zero",
            is("dt_next")
        )),
    };
    let taken = |least: f64| {
        let t = finite("dt_taken").filter(|t| *t >= least && *t <= dt * (1.0 + 1e-9) + tol);
        t.ok_or_else(|| {
            format!(
                "returned {status}, and dt_taken {}: give the size of the step it took, above zero and at most dt = {}",
                is("dt_taken"),
                number(dt)
            )
        })
    };
    match status {
        "accepted" => Ok((taken(f64::MIN_POSITIVE)?, next()?)),
        "rejected" => Ok((0.0, next()?)),
        "stop" if r["dt_taken"].is_null() => Ok((dt, dt)),
        "stop" => Ok((taken(0.0)?, dt)),
        _ => Ok((0.0, dt)),
    }
}

fn blame(e: ErrorObject, m: &SlotUse) -> ErrorObject {
    e.with_module(m.record.id.as_str())
}

impl Run {
    // ------------------------------------------------------------ initial data

    /// The `k`-th entry of `[initial.<field>]` (0 = value, 1 = rate, ...)
    /// per component, and whether to interpolate it; `None` when not given.
    fn initial_data(
        &self,
        sys: &Arc<System>,
        field: &lower::FieldDef,
        k: usize,
    ) -> Res<Option<(StartValues, bool)>> {
        let ini = self.problem.doc.initial.get(&field.name);
        let Some((ini, v)) = ini.and_then(|i| Some((i, i.extra.get(INITIAL[k])?))) else {
            let v = Val::Const(field.initial, field.unit);
            let start = k == 0 && field.initial != 0.0;
            return Ok(start.then(|| (StartValues::Values(vec![v; field.ncomp]), false)));
        };
        let bad = |e: String| ErrorObject::new(codes::PLAN_INITIAL_CONDITIONS, e);
        let v = match self.ucx.file(v) {
            None => StartValues::Values(self.ucx.values(v, field.ncomp).map_err(bad)?),
            Some(f) => {
                let (s, f) = (sys.clone(), f.map_err(bad)?);
                let i = sys.fields.iter().position(|x| x.def.name == field.name);
                let i = i.unwrap_or_default();
                let store = self.eng.store.clone();
                let read =
                    move |ctx: &_| Data::new(ctx, &store, &s.fields[i..=i], &f).map(Arc::new);
                StartValues::File(self.eng.par("initial", read)?)
            }
        };
        let interp = serde_json::to_value(ini.method).ok() == Some(json!("interpolate"));
        Ok(Some((v, interp)))
    }

    /// Initial data of every field: projected (default) or interpolated,
    /// with the constraint values at `t` (D-036). What is not given is 0.
    fn initial_state(&self, sys: &Arc<System>, k: usize, t: f64, project: bool) -> Res<Vec<f64>> {
        let mut u = vec![0.0; sys.n()];
        for (i, f) in sys.fields.iter().enumerate() {
            let Some((v, interp)) = self.initial_data(sys, &f.def, k)? else {
                continue;
            };
            // Without points or an interpolation of its own, a space gets
            // the projection (D-043).
            let direct = f.space.interpolates() || f.space.has_point_values();
            let direct = (interp || !project) && direct;
            let s = sys.clone();
            let x = match &v {
                StartValues::Values(v) if direct => {
                    let v = v.clone();
                    let at = move |ctx: &_| s.interpolate(ctx, i, &v, t).map(Some);
                    self.eng.par("interpolate", at)?
                }
                // Dof values of the field itself are taken as they are.
                StartValues::File(f) if direct || f.is_of(&s.fields[i].space) => {
                    let f = f.clone();
                    let at = move |ctx: &_| Ok(f.at_dofs(ctx, &s.fields[i].space));
                    self.eng.par("interpolate", at)?
                }
                _ => None,
            };
            let x = match x {
                Some(x) => x,
                None => self.project(sys, i, v, t, k as u8)?,
            };
            u[f.range()].copy_from_slice(&x);
        }
        sys.apply_constraints(&u, t, k as u8, false)
    }

    fn project(&self, sys: &Arc<System>, i: usize, v: StartValues, t: f64, k: u8) -> Res<Vec<f64>> {
        let s = sys.clone();
        let (a, b) = self
            .eng
            .par("project", move |ctx| s.projection_system(ctx, i, &v, t, k))?;
        let a = a.to_pxf(&self.eng.alloc, Unit::ONE).map_err(asm_err)?;
        let b = self.eng.vector(&b, Unit::ONE)?;
        let (x, _) = self
            .eng
            .linalg_solve(&self.host, None, "default", &Arc::new(a), b, None)?;
        fem_assembly::vector_from_pxf(&x).map_err(asm_err)
    }

    /// Initial values that contradict the boundary values are an error
    /// (D-036).
    fn check_initial(&self, sys: &Arc<System>, t0: f64) -> Res<()> {
        let mut given = Vec::new();
        for (i, f) in sys.fields.iter().enumerate() {
            let v = self.initial_data(sys, &f.def, 0)?.map(|v| v.0);
            let dofs = match &v {
                Some(StartValues::File(d)) => {
                    let (s, d) = (sys.clone(), d.clone());
                    let at = move |ctx: &_| Ok(d.at_dofs(ctx, &s.fields[i].space));
                    self.eng.par("initial", at)?
                }
                _ => None,
            };
            given.push((v, dofs));
        }
        let at = |f: usize, dof: usize, x: &[f64; 3]| match &given[f] {
            (Some(StartValues::Values(v)), _) => Some(v[dof % v.len()].at(x, t0)),
            (_, dofs) => dofs.as_ref().map(|v| v[dof]),
        };
        // What a difference is measured with: the largest value there is.
        let x = sys.mesh.points().to_vec::<f64>().map_err(pxf_err)?;
        let mut x: Vec<[f64; 3]> = x.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
        // One inside too, for a mesh with all its points on the boundary.
        let n = x.len().max(1) as f64;
        x.push([0, 1, 2].map(|k| x.iter().map(|p| p[k]).sum::<f64>() / n));
        let size = |f: usize| match &given[f] {
            (Some(StartValues::Values(v)), _) => {
                let at = |x: &[f64; 3]| v.iter().map(|v| v.at(x, t0).abs()).fold(0.0, f64::max);
                x.iter().map(at).fold(0.0, f64::max)
            }
            (_, dofs) => dofs.iter().flatten().fold(0.0, |m: f64, v| m.max(v.abs())),
        };
        match sys.conditions.mismatch(&at, &size, t0)? {
            None => Ok(()),
            Some((i, x, a, b)) => Err(ErrorObject::new(
                codes::PLAN_INITIAL_CONDITIONS,
                format!(
                    "the initial value {} of {} does not match the boundary value {} at {x:?}, t = {}",
                    number(a),
                    sys.fields[i].def.name,
                    number(b),
                    number(t0)
                ),
            )
            .with_stage("solve")),
        }
    }

    // ------------------------------------------------------------ stationary

    /// The start of a stationary solve.
    pub(super) fn guess(&mut self) -> Res<Flow> {
        let sys = self.eng.system()?;
        let start = self.problem.doc.time.as_ref().and_then(|x| x.start.clone());
        // Its unit was checked by the plan.
        let t = start.and_then(|q| self.ucx.time(&q, "time.start", &mut Diags::default()));
        self.t = t.map_or(0.0, |x| x.0);
        self.u = match self.moved_state(&sys, self.t)? {
            Some(u) => {
                // What Newton's tolerance counts from.
                if !sys.forms.linear {
                    self.adapting.plain = Some(self.initial_state(&sys, 0, self.t, false)?);
                }
                u
            }
            None => self.initial_state(&sys, 0, self.t, false)?,
        };
        self.start_points(&sys, self.t)?;
        Ok(Flow::Next)
    }

    pub(super) fn commit_solution(&mut self) -> Res<Flow> {
        self.compare_kernels(&self.u.clone(), self.t)?;
        self.commit_points(&self.u, self.t)?;
        self.due.push(Due::now(self.u.clone(), self.t, 0));
        self.last = Some((std::mem::take(&mut self.u), self.t));
        Ok(Flow::Next)
    }

    /// Newton on the whole form at the current time.
    pub(super) fn begin_newton(&mut self) -> Res<()> {
        let u = std::mem::take(&mut self.u);
        let set = self.eng.newton_settings();
        let sys = self.eng.system()?;
        self.eng.time_operators(&self.host, &sys, self.t)?;
        let mut n = Newton::new(sys.clone(), &u, self.t, set)?;
        // From a moved solution: as exact as from the usual start.
        if let Some(plain) = self.adapting.plain.take() {
            let first = Newton::new(sys, &plain, self.t, set)?.residual();
            n.from = self.eng.par("first residual", first)?.norm;
        }
        // A load step may start at its solution, such as one that holds the
        // load: what is left then is round-off (D-152).
        n.from = n.from.max(self.loads.first);
        self.newton = Some(n);
        Ok(())
    }

    fn newton(&mut self) -> Res<&mut Newton> {
        let none = || ErrorObject::new(codes::PLAN_PROBLEM, "no Newton iteration is running");
        self.newton.as_mut().ok_or_else(none)
    }

    pub(super) fn residual(&mut self) -> Res<Work<Run>> {
        let linear = self.eng.system()?.forms.linear;
        if linear {
            // There is no loop around it that would begin it.
            self.begin_newton()?;
        }
        let job = self.newton()?.residual();
        Ok(Work::pool(job, move |r: &mut Run, v| {
            let t = r.t;
            let host = r.host.clone();
            let n = r.newton()?;
            if linear {
                n.take(v);
                return Ok(Flow::Next);
            }
            match n.check(v) {
                Ok(NewtonStep::Converged) => {
                    n.round_off().into_iter().for_each(|w| host.warn(w));
                    return Ok(Flow::EndLoop);
                }
                Ok(NewtonStep::GoesOn) => return Ok(Flow::Next),
                Ok(NewtonStep::GivesUp) => {}
                Err(e) => {
                    r.end_newton();
                    return Err(e);
                }
            }
            let e = n.gave_up(t);
            r.end_newton();
            Err(e)
        }))
    }

    pub(super) fn jacobian(&mut self) -> Res<Work<Run>> {
        let alloc = self.eng.alloc.clone();
        let n = self.newton()?;
        if !n.wants_jacobian() {
            return Ok(Work::here(|_| Ok(Flow::Next)));
        }
        Ok(Work::pool(n.jacobian(&alloc), |r: &mut Run, a| {
            r.newton()?.set_jacobian(a);
            Ok(Flow::Next)
        }))
    }

    pub(super) fn newton_update(&mut self, u: &SlotUse) -> Res<Flow> {
        let slot = u.slot.strip_prefix("linalg.").unwrap_or(&u.slot);
        let (eng, host) = (self.eng.clone(), self.host.clone());
        self.newton()?.update(&eng, &host, None, slot)?;
        if self.eng.system()?.forms.linear {
            self.end_linear();
        }
        Ok(Flow::Next)
    }

    /// The one solve of a linear problem gave the solution (D-152).
    fn end_linear(&mut self) {
        let Some(n) = self.newton.take() else {
            return;
        };
        let solves = self.stats.get("linear_solves").and_then(Value::as_u64);
        let solves = solves.unwrap_or(0) + 1;
        self.stats.insert("linear_solves", json!(solves));
        // For `[expect] newton_iterations`: Newton would need one too.
        self.stats.insert("newton_iterations", json!(1));
        self.u = Arc::unwrap_or_clone(n.u);
    }

    /// The iterate is the solution; notes how it went.
    pub(super) fn end_newton(&mut self) {
        let Some(n) = self.newton.take() else {
            return;
        };
        let most = self.stats.get("newton_iterations").and_then(Value::as_u64);
        let most = most.unwrap_or(0).max(u64::from(n.iterations()));
        self.stats.insert("newton_iterations", json!(most));
        self.stats.insert("newton_residuals", json!(n.norms));
        // One entry per load step, a failed one included.
        let mut one = json!({"residuals": n.norms});
        let mut at = String::new();
        if self.expect.study.is_some() {
            one["level"] = json!(self.level + 1);
        }
        if self.loads.k > 0 {
            (one["step"], one["t"]) = (json!(self.loads.k), json!(self.t));
            at = format!(" of load step {} (t = {})", self.loads.k, number(self.t));
        }
        let all = self.stats.entry("newton").or_insert_with(|| json!([]));
        if let Some(l) = all.as_array_mut() {
            l.push(one);
        }
        let norms = crate::engine::history(&n.norms);
        tracing::info!(target: "solve", "residuals{at}: {norms}");
        if self.forms.stepped() && n.first().is_finite() {
            self.loads.first = self.loads.first.max(n.first());
        }
        if n.halvings > 0 {
            let all = self.stats.get("newton_halvings").and_then(Value::as_u64);
            let all = all.unwrap_or(0) + u64::from(n.halvings);
            self.stats.insert("newton_halvings", json!(all));
        }
        self.u = Arc::unwrap_or_clone(n.u);
    }

    // ------------------------------------------------------------ load steps

    /// A problem without time derivatives but with `[time]` end and dt0:
    /// solved at each time, starting from the last solution.
    pub(super) fn load_start(&mut self) -> Res<Flow> {
        let sys = self.eng.system()?;
        let times = self.times.clone().expect("stepped");
        self.t = times.start;
        self.u = self.initial_state(&sys, 0, self.t, false)?;
        self.start_points(&sys, self.t)?;
        self.eng.remember(&sys, &self.u, self.t, 0)?;
        self.due.push(Due::now(self.u.clone(), self.t, 0));
        let n = ((times.end - times.start) / times.dt0 - 1e-9).ceil();
        self.loads = Loads {
            k: 0,
            n: n.max(1.0) as u64,
            next_out: 1,
            first: 0.0,
        };
        Ok(Flow::Next)
    }

    pub(super) fn more_loads(&mut self) -> Flow {
        if self.loads.k == self.loads.n {
            let end = self.times.as_ref().map_or(self.t, |t| t.end);
            self.last = Some((std::mem::take(&mut self.u), end));
            return Flow::EndLoop;
        }
        match self.cancelled() {
            0 => Flow::Next,
            _ => Flow::Stop(Status::Interrupted),
        }
    }

    pub(super) fn next_load(&mut self) -> Res<Flow> {
        let times = self.times.as_ref().expect("stepped");
        let l = &mut self.loads;
        l.k += 1;
        let t = match l.k == l.n {
            true => times.end,
            false => times.start + l.k as f64 * times.dt0,
        };
        self.host.set_step(Some(TimeStep {
            t: self.t,
            dt: t - self.t,
            step: l.k - 1,
        }));
        self.t = t;
        Ok(Flow::Next)
    }

    pub(super) fn commit_load(&mut self) -> Res<Flow> {
        self.written.clear();
        self.compare_kernels(&self.u.clone(), self.t)?;
        self.commit_points(&self.u, self.t)?;
        let times = self.times.as_ref().expect("stepped");
        let (k, t) = (self.loads.k, self.t);
        self.steps = k;
        self.eng.remember(&*self.eng.system()?, &self.u, t, k)?;
        // An output time between two steps is written at the later one.
        let due = times.outputs[self.loads.next_out..]
            .iter()
            .take_while(|&&o| o <= t + 1e-9 * times.dt0)
            .count();
        self.loads.next_out += due;
        if due > 0 || times.every_steps.is_some_and(|e| k % e == 0) {
            self.due.push(Due::now(self.u.clone(), t, k));
        }
        Ok(Flow::Next)
    }

    // ------------------------------------------------------------ eigenvalues

    /// `K` and `M` of `K phi = lambda M phi` on the free dofs (D-117).
    pub(super) fn eigen_matrices(&mut self) -> Res<Work<Run>> {
        let sys = self.eng.system()?;
        let cons = sys.constraints(0.0, 0)?;
        if cons
            .rhs
            .as_ref()
            .is_some_and(|r| r.iter().any(|v| *v != 0.0))
        {
            return Err(ErrorObject::new(
                codes::PLAN_PROBLEM,
                "the boundary values of an eigenvalue problem must be 0",
            )
            .with_stage("solve"));
        }
        let alloc = self.eng.alloc.clone();
        Ok(Work::pool(
            move |ctx| {
                let reduced = |order: f64| {
                    let name = sys.forms.op_name(order);
                    let a = sys.matrix(ctx, &[(1.0, sys.named(&name)?)], At::time(0.0))?;
                    let cons = sys.constraints(0.0, 0)?;
                    fem_assembly::reduced_system(&a, None, &cons).map_err(asm_err)
                };
                let object = |a: &fem_assembly::CsrMatrix, unit| {
                    let a = a.to_pxf(&alloc, unit);
                    a.map(Arc::new).map_err(asm_err)
                };
                let atoms = &sys.forms.eqs[0].time.atoms;
                let (mass, stiffness) = (atoms[0].form.unit, atoms[1].form.unit);
                let (k, m) = (reduced(0.0)?, reduced(sys.forms.max_order)?);
                let pair = (object(&k.kff, stiffness)?, object(&m.kff, mass)?);
                Ok((pair, k.free))
            },
            |r: &mut Run, ((k, m), free)| {
                r.matrices = Some((k, m, free));
                Ok(Flow::Next)
            },
        ))
    }

    /// The modes; `[eigen]` was checked at plan time.
    pub(super) fn eigen(&mut self, u: &SlotUse) -> Res<Flow> {
        let bad = |m: &str| ErrorObject::new(codes::PLAN_PROBLEM, m).with_stage("solve");
        let (k, m, free) = self.matrices.take().ok_or_else(|| bad("no matrices"))?;
        let table = self.problem.doc.eigen.clone().expect("an [eigen] table");
        let mut params = serde_json::Map::new();
        params.insert("nev".into(), json!(table.nev.map_or(6, |n| n.get())));
        let which = table.which.map_or("smallest".into(), |w| w.to_string());
        params.insert("which".into(), json!(which));
        if let Some(q) = &table.target {
            let (t, _) = self.ucx.quantity(q).map_err(|e| bad(&e))?;
            params.insert("target".into(), json!(t));
        }
        let slot = u.slot.strip_prefix("linalg.").unwrap_or(&u.slot);
        let (r, report) = self
            .eng
            .linalg_eigen(&self.host, None, slot, k, Some(m), &params)?;
        self.stats.insert("eigen", report);
        self.modes = Some((r, free));
        Ok(Flow::Next)
    }

    /// Mode `k` is output `k`, with its eigenvalue in place of the time.
    pub(super) fn commit_modes(&mut self) -> Res<Flow> {
        let sys = self.eng.system()?;
        let none = || ErrorObject::new(codes::PLAN_PROBLEM, "no eigenvectors");
        let (r, free) = self.modes.take().ok_or_else(none)?;
        let values: Vec<[f64; 2]> = r
            .array("values")
            .and_then(|a| a.to_vec())
            .map_err(pxf_err)?;
        let vectors: Vec<[f64; 2]> = match r.get("vectors") {
            Some(a) => a.to_vec().map_err(pxf_err)?,
            None => vec![],
        };
        let nev = values.len();
        if nev == 0 || vectors.len() != nev * free.len() {
            return Err(ErrorObject::new(
                codes::HOST_PORT_TYPE,
                "linalg.eigen returned no eigenvectors",
            ));
        }
        self.eigenvalues = values.iter().map(|v| v[0]).collect();
        self.stats.insert("eigenvalues", json!(self.eigenvalues));
        let atoms = &sys.forms.eqs[0].time.atoms;
        // `K phi = lambda M phi`: one over a time squared, when the
        // equation is one of motion.
        if let Ok(u) = atoms[1].form.unit.div(atoms[0].form.unit) {
            self.stats.insert("eigenvalue_unit", json!(u.canonical()));
            let mut per_time = fem_units::Dim::NONE;
            per_time.0[fem_units::Dim::T] = -2;
            if u.dim == per_time && self.eigenvalues.iter().all(|v| *v >= 0.0) {
                let hz = |v: &f64| u.scale.apply(*v).sqrt() / std::f64::consts::TAU;
                let all: Vec<f64> = self.eigenvalues.iter().map(hz).collect();
                self.stats.insert("frequencies_hz", json!(all));
            }
        }
        for j in 0..nev {
            let mut u = vec![0.0; sys.n()];
            for (i, &d) in free.iter().enumerate() {
                u[d as usize] = vectors[i * nev + j][0];
            }
            let u = sys.apply_constraints(&u, 0.0, 0, false)?;
            if j == 0 {
                self.last = Some((u.clone(), values[0][0]));
            }
            self.due.push(Due::now(u, values[j][0], j as u64));
        }
        Ok(Flow::Next)
    }

    // ------------------------------------------------------------ time loop

    /// `u'^T M u' / 2 + u^T K u / 2` (`u^T M u / 2` for first order).
    fn energy(&self, sys: &Arc<System>, states: &[Vec<f64>]) -> Res<f64> {
        let part = |name: String, x: &[f64]| -> Res<f64> {
            if !sys.named.contains_key(&name) {
                return Ok(0.0);
            }
            let (s, v) = (sys.clone(), x.to_vec());
            let y = self.eng.par("energy", move |ctx| {
                s.named_action(ctx, &[(1.0, &name)], &v, 0.0)
            })?;
            Ok(0.5 * x.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>())
        };
        let mass = sys.forms.op_name(sys.forms.max_order);
        match states {
            [u, v, ..] => Ok(part(mass, v)? + part(sys.forms.op_name(0.0), u)?),
            _ => part(mass, &states[0]),
        }
    }

    /// The next level of a study in time steps: half the last one's.
    pub(super) fn halve_dt(&mut self) -> Res<Flow> {
        if let Some(t) = &mut self.times {
            t.dt0 = self.first_dt / (1u64 << self.level) as f64;
        }
        Ok(Flow::Next)
    }

    /// The initial data, as the start of the loop.
    pub(super) fn initial(&mut self) -> Res<Flow> {
        let sys = self.eng.system()?;
        let times = self.times.clone().expect("transient");
        let t = times.start;
        self.check_initial(&sys, t)?;
        let states = (0..sys.forms.states())
            .map(|k| self.initial_state(&sys, k, t, true))
            .collect::<Res<Vec<_>>>()?;
        self.start_points(&sys, t)?;
        self.eng.remember(&sys, &states[0], t, 0)?;
        self.due.push(Due::now(states[0].clone(), t, 0));
        self.start_loop(Start {
            states,
            t,
            dt: times.dt0,
            next_out: 1,
            energy: None,
        })
    }

    pub(super) fn start_loop(&mut self, s: Start) -> Res<Flow> {
        self.forget_past();
        let sys = self.eng.system()?;
        let times = self.times.as_ref().expect("transient");
        self.host.set_step(Some(TimeStep {
            t: s.t,
            dt: s.dt,
            step: self.steps,
        }));
        let (count, bytes) = (s.states.len(), sys.n() * 8);
        let state = self.eng.with_store_ctx("state", move |st, ctx| {
            StateSet::new(st, ctx, count, bytes, &Owner::Kernel("state")).map_err(store_err)
        })?;
        for (slot, u) in state.committed().iter().zip(&s.states) {
            Engine::write_slot(slot, u)?;
        }
        let energy = match self.expect.measures(&Quantity::EnergyDrift) {
            true => Some(match s.energy {
                Some(e) => e,
                None => (self.energy(&sys, &s.states)?, 0.0),
            }),
            false => None,
        };
        if let Some((e0, drift)) = energy {
            if e0 == 0.0 {
                let m = "[expect] energy.drift: the energy at the start is 0, and the drift is the change over it";
                let e = ErrorObject::new(codes::PLAN_BAD_VALUE, m).with_stage("solve");
                return Err(e.with_hint("energy.drift is for a body that moves freely from [initial] values, without load or damping; for others compare something else, such as max(u)"));
            }
            self.stats.insert("energy_drift", json!(drift));
        }
        self.time = Some(TimeLoop {
            state,
            t: s.t,
            dt: s.dt,
            next_out: s.next_out,
            last_checkpoint: (s.t, self.steps),
            checkpoints: vec![],
            tol: time_tolerance(times.start, times.end),
            rejects: 0,
            integrator: None,
            step: None,
            stopped: false,
            rejected: 0,
            sizes: None,
            method: None,
            energy,
            began: (s.t, self.steps),
            swing: (0.0, 0.0),
            trend: watch::Trend::default(),
            past: VecDeque::new(),
        });
        self.keep_past()?;
        self.track_swing(&sys)?;
        Ok(Flow::Next)
    }

    pub(super) fn init_integrator(&mut self, m: &SlotUse) -> Res<Flow> {
        let sys = self.eng.system()?;
        let l = self.time.as_ref().ok_or_else(no_loop)?;
        let times = self.times.as_ref().expect("transient");
        let (end, dt0) = (times.end, times.dt0);
        let params = Value::Object(m.params.clone());
        let id = self.host.start(&m.module_ref, &m.slot, params)?;
        let mut init = CallSpec::run("init")
            .param("t0", json!(l.t))
            .param("t_end", json!(end))
            .param("dt0", json!(dt0))
            .input("system", self.time_system(&sys)?);
        init.stage = Some(fem_ids::StageId::new("solve"));
        let out = self.host.call(id, init)?;
        let l = self.time.as_mut().ok_or_else(no_loop)?;
        l.integrator = Some(id);
        l.method = out.result["method"].as_str().map(str::to_string);
        Ok(Flow::Next)
    }

    /// The steps so far, for the report.
    fn note_steps(&mut self) -> Res<()> {
        let unit = self.times.as_ref().expect("transient").unit;
        let l = self.time.as_ref().ok_or_else(no_loop)?;
        let mut now =
            json!({"rejected": l.rejected, "steps": self.steps.saturating_sub(l.began.1)});
        if !unit.is_dimensionless() {
            now["unit"] = json!(unit.canonical());
        }
        if let Some((least, most)) = l.sizes {
            (now["dt_min"], now["dt_max"]) = (json!(least), json!(most));
        }
        if let Some(m) = &l.method {
            now["method"] = json!(m);
        }
        self.stats.insert("time", now);
        Ok(())
    }

    /// Before a step: the end time, the integrator's own stop, Ctrl-C.
    pub(super) fn more_steps(&mut self) -> Res<Flow> {
        let l = self.time.as_ref().ok_or_else(no_loop)?;
        let end = self.times.as_ref().expect("transient").end;
        if l.stopped || l.t >= end - l.tol {
            self.coarse_dt()?;
            self.steady_end()?;
            return Ok(Flow::EndLoop);
        }
        match self.cancelled() {
            0 => return Ok(Flow::Next),
            1 => self.checkpoint()?,
            _ => {}
        }
        Ok(Flow::Stop(Status::Interrupted))
    }

    /// One call of the integrator; the kernel never changes dt (D-103).
    pub(super) fn step(&mut self, m: &SlotUse) -> Res<Flow> {
        let unit = self.eng.system()?.forms.state_unit();
        let l = self.time.as_ref().ok_or_else(no_loop)?;
        let times = self.times.as_ref().expect("transient");
        let t_next_output = times.outputs.get(l.next_out).copied().unwrap_or(times.end);
        let mut states = Vec::new();
        for (k, slot) in l.state.committed().iter().enumerate() {
            let v = self.eng.vector(&Engine::read_slot(slot)?, unit)?;
            states.push((list_item("state", k), v));
        }
        let (t, dt, end) = (l.t, l.dt, times.end);
        let spec = || CallSpec {
            inputs: states.clone(),
            stage: Some(fem_ids::StageId::new("solve")),
            ..CallSpec::run("step")
                .param("t", json!(t))
                .param("dt", json!(dt))
                .param("t_next_output", json!(t_next_output))
                .param("t_end", json!(end))
        };
        let id = l
            .integrator
            .ok_or_else(|| blame(ErrorObject::new(codes::PLAN_PROBLEM, "not initialized"), m))?;
        self.host.set_step(Some(TimeStep {
            t,
            dt,
            step: self.steps,
        }));
        let stage = self.eng.store().begin_step().map_err(store_err)?;
        let out = self.host.call(id, spec());
        let out = out.and_then(|o| self.finite_step(&o, m, t).map(|()| o));
        match out {
            Ok(out) => {
                self.time.as_mut().ok_or_else(no_loop)?.step = Some((stage, out));
                Ok(Flow::Next)
            }
            Err(e) => {
                self.discard(stage);
                if self.problem.settings.retry_smaller_dt && may_retry(&e) {
                    let retry = self.retry_step(m, &e);
                    if retry.is_ok() {
                        return retry;
                    }
                    let _ = self.checkpoint();
                    return retry;
                }
                let _ = self.checkpoint();
                Err(self.first_nonfinite(id, spec(), e))
            }
        }
    }

    /// `on_numerical = "retry_smaller_dt"`: the step counts as rejected and
    /// half of its dt is tried next.
    fn retry_step(&mut self, m: &SlotUse, why: &ErrorObject) -> Res<Flow> {
        let max = self.times.as_ref().expect("transient").max_rejects;
        let l = self.time.as_mut().ok_or_else(no_loop)?;
        l.rejects += 1;
        let (n, t, dt) = (l.rejects, l.t, l.dt);
        if n > max {
            let e = format!(
                "{n} steps in a row failed at t = {}, the last one with dt = {} ([time] max_rejects = {max}); the last failure was {}: {}",
                number(t),
                number(dt),
                why.code.as_str(),
                why.message
            );
            let mut e = blame(ErrorObject::new(codes::STEP_REJECTED_TOO_OFTEN, e), m);
            e.cause = Some(Box::new(why.clone()));
            return Err(e);
        }
        l.dt = 0.5 * dt;
        l.rejected += 1;
        tracing::warn!(
            target: "step", t, dt, code = why.code.as_str(),
            "the step failed ({}); trying again with half of dt", why.message
        );
        let tried = self.stats.get("retried_steps").and_then(Value::as_u64);
        self.stats
            .insert("retried_steps", json!(tried.unwrap_or(0) + 1));
        self.note_steps()?;
        Ok(Flow::EndIteration)
    }

    pub(super) fn discard(&self, stage: StepStage) {
        stage.discard(&mut self.eng.store());
        self.eng.take_emitted();
    }

    /// Accepts or rejects the step, as the integrator says (D-099).
    pub(super) fn commit_step(&mut self) -> Res<Flow> {
        self.written.clear();
        let m = self.pipe.integrator.clone().expect("checked");
        let l = self.time.as_mut().ok_or_else(no_loop)?;
        let (stage, out) = l.step.take().ok_or_else(no_loop)?;
        let r = out.result.get("result").unwrap_or(&out.result);
        let checked = check_result(r, l.dt, l.tol);
        let (taken, dt_next) = match checked {
            Ok(x) => x,
            Err(why) => {
                self.discard(stage);
                let e = format!("{} {why}", m.record.label());
                return Err(blame(ErrorObject::new(codes::STEP_BAD_STATUS, e), &m));
            }
        };
        let mut flow = Flow::Next;
        match r["status"].as_str().unwrap_or_default() {
            "accepted" => {
                self.accept(&m, stage, &out, taken)?;
                self.time.as_mut().ok_or_else(no_loop)?.dt = dt_next;
            }
            "stop" => {
                match taken > 0.0 {
                    true => self.accept(&m, stage, &out, taken)?,
                    // It ends at the state it was given.
                    false => self.discard(stage),
                }
                self.stop_here(&m, r)?;
            }
            "rejected" => {
                let max = self.times.as_ref().expect("transient").max_rejects;
                l.rejects += 1;
                l.rejected += 1;
                l.dt = dt_next;
                let (n, t) = (l.rejects, l.t);
                self.discard(stage);
                if n > max {
                    return Err(blame(
                        ErrorObject::new(
                            codes::STEP_REJECTED_TOO_OFTEN,
                            format!(
                                "{} rejected {n} steps in a row at t = {} ([time] max_rejects = {max})",
                                m.record.label(),
                                number(t),
                            ),
                        ),
                        &m,
                    ));
                }
                flow = Flow::EndIteration;
            }
            other => {
                let e = format!(
                    "{} returned status \"{other}\"; expected accepted, rejected or stop",
                    m.record.label()
                );
                self.discard(stage);
                return Err(blame(ErrorObject::new(codes::STEP_BAD_STATUS, e), &m));
            }
        }
        self.note_steps()?;
        Ok(flow)
    }

    /// The integrator ends the run: its last state is an output, and the
    /// report says who stopped the run, when and why.
    fn stop_here(&mut self, m: &SlotUse, r: &Value) -> Res<()> {
        let end = self.times.as_ref().expect("transient").end;
        let l = self.time.as_mut().ok_or_else(no_loop)?;
        l.stopped = true;
        let (t, tol) = (l.t, l.tol);
        let here = |at: f64| (at - t).abs() <= tol;
        let kept = self.kept.iter().any(|k| k.field.is_some() && here(k.t));
        if !kept && !self.due.iter().any(|d| here(d.time())) {
            let u = Engine::read_slot(&l.state.committed()[0])?;
            self.due.push(Due::now(u, t, self.steps));
        }
        let mut stopped = json!({"by": m.record.id.as_str(), "t": t, "end": end});
        if let Some(why) = r["reason"].as_str() {
            stopped["reason"] = json!(why);
        }
        self.stats.insert("stopped", stopped);
        Ok(())
    }

    /// The new state becomes the committed one, and the outputs the step
    /// reached are due.
    fn accept(&mut self, m: &SlotUse, stage: StepStage, out: &CallOutput, taken: f64) -> Res<()> {
        let sys = self.eng.system()?;
        let l = self.time.as_mut().ok_or_else(no_loop)?;
        let end = self.times.as_ref().expect("transient").end;
        let t = l.t;
        let t_new = t + taken;
        let take = |l: &TimeLoop| {
            if t_new > end + l.tol {
                return Err(ErrorObject::new(
                    codes::STEP_PAST_END,
                    format!(
                        "{} stepped to t = {}, past t_end = {}",
                        m.record.label(),
                        number(t_new),
                        number(end)
                    ),
                ));
            }
            for (k, slot) in l.state.scratch().iter().enumerate() {
                let port = list_item("state_new", k);
                let o = out.output(&port).ok_or_else(|| {
                    ErrorObject::new(codes::HOST_PORT_TYPE, format!("step returned no {port}"))
                })?;
                let v = fem_assembly::vector_from_pxf(o).map_err(asm_err)?;
                if v.len() != sys.n() {
                    return Err(ErrorObject::new(
                        codes::HOST_PORT_TYPE,
                        format!("{port} has {} values for {} dofs", v.len(), sys.n()),
                    ));
                }
                Engine::write_slot(slot, &v)?;
            }
            Ok(())
        };
        let u = take(l).and_then(|()| Engine::read_slot(&l.state.scratch()[0]));
        let u = match u {
            Ok(u) => u,
            Err(e) => {
                self.discard(stage);
                return Err(blame(e, m));
            }
        };
        let old = Engine::read_slot(&l.state.committed()[0])?;
        let sound = self.steady(m, &old, &u, t_new, taken);
        let sound = sound.and_then(|()| self.compare_kernels(&u, t_new));
        if let Err(e) = sound.and_then(|()| self.write_points(&sys, &u, t_new)) {
            self.discard(stage);
            return Err(e);
        }
        self.eng.with_store_ctx("commit", move |st, ctx| {
            stage.commit(st, ctx).map_err(store_err)
        })?;
        self.see_points(&sys)?;
        let l = self.time.as_mut().ok_or_else(no_loop)?;
        l.state.swap();
        l.rejects = 0;
        l.t = t_new;
        let (least, most) = l.sizes.unwrap_or((taken, taken));
        l.sizes = Some((least.min(taken), most.max(taken)));
        self.steps += 1;
        self.eng.remember(&sys, &u, t_new, self.steps)?;
        self.keep_past()?;
        self.eng.store().end_iteration();
        self.track_energy(&sys)?;
        self.track_swing(&sys)?;
        self.outputs_reached(m, t)
    }

    fn track_energy(&mut self, sys: &Arc<System>) -> Res<()> {
        let l = self.time.as_ref().ok_or_else(no_loop)?;
        let Some((e0, most)) = l.energy else {
            return Ok(());
        };
        let slots = l.state.committed().iter();
        let now = slots.map(Engine::read_slot).collect::<Res<Vec<_>>>()?;
        let drift = most.max(((self.energy(sys, &now)? - e0) / e0).abs());
        self.stats.insert("energy_drift", json!(drift));
        self.time.as_mut().ok_or_else(no_loop)?.energy = Some((e0, drift));
        Ok(())
    }

    /// How fast the body swings, by Rayleigh's quotient `u^T K u / u^T M u`
    /// of the displacements themselves: with its largest displacement a
    /// body is near the shape of the slowest mode in its motion. (The
    /// quotient of the velocities counts the fast modes that a sudden load
    /// starts.) A few products with stored matrices; not in every step.
    fn track_swing(&mut self, sys: &Arc<System>) -> Res<()> {
        let k = self.steps;
        let (mass, stiff) = (sys.forms.op_name(2.0), sys.forms.op_name(0.0));
        let known = sys.named.contains_key(&mass) && sys.named.contains_key(&stiff);
        if sys.forms.max_order != 2.0 || !known || (k > 16 && k % 32 != 0) {
            return Ok(());
        }
        let l = self.time.as_ref().ok_or_else(no_loop)?;
        let u = Engine::read_slot(&l.state.committed()[0])?;
        let s = sys.clone();
        let (m, a) = self.eng.par("swing", move |ctx| {
            let by = |name: &str| -> Res<f64> {
                let y = s.named_action(ctx, &[(1.0, name)], &u, 0.0)?;
                Ok(u.iter().zip(&y).map(|(a, b)| a * b).sum())
            };
            Ok((by(&mass)?, by(&stiff)?))
        })?;
        let l = self.time.as_mut().ok_or_else(no_loop)?;
        if m > l.swing.0 && a.is_finite() {
            l.swing = (m, a / m);
        }
        Ok(())
    }

    /// Warns when the steps were too few for the motion there was.
    fn coarse_dt(&mut self) -> Res<()> {
        let l = self.time.as_ref().ok_or_else(no_loop)?;
        let ((t0, before), (_, w2)) = (l.began, l.swing);
        let steps = self.steps.saturating_sub(before);
        if w2 <= 0.0 || steps == 0 {
            return Ok(());
        }
        let period = std::f64::consts::TAU / w2.sqrt();
        let dt = (l.t - t0) / steps as f64;
        if period >= STEPS_PER_PERIOD * dt {
            return Ok(());
        }
        let unit = self.times.as_ref().expect("transient").unit;
        let unit = match unit.is_dimensionless() {
            true => String::new(),
            false => format!(" {}", unit.canonical()),
        };
        let m = format!(
            "the motion has a period of about {period:.2e}{unit}, and the steps of {dt:.2e}{unit} are {:.1} to a period; with fewer than {STEPS_PER_PERIOD} it comes out too slow, and damped by some integrators",
            period / dt
        );
        let w = ErrorObject::new(warnings::TIME_COARSE_DT, m).with_stage("solve");
        self.host.warn(w.with_hint(format!(
            "take [time] dt0 = {:.1e}{unit} or less; the period is an estimate from the largest displacement",
            period / (2.0 * STEPS_PER_PERIOD)
        )));
        Ok(())
    }

    /// Outputs after `t`, up to the end of the step (D-103).
    fn outputs_reached(&mut self, m: &SlotUse, t: f64) -> Res<()> {
        let exact = m.exact_output();
        let times = self.times.as_ref().expect("transient");
        let l = self.time.as_mut().ok_or_else(no_loop)?;
        let (t_new, tol) = (l.t, l.tol);
        // The hook gives those without values. A state of another time than
        // the one asked for comes with its own time and step (D-103).
        let mut out: Vec<(f64, Option<Due>)> = Vec::new();
        while let Some(&o) = times.outputs.get(l.next_out) {
            if o > t_new + tol {
                break;
            }
            let new = Engine::read_slot(&l.state.committed()[0])?;
            let due = if (o - t_new).abs() <= tol {
                Some(Due::now(new, o, self.steps))
            } else if exact {
                return Err(blame(
                    ErrorObject::new(
                        codes::STEP_OUTPUT_TIME_MISSED,
                        format!(
                            "{} declares output = \"exact\" but stepped from {} to {} over output time {}",
                            m.record.label(),
                            number(t),
                            number(t_new),
                            number(o)
                        ),
                    ),
                    m,
                ));
            } else {
                if times.interpolate {
                    None
                } else {
                    // After the swap the scratch slots hold the old state.
                    let old = Engine::read_slot(&l.state.scratch()[0])?;
                    let (u, ts, step) = match o - t < t_new - o {
                        true => (old, t, self.steps - 1),
                        false => (new, t_new, self.steps),
                    };
                    self.host.warn(ErrorObject::new(
                        warnings::OUTPUT_SNAPPED,
                        format!(
                            "output at t = {} written from the step at t = {}; off_grid = \"nearest_step\" takes the nearest step",
                            number(o),
                            number(ts)
                        ),
                    ));
                    Some(Due::now(u, ts, step).asked(o))
                }
            };
            out.push((o, due));
            l.next_out += 1;
        }
        // `every_steps` has nothing to add to a step that is there.
        let mut there = false;
        for (o, due) in out {
            let due = match due {
                Some(due) => due,
                None => Due::now(self.interpolated(o)?, o, self.steps),
            };
            there |= (due.time() - t_new).abs() <= tol;
            self.due.push(due);
        }
        let (times, l) = (self.times.as_ref(), self.time.as_ref());
        let (times, l) = (times.expect("transient"), l.ok_or_else(no_loop)?);
        if !there && times.every_steps.is_some_and(|n| self.steps % n == 0) {
            let u = Engine::read_slot(&l.state.committed()[0])?;
            self.due.push(Due::now(u, t_new, self.steps));
        }
        Ok(())
    }

    /// Adds the committed state to the ring for `output.interpolate` and
    /// lets go of the oldest one.
    fn keep_past(&mut self) -> Res<()> {
        let Some(states) = self.pipe.interpolate.as_ref().map(|h| h.states) else {
            return Ok(());
        };
        let unit = self.eng.system()?.forms.state_unit();
        let l = self.time.as_mut().ok_or_else(no_loop)?;
        let keep = |slot| -> Res<ObjectId> {
            let v = self.eng.vector(&Engine::read_slot(slot)?, unit)?;
            self.eng.keep(v, Owner::Kernel("output.interpolate"))
        };
        let parts = l.state.committed().iter().take(PAST.len()).map(keep);
        let parts = parts.collect::<Res<_>>()?;
        l.past.push_front(Past { t: l.t, parts });
        let gone = l.past.split_off(states.min(l.past.len()));
        self.drop_past(gone);
        Ok(())
    }

    /// Empties the ring: the states are of another mesh, or not needed.
    fn forget_past(&mut self) {
        let all = self.time.as_mut().map(|l| std::mem::take(&mut l.past));
        self.drop_past(all.unwrap_or_default());
    }

    fn drop_past(&self, all: VecDeque<Past>) {
        let mut st = self.eng.store();
        for id in all.iter().flat_map(|p| &p.parts) {
            let _ = st.drop_ref(*id);
        }
    }

    /// The solution at `t` between the last two steps, from the module that
    /// answers `output.interpolate` (D-145). When it fails, the fallback of
    /// its slot is asked.
    fn interpolated(&mut self, t: f64) -> Res<Vec<f64>> {
        let hook = self.pipe.interpolate.clone();
        let hook = hook.ok_or_else(|| {
            let m = "an output between two steps, and no module for output.interpolate";
            ErrorObject::new(codes::PLAN_HOOK_MISSING, m)
        })?;
        let l = self.time.as_ref().ok_or_else(no_loop)?;
        let id = match (hook.own_slot(), l.integrator) {
            (false, Some(id)) => id,
            _ => self.slot_instance(&hook.slot)?,
        };
        match self.interpolated_by(id, &hook.slot, t) {
            Err(e) if hook.own_slot() && self.cancelled() == 0 => {
                let u = self.pipe.interpolate.as_mut().map(|h| &mut h.slot);
                let u = u.ok_or_else(no_loop)?;
                let old = u.record.label();
                crate::engine::next_module(&self.host, u, &old, e)?;
                self.started_slots.remove(&hook.slot.slot);
                self.interpolated(t)
            }
            r => r,
        }
    }

    fn interpolated_by(&self, id: InstanceId, m: &SlotUse, t: f64) -> Res<Vec<f64>> {
        let past = &self.time.as_ref().ok_or_else(no_loop)?.past;
        let times: Vec<f64> = past.iter().map(|p| p.t).collect();
        let dt: Vec<f64> = times.windows(2).map(|w| w[0] - w[1]).collect();
        let mut spec = CallSpec::run(fem_schema::hook::OUTPUT_INTERPOLATE)
            .param("t", json!(t))
            .param("valid", json!(times.len()))
            .param("times", json!(times))
            .param("dt", json!(dt))
            .output("u", "Vector");
        spec.stage = Some(fem_ids::StageId::new("solve"));
        for (k, p) in past.iter().enumerate() {
            for (port, &id) in PAST.iter().zip(&p.parts) {
                let get = self
                    .eng
                    .with_store_ctx("output.interpolate", move |st, ctx| {
                        st.get(ctx, id).map_err(store_err)
                    });
                let v = get?;
                spec = spec.input(&list_item(port, k), v);
            }
        }
        let out = self.host.call(id, spec)?;
        let wrong = |m: &SlotUse, code, e: String| {
            blame(
                ErrorObject::new(code, format!("{}: {e}", m.record.label())),
                m,
            )
        };
        let u = out.output("u").ok_or_else(|| {
            wrong(
                m,
                codes::HOST_PORT_TYPE,
                "output.interpolate returned no u".into(),
            )
        })?;
        let u = fem_assembly::vector_from_pxf(u).map_err(asm_err)?;
        let n = self.eng.system()?.n();
        if u.len() != n {
            let e = format!(
                "output.interpolate returned {} values for {n} unknowns",
                u.len()
            );
            return Err(wrong(m, codes::HOST_PORT_TYPE, e));
        }
        if let Some(k) = u.iter().position(|x| !x.is_finite()) {
            let e = format!(
                "output.interpolate gave {} in u[{k}] at t = {}",
                u[k],
                number(t)
            );
            return Err(wrong(m, codes::STEP_NONFINITE, e));
        }
        Ok(u)
    }

    pub(super) fn end_steps(&mut self) -> Res<()> {
        let l = self.time.as_ref().ok_or_else(no_loop)?;
        self.last = Some((Engine::read_slot(&l.state.committed()[0])?, l.t));
        Ok(())
    }

    /// The `TimeSystem/1.0` object integrators read (D-033).
    fn time_system(&self, sys: &System) -> Res<Arc<PxfObject>> {
        let f = &sys.forms;
        let text = |order: f64| -> String {
            let atoms = f.eqs.iter().flat_map(|e| &e.time.atoms);
            let of = atoms.filter(|a| a.order == order).map(|a| a.form.text());
            of.collect::<Vec<_>>().join("; ")
        };
        let atoms: Vec<Value> = f
            .orders
            .iter()
            .map(|&o| json!({"order": o, "matrix": f.op_name(o), "form": text(o)}))
            .collect();
        let densities: Vec<Value> = f
            .densities()
            .into_iter()
            .map(|(d, matrix)| {
                let kind = match d.kind {
                    fem_form::DensityForm::Separable => "separable",
                    fem_form::DensityForm::Term => "term",
                };
                let of = match matrix {
                    Some(_) => json!("alpha"),
                    None => json!(["alpha", "x"]),
                };
                let weight = fem_form::text(&d.weight, d.weight_expr);
                let mut v = json!({
                    "range": [d.range.0, d.range.1], "form": kind, "term": d.form.text(),
                    "weight": {"of": of, "expr": weight},
                });
                if let Some(m) = matrix {
                    v["matrix"] = json!(m);
                }
                v
            })
            .collect();
        let mut split = crate::aux_inputs::split(sys);
        for (s, f) in split.iter_mut().zip(&sys.fields) {
            s["degree"] = json!(f.def.degree);
        }
        let cells: std::collections::BTreeSet<&str> =
            sys.mesh.blocks().iter().map(|b| b.cell_name()).collect();
        let mut meta = json!({
            "atoms": atoms,
            "densities": densities,
            "classical": f.classical(),
            "max_order": f.max_order,
            "initial": f.states(),
            "field_split": split,
            "cell_types": cells,
            "constraints": {"constrained": sys.constrained()?.len(), "time_varying": sys.conditions.vary()},
        });
        let rest = f.eqs.iter().filter_map(|e| e.time.rhs.as_ref());
        let rest: Vec<String> = rest
            .map(|r| r.negated().map(|r| r.text()))
            .collect::<Result<_, _>>()
            .map_err(crate::system::frm)?;
        if !rest.is_empty() {
            meta["force"] = json!({"nonlinear": f.nonlinear, "form": rest.join("; ")});
        }
        fem_pxf::PxfBuilder::of::<fem_pxf::types::TimeSystem>(&self.eng.alloc, meta)
            .finish()
            .map(Arc::new)
            .map_err(pxf_err)
    }
}
