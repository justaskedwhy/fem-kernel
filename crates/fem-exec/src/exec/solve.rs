//! The solve stage: one stationary solve, load stepping, eigenvalue
//! problems and the time loop (D-099 to D-103), with the outputs,
//! postprocessors, writers and checkpoints that go with them.

use std::path::{Path, PathBuf};

use fem_store::StateSet;

use super::*;
use crate::system::At;
use fem_plan::resolve::INITIAL;

/// Newton settings of stationary problems: the problem file has no keys
/// for them.
const NEWTON_RTOL: f64 = 1e-10;
const NEWTON_ITERATIONS: u32 = 25;

/// Where a time loop starts: at the initial data, or at a checkpoint.
struct Start {
    states: Vec<Vec<f64>>,
    t: f64,
    dt: f64,
    next_out: usize,
}

fn io_err(e: std::io::Error) -> ErrorObject {
    ErrorObject::new(codes::STORE_CHECKPOINT, e.to_string())
}

fn asm_err(e: fem_assembly::AssemblyError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

fn pxf_err(e: fem_pxf::PxfError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

/// `port`, then `port[1]`, `port[2]`, ...: the objects of a list port.
fn item(port: &str, k: usize) -> String {
    match k {
        0 => port.into(),
        _ => format!("{port}[{k}]"),
    }
}

impl Run {
    // ------------------------------------------------------------ initial data

    /// The `k`-th entry of `[initial.<field>]` (0 = value, 1 = rate, ...)
    /// per component, and whether to interpolate it; `None` when not given.
    fn initial(&self, field: &lower::FieldDef, k: usize) -> Option<(Vec<Val>, bool)> {
        let ini = self.problem.doc.initial.get(&field.name)?;
        let v = ini.extra.get(INITIAL[k])?;
        let v = self.ucx.values(v, field.ncomp).ok()?;
        let interp = serde_json::to_value(ini.method).ok() == Some(json!("interpolate"));
        Some((v, interp))
    }

    /// Initial data of every field: projected (default) or interpolated,
    /// with the constraint values at `t` (D-036). What is not given is 0.
    fn initial_state(&self, sys: &Arc<System>, k: usize, t: f64, project: bool) -> Res<Vec<f64>> {
        let mut u = vec![0.0; sys.n()];
        for (i, f) in sys.fields.iter().enumerate() {
            let Some((v, interp)) = self.initial(&f.def, k) else {
                continue;
            };
            let x = if interp || !project {
                sys.interpolate(i, &v, t)?
            } else {
                self.project(sys, i, v, t, k as u8)?
            };
            u[f.range()].copy_from_slice(&x);
        }
        sys.apply_constraints(&u, t, k as u8, false)
    }

    fn project(&self, sys: &Arc<System>, i: usize, v: Vec<Val>, t: f64, k: u8) -> Res<Vec<f64>> {
        let s = sys.clone();
        let (a, b) = self
            .eng
            .par("project", move |ctx| s.projection_system(ctx, i, &v, t, k))?;
        let a = a
            .to_pxf(&self.eng.alloc, Unit::ONE, true)
            .map_err(asm_err)?;
        let b = self.eng.vector(&b, Unit::ONE)?;
        let (x, _) = self
            .eng
            .linalg_solve(&self.host, None, "default", &Arc::new(a), b, None)?;
        fem_assembly::vector_from_pxf(&x).map_err(asm_err)
    }

    /// Initial values that contradict the boundary values are an error
    /// (D-036).
    fn check_initial(&self, sys: &System, t0: f64) -> Res<()> {
        let given: Vec<Option<Vec<Val>>> = sys
            .fields
            .iter()
            .map(|f| self.initial(&f.def, 0).map(|v| v.0))
            .collect();
        let at = |f: usize, c: usize, x: &[f64; 3]| given[f].as_ref().map(|v| v[c].at(x, t0));
        match sys.constraint_mismatch(&at, t0) {
            None => Ok(()),
            Some((field, x, a, b)) => Err(ErrorObject::new(
                codes::PLAN_INITIAL_CONDITIONS,
                format!("the initial value {a} of {field} does not match the boundary value {b} at {x:?}, t = {t0} (D-036)"),
            )
            .with_stage("solve")),
        }
    }

    // ------------------------------------------------------------ output

    /// One output: every field into the store, then the postprocessors
    /// and the writers.
    fn output(&mut self, sys: &Arc<System>, u: &[f64], t: f64, step: u64) -> Res<()> {
        let n = self.kept.iter().filter(|k| k.field == Some(0)).count();
        for (i, f) in sys.fields.iter().enumerate() {
            let meta = json!({"t": t, "time": t, "step": step, "field": f.def.name});
            let v = &u[f.range()];
            let obj = fem_assembly::vector_to_pxf(&self.eng.alloc, v, f.def.unit, meta)
                .map_err(asm_err)?;
            self.keep_output(format!("{}_{n:06}", f.def.name), Some(i), t, step, obj)?;
        }
        self.postprocess(sys, u, t, step, n)?;
        if self.finest && !self.pipe.writers.is_empty() {
            self.write_files(sys, u, t, step, n)?;
        }
        Ok(())
    }

    fn keep_output(
        &mut self,
        name: String,
        field: Option<usize>,
        t: f64,
        step: u64,
        obj: PxfObject,
    ) -> Res<()> {
        let id = self.eng.keep(Arc::new(obj), Owner::Kernel("output"))?;
        self.kept.push(Kept {
            name,
            field,
            t,
            step,
            id,
        });
        Ok(())
    }

    fn slot_instance(&mut self, u: &SlotUse) -> Res<fem_host::InstanceId> {
        if let Some(id) = self.started_slots.get(&u.slot) {
            return Ok(*id);
        }
        let params = Value::Object(u.params.clone());
        let id = self.host.start(&u.module_ref, &u.slot, params)?;
        self.started_slots.insert(u.slot.clone(), id);
        Ok(id)
    }

    /// Calls every postprocessor once per field. Its scalars are measured
    /// by `[expect]` and listed in the report; its fields join the output.
    fn postprocess(
        &mut self,
        sys: &Arc<System>,
        u: &[f64],
        t: f64,
        step: u64,
        n: usize,
    ) -> Res<()> {
        let mut found = BTreeMap::new();
        for p in self.pipe.postprocessors.clone() {
            let id = self.slot_instance(&p)?;
            for f in &sys.fields {
                let v =
                    crate::output::solution(&self.eng.alloc, &u[f.range()], f.def.unit, t, step)?;
                let mut spec = CallSpec::run("run")
                    .param("field", json!(f.def.name))
                    .param("t", json!(t))
                    .param("step", json!(step))
                    .input("solution", v)
                    .input("mesh", self.mesh_object(sys)?);
                if p.record.capability("needs_space").and_then(Value::as_bool) == Some(true) {
                    let d = f
                        .space
                        .dofmap()
                        .to_pxf(&self.eng.alloc, sys.mesh.length_unit())
                        .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
                    spec = spec.input("space", Arc::new(d));
                }
                spec.stage = Some(fem_ids::StageId::new("postprocess"));
                let out = self.host.call(id, spec)?;
                for (k, v) in out.result["scalars"].as_object().into_iter().flatten() {
                    if let Some(v) = v.as_f64() {
                        found.insert(format!("{}.{k}", p.short()), v);
                    }
                }
                for k in 0.. {
                    let Some(o) = out.output(&item("fields", k)) else {
                        break;
                    };
                    let name = o.meta()["name"].as_str().unwrap_or("field");
                    let name = format!("{}_{}_{name}_{n:06}", p.short(), f.def.name);
                    let copy = PxfObject::assemble(o.header().clone(), o.arrays().clone())
                        .map_err(pxf_err)?;
                    self.keep_output(name, None, t, step, copy)?;
                }
            }
        }
        if !found.is_empty() {
            self.scalars.push((t, found));
            let rows: Vec<Value> = self
                .scalars
                .iter()
                .map(|(t, m)| json!({"t": t, "values": m}))
                .collect();
            self.stats.insert("scalars", json!(rows));
        }
        Ok(())
    }

    fn mesh_object(&self, sys: &System) -> Res<Arc<PxfObject>> {
        let m = sys.mesh.source();
        PxfObject::assemble(m.header().clone(), m.arrays().clone())
            .map(Arc::new)
            .map_err(pxf_err)
    }

    /// Hands the mesh and every field, at the mesh nodes, to the writers.
    /// The same objects go into results.h5, so that a writer can link
    /// them instead of storing them again (D-084).
    fn write_files(
        &mut self,
        sys: &Arc<System>,
        u: &[f64],
        t: f64,
        step: u64,
        n: usize,
    ) -> Res<()> {
        let order = self.problem.doc.output.as_ref();
        let order = order.and_then(|o| serde_json::to_value(o.node_ordering).ok());
        let order = order.and_then(|v| v.as_str().map(str::to_string));
        let order = order.unwrap_or_else(|| "vtk".into());
        let mesh_name = format!("mesh_{order}");
        let mesh = match self.kept.iter().find(|k| k.name == mesh_name) {
            Some(k) => k.id,
            None => {
                let mesh = fem_mesh::Orderings::builtin()
                    .convert(
                        sys.mesh.source(),
                        "pxf-1",
                        &order,
                        &RefCellRegistry::builtin(),
                        &self.eng.alloc,
                    )
                    .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
                self.keep_output(mesh_name.clone(), None, t, step, mesh)?;
                self.kept.last().expect("just kept").id
            }
        };
        let mut ids = vec![(mesh_name, mesh)];
        for f in &sys.fields {
            let obj = crate::output::node_field(&self.eng.alloc, f, &u[f.range()])?;
            let name = format!("{}_nodes_{n:06}", f.def.name);
            self.keep_output(name.clone(), None, t, step, obj)?;
            ids.push((name, self.kept.last().expect("just kept").id));
        }
        let dir = self.folder.path("output");
        std::fs::create_dir_all(&dir)
            .map_err(|e| ErrorObject::new(codes::PXF_IO, format!("{}: {e}", dir.display())))?;
        for w in self.pipe.writers.clone() {
            let id = self.slot_instance(&w)?;
            let mut names = serde_json::Map::new();
            let mut spec = CallSpec::run("write")
                .param("step", json!(step))
                .param("t", json!(t))
                .param("index", json!(n))
                .param("out_dir", json!(dir.display().to_string()))
                .param("run_file", json!("../results.h5"));
            for (k, (name, oid)) in ids.iter().enumerate() {
                let oid = *oid;
                let obj = self
                    .eng
                    .with_store_ctx("write", move |st, ctx| st.get(ctx, oid).map_err(store_err))?;
                names.insert(item("objects", k), json!(format!("/objects/{name}")));
                spec = spec.input(&item("objects", k), obj);
            }
            spec = spec.param("run_paths", Value::Object(names));
            spec.stage = Some(fem_ids::StageId::new("write"));
            let out = self.host.call(id, spec)?;
            for f in out.result["files"].as_array().into_iter().flatten() {
                if let Some(p) = f.as_str() {
                    self.files.push(dir.join(p));
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ stationary

    /// One Newton solve of the whole form at time `t`.
    fn newton(&mut self, u: Vec<f64>, t: f64) -> Res<Vec<f64>> {
        let (u, it, res, ok) = self.eng.newton(
            &self.host,
            None,
            "default",
            u,
            t,
            0.0,
            NEWTON_RTOL,
            NEWTON_ITERATIONS,
        )?;
        let most = self.stats.get("newton_iterations").and_then(Value::as_u64);
        let most = most.unwrap_or(0).max(u64::from(it));
        self.stats.insert("newton_iterations", json!(most));
        self.stats.insert("newton_residuals", json!(res));
        if !ok {
            return Err(ErrorObject::new(
                codes::NONLINEAR_NOT_CONVERGED,
                format!(
                    "Newton did not converge in {it} iterations at t = {t} (residuals {res:?})"
                ),
            )
            .with_stage("solve"));
        }
        Ok(u)
    }

    pub(super) fn stationary(&mut self, sys: &Arc<System>) -> Res<Status> {
        let start = self.problem.doc.time.as_ref().and_then(|x| x.start.clone());
        let t = start
            .and_then(|q| self.ucx.time(&q).ok())
            .map_or(0.0, |x| x.0);
        let u0 = self.initial_state(sys, 0, t, false)?;
        let u = self.newton(u0, t)?;
        self.output(sys, &u, t, 0)?;
        self.last = Some((u, t));
        Ok(Status::Ok)
    }

    /// A problem without time derivatives but with `[time]` end and dt0:
    /// solved at each time, starting from the last solution.
    pub(super) fn load_steps(&mut self, sys: &Arc<System>) -> Res<Status> {
        let times = self.times.clone().expect("stepped");
        let mut u = self.initial_state(sys, 0, times.start, false)?;
        self.output(sys, &u, times.start, 0)?;
        let n = ((times.end - times.start) / times.dt0 - 1e-9)
            .ceil()
            .max(1.0) as u64;
        let mut next_out = 1;
        for k in 1..=n {
            if self.cancelled() > 0 {
                return Ok(Status::Interrupted);
            }
            let t = match k == n {
                true => times.end,
                false => times.start + k as f64 * times.dt0,
            };
            u = self.newton(u, t)?;
            self.steps = k;
            // An output time between two steps is written at the later one.
            let due = times.outputs[next_out..]
                .iter()
                .take_while(|&&o| o <= t + 1e-9 * times.dt0)
                .count();
            next_out += due;
            if due > 0 || times.every_steps.is_some_and(|e| k % e == 0) {
                self.output(sys, &u, t, k)?;
            }
        }
        self.last = Some((u, times.end));
        Ok(Status::Ok)
    }

    // ------------------------------------------------------------ eigenvalues

    /// `K phi = lambda M phi` on the free dofs (D-117). Mode `k` is output
    /// `k`, with its eigenvalue in place of the time.
    pub(super) fn eigen(&mut self, sys: &Arc<System>) -> Res<Status> {
        let (order, bad) = (sys.forms.max_order, |m: &str| {
            ErrorObject::new(codes::PLAN_PROBLEM, m).with_stage("solve")
        });
        let cons = sys.constraints(0.0, 0);
        if cons
            .rhs
            .as_ref()
            .is_some_and(|r| r.iter().any(|v| *v != 0.0))
        {
            return Err(bad(
                "the boundary values of an eigenvalue problem must be 0",
            ));
        }
        let s = sys.clone();
        let (k, m) = self.eng.par("eigen", move |ctx| {
            let reduced = |name: String| {
                let a = s.matrix(ctx, &[(1.0, s.named(&name)?)], At::time(0.0))?;
                let cons = s.constraints(0.0, 0);
                fem_assembly::reduced_system(&a, None, &cons).map_err(asm_err)
            };
            Ok((
                reduced(s.forms.op_name(0.0))?,
                reduced(s.forms.op_name(order))?,
            ))
        })?;
        let object = |a: &fem_assembly::CsrMatrix, unit| {
            a.to_pxf(&self.eng.alloc, unit, true)
                .map(Arc::new)
                .map_err(asm_err)
        };
        // Checked at plan time.
        let table = self.problem.doc.eigen.clone().expect("an [eigen] table");
        let mut params = serde_json::Map::new();
        params.insert("nev".into(), json!(table.nev.map_or(6, |n| n.get())));
        let which = table.which.map_or("smallest".into(), |w| w.to_string());
        params.insert("which".into(), json!(which));
        if let Some(q) = &table.target {
            let (t, _) = self.ucx.quantity(q).map_err(|e| bad(&e))?;
            params.insert("target".into(), json!(t));
        }
        let atoms = &sys.forms.eqs[0].time.atoms;
        let (mass, stiffness) = (atoms[0].form.unit, atoms[1].form.unit);
        let (r, report) = self.eng.linalg_eigen(
            &self.host,
            None,
            "eigen",
            object(&k.kff, stiffness)?,
            Some(object(&m.kff, mass)?),
            &params,
        )?;
        self.stats.insert("eigen", report);
        let values: Vec<[f64; 2]> = r
            .array("values")
            .and_then(|a| a.to_vec())
            .map_err(pxf_err)?;
        let vectors: Vec<[f64; 2]> = match r.get("vectors") {
            Some(a) => a.to_vec().map_err(pxf_err)?,
            None => vec![],
        };
        let nev = values.len();
        if nev == 0 || vectors.len() != nev * k.free.len() {
            return Err(ErrorObject::new(
                codes::HOST_PORT_TYPE,
                "linalg.eigen returned no eigenvectors",
            ));
        }
        self.eigenvalues = values.iter().map(|v| v[0]).collect();
        self.stats.insert("eigenvalues", json!(self.eigenvalues));
        for j in 0..nev {
            let mut u = vec![0.0; sys.n()];
            for (i, &d) in k.free.iter().enumerate() {
                u[d as usize] = vectors[i * nev + j][0];
            }
            let u = sys.apply_constraints(&u, 0.0, 0, false)?;
            self.output(sys, &u, values[j][0], j as u64)?;
            if j == 0 {
                self.last = Some((u, values[0][0]));
            }
        }
        Ok(Status::Ok)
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

    /// The initial data, as the start of the loop.
    fn first_start(&mut self, sys: &Arc<System>, times: &Times) -> Res<Start> {
        let t = times.start;
        self.check_initial(sys, t)?;
        let states = (0..sys.forms.states())
            .map(|k| self.initial_state(sys, k, t, true))
            .collect::<Res<Vec<_>>>()?;
        self.output(sys, &states[0], t, 0)?;
        Ok(Start {
            states,
            t,
            dt: times.dt0,
            next_out: 1,
        })
    }

    pub(super) fn time_loop(&mut self, sys: &Arc<System>) -> Res<Status> {
        let times = self.times.clone().expect("transient");
        let integ = self.pipe.integrator.clone().expect("checked");
        let blame = |e: ErrorObject| e.with_module(integ.record.id.as_str());
        let start = match self.opts.resume.clone() {
            Some(run) => self.resume(sys, &run)?,
            None => self.first_start(sys, &times)?,
        };
        let Start {
            states,
            mut t,
            mut dt,
            mut next_out,
        } = start;
        // The kernel owns the state: steps read the committed slots, the
        // new state goes into the scratch slots, accepting swaps them
        // (D-101, D-102).
        let (count, bytes) = (states.len(), sys.n() * 8);
        let mut state = self.eng.with_store_ctx("state", move |st, ctx| {
            StateSet::new(st, ctx, count, bytes, &Owner::Kernel("state")).map_err(store_err)
        })?;
        for (slot, u) in state.committed().iter().zip(&states) {
            Engine::write_slot(slot, u)?;
        }
        let track = self.expect.measures(&Quantity::EnergyDrift);
        let e0 = match track {
            true => self.energy(sys, &states)?,
            false => 0.0,
        };
        let mut drift = 0.0f64;
        drop(states);

        let id = self.host.start(
            &integ.module_ref,
            &integ.slot,
            Value::Object(integ.params.clone()),
        )?;
        let mut init = CallSpec::run("init")
            .param("t0", json!(t))
            .param("t_end", json!(times.end))
            .input("system", self.time_system(sys)?);
        init.stage = Some(fem_ids::StageId::new("solve"));
        self.host.call(id, init)?;
        let exact = integ.record.capability("output").and_then(Value::as_str) == Some("exact");
        let tol = 1e-12 * (times.end - times.start).abs().max(1.0);
        let mut rejects = 0u64;
        let mut last_cp = (t, self.steps);
        let mut cps: Vec<PathBuf> = Vec::new();
        let unit = sys.forms.state_unit();
        while t < times.end - tol {
            match self.cancelled() {
                0 => {}
                1 => {
                    self.checkpoint(&state, t, dt, next_out, &mut cps, times.checkpoint_keep)?;
                    return Ok(Status::Interrupted);
                }
                _ => return Ok(Status::Interrupted),
            }
            let t_next_output = times.outputs.get(next_out).copied().unwrap_or(times.end);
            let mut spec = CallSpec::run("step")
                .param("t", json!(t))
                .param("dt", json!(dt))
                .param("t_next_output", json!(t_next_output))
                .param("t_end", json!(times.end));
            for (k, slot) in state.committed().iter().enumerate() {
                let v = self.eng.vector(&Engine::read_slot(slot)?, unit)?;
                spec = spec.input(&item("state", k), v);
            }
            spec.stage = Some(fem_ids::StageId::new("solve"));
            let stage = self.eng.store().begin_step().map_err(store_err)?;
            let discard = |stage: fem_store::StepStage| {
                stage.discard(&mut self.eng.store());
                self.eng.take_emitted();
            };
            let out = match self.host.call(id, spec) {
                Ok(o) => o,
                Err(e) => {
                    discard(stage);
                    let keep = times.checkpoint_keep;
                    let _ = self.checkpoint(&state, t, dt, next_out, &mut cps, keep);
                    return Err(e);
                }
            };
            let r = out.result.get("result").unwrap_or(&out.result);
            let status = r["status"].as_str().unwrap_or_default().to_string();
            let dt_next = r["dt_next"].as_f64();
            match status.as_str() {
                "accepted" | "stop" => {
                    let taken = r["dt_taken"].as_f64().unwrap_or(dt);
                    let t_new = t + taken;
                    if t_new > times.end + tol {
                        discard(stage);
                        return Err(blame(ErrorObject::new(
                            codes::STEP_PAST_END,
                            format!(
                                "{} stepped to t = {t_new}, past t_end = {} (D-103)",
                                integ.record.label(),
                                times.end
                            ),
                        )));
                    }
                    for (k, slot) in state.scratch().iter().enumerate() {
                        let port = item("state_new", k);
                        let new = out.output(&port).ok_or_else(|| {
                            ErrorObject::new(
                                codes::HOST_PORT_TYPE,
                                format!("step returned no {port}"),
                            )
                        });
                        let new = new.and_then(|o| {
                            let v = fem_assembly::vector_from_pxf(o).map_err(asm_err)?;
                            if v.len() == sys.n() {
                                return Engine::write_slot(slot, &v);
                            }
                            Err(ErrorObject::new(
                                codes::HOST_PORT_TYPE,
                                format!("{port} has {} values for {} dofs", v.len(), sys.n()),
                            ))
                        });
                        if let Err(e) = new {
                            discard(stage);
                            return Err(blame(e));
                        }
                    }
                    self.eng.with_store_ctx("commit", move |st, ctx| {
                        stage.commit(st, ctx).map_err(store_err)
                    })?;
                    state.swap();
                    self.steps += 1;
                    rejects = 0;
                    for (te, ue) in self.eng.take_emitted() {
                        self.output(sys, &ue, te, self.steps)?;
                    }
                    if track {
                        let now = state
                            .committed()
                            .iter()
                            .map(Engine::read_slot)
                            .collect::<Res<Vec<_>>>()?;
                        drift = drift.max(((self.energy(sys, &now)? - e0) / e0).abs());
                        self.stats.insert("energy_drift", json!(drift));
                    }
                    // Outputs in (t, t_new] (D-103).
                    while let Some(&o) = times.outputs.get(next_out) {
                        if o > t_new + tol {
                            break;
                        }
                        let new = Engine::read_slot(&state.committed()[0])?;
                        if (o - t_new).abs() <= tol {
                            self.output(sys, &new, o, self.steps)?;
                        } else if exact {
                            return Err(blame(ErrorObject::new(
                                codes::STEP_OUTPUT_TIME_MISSED,
                                format!(
                                    "{} declares output = \"exact\" but stepped from {t} to {t_new} over output time {o}",
                                    integ.record.label()
                                ),
                            )));
                        } else {
                            // After the swap the scratch slots hold the old state.
                            let old = Engine::read_slot(&state.scratch()[0])?;
                            if times.interpolate {
                                let w = (o - t) / taken;
                                let u: Vec<f64> =
                                    old.iter().zip(&new).map(|(a, b)| a + w * (b - a)).collect();
                                self.output(sys, &u, o, self.steps)?;
                            } else {
                                let (u, ts) = match o - t < t_new - o {
                                    true => (old, t),
                                    false => (new, t_new),
                                };
                                self.host.warn(ErrorObject::new(warnings::OUTPUT_SNAPPED, format!("output at t = {o} written from the step at t = {ts} (off_grid = snap, D-103)")));
                                self.output(sys, &u, o, self.steps)?;
                            }
                        }
                        next_out += 1;
                    }
                    if times.every_steps.is_some_and(|n| self.steps % n == 0) {
                        let u = Engine::read_slot(&state.committed()[0])?;
                        self.output(sys, &u, t_new, self.steps)?;
                    }
                    t = t_new;
                    dt = dt_next.unwrap_or(dt);
                    let due = times
                        .checkpoint_steps
                        .is_some_and(|n| self.steps - last_cp.1 >= n)
                        || times
                            .checkpoint_every
                            .is_some_and(|e| t - last_cp.0 >= e - tol);
                    if due {
                        self.checkpoint(&state, t, dt, next_out, &mut cps, times.checkpoint_keep)?;
                        last_cp = (t, self.steps);
                    }
                    if status == "stop" {
                        self.stats.insert(
                            "stopped_by_integrator",
                            r.get("reason").cloned().unwrap_or(Value::Null),
                        );
                        break;
                    }
                }
                "rejected" => {
                    discard(stage);
                    rejects += 1;
                    if rejects > times.max_rejects {
                        return Err(blame(ErrorObject::new(
                            codes::STEP_REJECTED_TOO_OFTEN,
                            format!(
                                "{} rejected {rejects} steps in a row at t = {t} ([time] max_rejects = {})",
                                integ.record.label(),
                                times.max_rejects
                            ),
                        )));
                    }
                    dt = dt_next.unwrap_or(dt * 0.5);
                }
                other => {
                    discard(stage);
                    return Err(blame(ErrorObject::new(
                        codes::STEP_BAD_STATUS,
                        format!(
                            "{} returned status \"{other}\"; expected accepted, rejected or stop",
                            integ.record.label()
                        ),
                    )));
                }
            }
            if dt <= 0.0 || !dt.is_finite() {
                return Err(blame(ErrorObject::new(
                    codes::STEP_BAD_STATUS,
                    format!("dt_next = {dt} is not a positive number"),
                )));
            }
        }
        self.last = Some((Engine::read_slot(&state.committed()[0])?, t));
        Ok(Status::Ok)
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
            .eqs
            .iter()
            .flat_map(|e| &e.time.densities)
            .map(|d| {
                let kind = match d.kind {
                    fem_form::DensityForm::Separable => "separable",
                    fem_form::DensityForm::Term => "term",
                };
                json!({"range": [d.range.0, d.range.1], "form": kind, "term": d.form.text()})
            })
            .collect();
        let split: Vec<Value> = sys
            .fields
            .iter()
            .map(|x| {
                json!({"field": x.def.name, "start": x.start, "size": x.space.num_dofs(),
                       "block_size": x.def.ncomp, "units": x.def.unit.canonical()})
            })
            .collect();
        let mut meta = json!({
            "atoms": atoms,
            "densities": densities,
            "classical": f.classical(),
            "max_order": f.max_order,
            "initial": f.states(),
            "field_split": split,
            "constraints": {"constrained": sys.constrained().len(), "time_varying": sys.constraints_vary()},
        });
        let rest = f.eqs.iter().filter_map(|e| e.time.rhs.as_ref());
        let rest: Vec<String> = rest.map(|r| r.text()).collect();
        if !rest.is_empty() {
            meta["rhs"] = json!({"nonlinear": f.nonlinear, "form": rest.join("; ")});
        }
        fem_pxf::PxfBuilder::of::<fem_pxf::types::TimeSystem>(&self.eng.alloc, meta)
            .finish()
            .map(Arc::new)
            .map_err(pxf_err)
    }

    // ------------------------------------------------------------ checkpoints

    /// A checkpoint between steps (D-099): the state and every history.
    fn checkpoint(
        &self,
        state: &StateSet,
        t: f64,
        dt: f64,
        next_out: usize,
        cps: &mut Vec<PathBuf>,
        keep: usize,
    ) -> Res<()> {
        let dir = self.folder.path("checkpoints");
        let dir = dir.join(format!("step_{:06}", self.steps));
        let mut ids = Vec::new();
        for slot in state.committed() {
            let v = self.eng.vector(&Engine::read_slot(slot)?, Unit::ONE)?;
            ids.push(self.eng.keep(v, Owner::Kernel("state"))?);
        }
        // The loop file first: a checkpoint counts once its manifest is there.
        std::fs::create_dir_all(&dir).map_err(io_err)?;
        let numbers: Vec<u64> = ids.iter().map(|i| i.0).collect();
        let meta = json!({"t": t, "dt": dt, "step": self.steps, "next_out": next_out,
            "states": numbers, "histories": self.eng.history_names()});
        std::fs::write(dir.join("loop.json"), meta.to_string()).map_err(io_err)?;
        let (to, list) = (dir.clone(), ids.clone());
        self.eng.with_store_ctx("checkpoint", move |st, ctx| {
            let hs = st.history_ids();
            st.checkpoint(ctx, &to, &list, &hs).map_err(store_err)
        })?;
        for id in ids {
            let _ = self.eng.store().drop_ref(id);
        }
        cps.push(dir);
        while cps.len() > keep.max(1) {
            let _ = std::fs::remove_dir_all(cps.remove(0));
        }
        Ok(())
    }

    /// The run folder and the checkpoint `--resume` goes on from.
    fn find_checkpoint(&self, run: &Path) -> Res<(PathBuf, PathBuf)> {
        let none = |m: String| ErrorObject::new(codes::STORE_CHECKPOINT, m).with_stage("solve");
        let same = |r: &Path| {
            std::fs::read_to_string(r.join("problem.toml"))
                .ok()
                .as_deref()
                == Some(self.problem.text.as_str())
        };
        let last = |r: &Path| -> Option<PathBuf> {
            let dirs = std::fs::read_dir(r.join("checkpoints")).ok()?;
            let dirs = dirs.flatten().map(|e| e.path());
            dirs.filter(|p| p.join("manifest.json").exists()).max()
        };
        let runs = self.folder.root.parent().unwrap_or(Path::new("."));
        if run.as_os_str().is_empty() {
            let dirs = std::fs::read_dir(runs).map_err(io_err)?;
            let mut dirs: Vec<PathBuf> = dirs.flatten().map(|e| e.path()).collect();
            dirs.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
            return dirs
                .into_iter()
                .rev()
                .filter(|p| *p != self.folder.root && same(p))
                .find_map(|p| last(&p).map(|c| (p, c)))
                .ok_or_else(|| {
                    none(format!(
                        "no run of this problem in {} has a checkpoint",
                        runs.display()
                    ))
                });
        }
        // A name under runs/ will do.
        let named = runs.join(run);
        let run = if run.exists() { run } else { &named };
        if !same(run) {
            return Err(none(format!(
                "{} is not a run of this problem as it is now",
                run.display()
            )));
        }
        let cp = last(run).ok_or_else(|| none(format!("{} has no checkpoint", run.display())))?;
        Ok((run.to_path_buf(), cp))
    }

    /// Reads the last checkpoint of an earlier run, and that run's outputs
    /// up to it.
    fn resume(&mut self, sys: &Arc<System>, run: &Path) -> Res<Start> {
        let (run, cp) = self.find_checkpoint(run)?;
        let text = std::fs::read_to_string(cp.join("loop.json")).map_err(io_err)?;
        let l: Value = serde_json::from_str(&text)
            .map_err(|e| ErrorObject::new(codes::STORE_CHECKPOINT, e.to_string()))?;
        let step = l["step"].as_u64().unwrap_or(0);
        // The checkpoint's object ids must be free, so it comes back first.
        let from = cp.clone();
        let mut states = Vec::new();
        let ids: Vec<ObjectId> = l["states"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
            .map(ObjectId)
            .collect();
        self.eng.with_store_ctx("restore", move |st, ctx| {
            st.restore(ctx, &from).map_err(store_err)
        })?;
        for id in ids {
            let o = self
                .eng
                .with_store_ctx("restore", move |st, ctx| st.get(ctx, id).map_err(store_err))?;
            let v = fem_assembly::vector_from_pxf(&o).map_err(asm_err)?;
            if v.len() != sys.n() {
                return Err(ErrorObject::new(
                    codes::STORE_CHECKPOINT,
                    format!(
                        "the checkpoint has {} dofs, the problem {}",
                        v.len(),
                        sys.n()
                    ),
                ));
            }
            states.push(v);
            let _ = self.eng.store().drop_ref(id);
        }
        self.eng.set_history_names(&l["histories"]);
        self.copy_outputs(sys, &run.join("results.h5"), step)?;
        self.steps = step;
        tracing::info!(target: "plan", checkpoint = %cp.display(), step, "resumed");
        self.stats
            .insert("resumed_from", json!(cp.display().to_string()));
        Ok(Start {
            states,
            t: l["t"].as_f64().unwrap_or(0.0),
            dt: l["dt"].as_f64().unwrap_or(0.0),
            next_out: l["next_out"].as_u64().unwrap_or(1) as usize,
        })
    }

    /// The outputs of an earlier run up to `step`, as this run's.
    fn copy_outputs(&mut self, sys: &Arc<System>, file: &Path, step: u64) -> Res<()> {
        if !file.exists() {
            self.host.warn(ErrorObject::new(
                warnings::STORE_RESUME_OUTPUTS,
                "the run resumed from ended without results.h5; its earlier outputs are missing here",
            ));
            return Ok(());
        }
        let names = fem_pxf::hdf5::names(file).map_err(pxf_err)?;
        for n in 0.. {
            let mut u = vec![0.0; sys.n()];
            let mut when = None;
            for f in &sys.fields {
                let name = format!("{}_{n:06}", f.def.name);
                if !names.contains(&name) {
                    return Ok(());
                }
                let o = fem_pxf::hdf5::read_named(file, Some(&name), &self.eng.alloc)
                    .map_err(pxf_err)?;
                let v = fem_assembly::vector_from_pxf(&o).map_err(asm_err)?;
                u[f.range()].copy_from_slice(&v);
                when = Some((
                    o.meta()["t"].as_f64().unwrap_or(0.0),
                    o.meta()["step"].as_u64().unwrap_or(0),
                ));
            }
            match when {
                Some((t, s)) if s <= step => self.output(sys, &u, t, s)?,
                _ => return Ok(()),
            }
        }
        Ok(())
    }
}
