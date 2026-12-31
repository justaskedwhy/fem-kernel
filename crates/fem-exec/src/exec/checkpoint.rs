//! Checkpoints of the time loop, and going on from one (D-099).

use std::path::PathBuf;

use super::solve::Start;
use super::*;
use crate::sched::Flow;
use fem_host::checkpoints::last_checkpoint;
use fem_plan::goon;
use fem_plan::resolve::time_tolerance;
use fem_schema::words::number;

fn io_err(e: std::io::Error) -> ErrorObject {
    ErrorObject::new(codes::STORE_CHECKPOINT, e.to_string())
}

impl Run {
    /// The box of `[checkpoint] every`.
    pub(super) fn checkpoint_due(&mut self) -> Res<Flow> {
        self.checkpoint()?;
        let steps = self.steps;
        if let Some(l) = &mut self.time {
            l.last_checkpoint = (l.t, steps);
        }
        Ok(Flow::Next)
    }

    /// A checkpoint between steps: the state, every history and what the
    /// modules keep themselves.
    pub(super) fn checkpoint(&mut self) -> Res<()> {
        let keep = self.times.as_ref().map_or(1, |t| t.checkpoint_keep);
        if self.time.is_none() {
            return Ok(());
        }
        // The outputs up to here first: whoever goes on from the checkpoint
        // reads them.
        self.save_outputs()?;
        let dir = self.folder.path("checkpoints");
        let dir = dir.join(format!("step_{:06}", self.steps));
        let modules = self.save_modules(&dir);
        let problem = self.problem_path();
        let Some(l) = &mut self.time else {
            return Ok(());
        };
        let mut ids = Vec::new();
        for slot in l.state.committed() {
            let v = self.eng.vector(&Engine::read_slot(slot)?, Unit::ONE)?;
            ids.push(self.eng.keep(v, Owner::Kernel("state"))?);
        }
        // The loop file first: a checkpoint counts once its manifest is there.
        std::fs::create_dir_all(&dir).map_err(io_err)?;
        let numbers: Vec<u64> = ids.iter().map(|i| i.0).collect();
        let meta = json!({"t": l.t, "dt": l.dt, "step": self.steps, "next_out": l.next_out,
            "states": numbers, "histories": self.eng.history_names(), "modules": modules,
            "inputs": self.inputs, "command": self.command, "energy": l.energy,
            "newton_iterations": self.stats.get("newton_iterations"),
            "problem": problem});
        std::fs::write(dir.join("loop.json"), meta.to_string()).map_err(io_err)?;
        let (to, list) = (dir.clone(), ids.clone());
        self.eng.with_store_ctx("checkpoint", move |st, ctx| {
            let hs = st.history_ids();
            st.checkpoint(ctx, &to, &list, &hs).map_err(store_err)
        })?;
        for id in ids {
            let _ = self.eng.store().drop_ref(id);
        }
        l.checkpoints.retain(|p| *p != dir);
        l.checkpoints.push(dir);
        while l.checkpoints.len() > keep.max(1) {
            let _ = std::fs::remove_dir_all(l.checkpoints.remove(0));
        }
        Ok(())
    }

    /// Asks every module that may keep something for its state (D-035).
    fn save_modules(&self, dir: &Path) -> Value {
        // Where a fallback took over, the last instance of a slot counts.
        let all: BTreeMap<String, _> = self
            .host
            .instances()
            .into_iter()
            .map(|i| (i.name.clone(), i))
            .collect();
        let mut list = Vec::new();
        for (k, (slot, i)) in all.iter().filter(|(_, i)| i.stateful()).enumerate() {
            let folder = format!("module-{k}");
            let _ = std::fs::remove_dir_all(dir.join(&folder));
            let mut rec = json!({"slot": slot, "module": i.record.label()});
            match self.host.save_state(i.id, &dir.join(&folder)) {
                Ok(s) if s.kept => rec["folder"] = json!(folder),
                Ok(s) if s.unsaved.is_empty() => continue,
                Ok(s) => rec["unsaved"] = json!(s.unsaved),
                // After a crash, say. The kernel's part is still good.
                Err(e) => {
                    let m = format!(
                        "{slot}: {} could not give its state; a resumed run starts it anew",
                        i.record.label()
                    );
                    let w = ErrorObject::new(codes::STORE_CHECKPOINT, m);
                    self.host.warn(w.with_cause(e));
                }
            }
            list.push(rec);
        }
        json!(list)
    }

    /// Gives the modules their state back, before the first step (D-102).
    pub(super) fn restore(&mut self) -> Res<Flow> {
        let (dir, list) = std::mem::take(&mut self.saved_modules);
        for m in &list {
            let slot = m["slot"].as_str().unwrap_or_default();
            let was = m["module"].as_str().unwrap_or_default();
            let u = self.pipe.uses().into_iter().find(|u| u.slot == slot);
            let Some(u) = u.cloned() else {
                continue;
            };
            let integrator = self.time.as_ref().and_then(|l| l.integrator);
            let id = match (slot.strip_prefix("linalg."), integrator) {
                (Some(l), _) => self.eng.slot_instance(&self.host, l)?,
                (_, Some(id)) if u.record.module_type() == "time_integrator" => id,
                _ => self.slot_instance(&u)?,
            };
            let now = self.host.instances().into_iter().find(|i| i.id == id);
            let now = now.map(|i| i.record.label()).unwrap_or_default();
            let unsaved = m["unsaved"].as_array().into_iter().flatten();
            let unsaved: Vec<&str> = unsaved.filter_map(Value::as_str).collect();
            if !unsaved.is_empty() {
                let list = unsaved.iter().map(|k| format!("ctx.state[\"{k}\"]"));
                let m = format!(
                    "{slot}: {was} kept {} from step to step, which is not in the checkpoint: it has no `checkpoint` function",
                    list.collect::<Vec<_>>().join(", ")
                );
                let w = ErrorObject::new(warnings::STORE_STATE_NOT_SAVED, m);
                self.host.warn(w.with_hint("give the module `@mod.checkpoint` and `@mod.restore`; until then the results may differ from those of a run without a stop"));
                continue;
            }
            let why = match m["folder"].as_str() {
                _ if now != was => format!("it belongs to {was}, and {now} runs now"),
                None => format!("{was} could not give it"),
                Some(f) => {
                    self.host.load_state(id, &dir.join(f))?;
                    continue;
                }
            };
            self.host.warn(ErrorObject::new(
                codes::STORE_CHECKPOINT,
                format!("{slot}: the state in the checkpoint is not used; {why}"),
            ));
        }
        Ok(Flow::Next)
    }

    /// The run folder and the checkpoint `--resume` goes on from. It must be
    /// one of the problem as it is now.
    pub(super) fn find_checkpoint(&self, run: &Path) -> Res<(PathBuf, PathBuf)> {
        let none = |m: String| ErrorObject::new(codes::STORE_CHECKPOINT, m).with_stage("solve");
        let changes = |r: &Path| -> Option<Vec<String>> {
            let old = std::fs::read_to_string(r.join("problem.toml")).ok()?;
            Some(goon::changes(&old, &self.problem.text))
        };
        let runs = self.folder.root.parent().unwrap_or(Path::new("."));
        let (run, (cp, l), changed) = if run.as_os_str().is_empty() {
            let dirs = std::fs::read_dir(runs).map_err(io_err)?;
            let mut dirs: Vec<PathBuf> = dirs.flatten().map(|e| e.path()).collect();
            dirs.retain(|p| *p != self.folder.root);
            dirs.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
            let all = dirs.into_iter().rev();
            let mut all = all.filter_map(|p| Some((last_checkpoint(&p)?, changes(&p)?, p)));
            let here = self.problem_path();
            // The newest of this problem, or else of what it was before.
            let (mut found, mut before) = (None, None);
            for (c, changed, p) in &mut all {
                if changed.is_empty() {
                    found = Some((p, c, changed));
                    break;
                }
                if before.is_none() && c.1["problem"] == here.as_str() {
                    before = Some((p, c, changed));
                }
            }
            found.or(before).ok_or_else(|| {
                none(format!(
                    "no run of this problem in {} has a checkpoint",
                    runs.display()
                ))
            })?
        } else {
            // A name under runs/ will do.
            let named = runs.join(run);
            let run = if run.exists() { run } else { &named };
            if !run.is_dir() {
                return Err(none(format!("there is no run {}", run.display())));
            }
            let changed = changes(run)
                .ok_or_else(|| none(format!("{} is not the folder of a run", run.display())))?;
            let cp = last_checkpoint(run)
                .ok_or_else(|| none(format!("{} has no checkpoint", run.display())))?;
            (run.to_path_buf(), cp, changed)
        };
        let refuse = |m: String| {
            let e = ErrorObject::new(codes::RESUME_PROBLEM_CHANGED, m).with_stage("solve");
            e.with_hint("put it back as it was, or start a new run without --resume; free to change are `end` in [time], [output], [checkpoint], [expect] and [runtime]")
        };
        if !changed.is_empty() {
            const MOST: usize = 5;
            let mut list = changed.clone();
            list.truncate(MOST);
            if changed.len() > MOST {
                list.push(format!("and {} more", changed.len() - MOST));
            }
            let m = format!(
                "the problem has changed since the run {}: {}",
                run.display(),
                list.join("; ")
            );
            return Err(refuse(m).with_detail("changes", json!(changed)));
        }
        // Those of older checkpoints are not known.
        for (file, was) in l["inputs"].as_object().into_iter().flatten() {
            let now = self.inputs.get(file).map(String::as_str);
            if now != was.as_str() {
                let what = if now.is_some() {
                    "has changed"
                } else {
                    "is gone"
                };
                let m = format!("{file} {what} since that run ({})", run.display());
                return Err(refuse(m).with_detail("file", file.clone()));
            }
        }
        let (t, end) = (l["t"].as_f64().unwrap_or(0.0), self.times.as_ref());
        if let Some(x) = end.filter(|x| x.end < t - time_tolerance(x.start, x.end)) {
            let m = format!(
                "time.end = {} is before the last checkpoint of {}, which is at t = {}",
                number(x.end),
                run.display(),
                number(t)
            );
            return Err(refuse(m).with_hint(format!("give an end after t = {}", number(t))));
        }
        Ok((run, cp))
    }

    /// The problem file, wherever `fem` was called.
    fn problem_path(&self) -> String {
        let p = &self.problem.path;
        let whole = std::path::absolute(p).unwrap_or_else(|_| p.clone());
        whole.display().to_string()
    }

    /// The arguments of `fem run` for a run that goes on from this one.
    pub(super) fn command(opts: &PlanOptions) -> Vec<String> {
        let path = |p: &Path| p.display().to_string();
        let mut all = vec![path(&opts.problem)];
        for s in &opts.overrides {
            all.extend(["--set".into(), s.clone()]);
        }
        if let Some(p) = &opts.project_dir {
            all.extend(["--project".into(), path(p)]);
        }
        for d in &opts.module_dirs {
            all.extend(["--module-dir".into(), path(d)]);
        }
        if let Some(m) = opts.mem {
            all.extend(["--mem".into(), m.to_string()]);
        }
        if opts.dev {
            all.push("--dev".into());
        }
        all
    }

    /// Reads the last checkpoint of an earlier run, and that run's outputs
    /// up to it.
    pub(super) fn resume(&mut self) -> Res<Flow> {
        let sys = self.eng.system()?;
        if self.level_count() > 1 {
            return Err(ErrorObject::new(
                codes::PLAN_NOT_SUPPORTED,
                "resuming a convergence study or an adaptive run is not supported yet: a checkpoint holds one of its levels",
            )
            .with_hint("run it again, or leave out [expect.convergence] and [adapt]"));
        }
        let (run, cp) = self.resume_from.clone().unwrap_or_default();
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
        for id in ids.iter().copied() {
            let o = self
                .eng
                .with_store_ctx("restore", move |st, ctx| st.get(ctx, id).map_err(store_err))?;
            let v = fem_assembly::vector_from_pxf(&o).map_err(asm_err)?;
            if v.len() != sys.n() {
                return Err(ErrorObject::new(
                    codes::RESUME_PROBLEM_CHANGED,
                    format!(
                        "the checkpoint has {} dofs, the problem {}",
                        v.len(),
                        sys.n()
                    ),
                ));
            }
            states.push(v);
        }
        // Equal parts of the state are one object.
        for id in ids.into_iter().collect::<std::collections::BTreeSet<_>>() {
            let _ = self.eng.store().drop_ref(id);
        }
        self.see_points(&sys)?;
        self.eng.set_history_names(&l["histories"]);
        let old = std::fs::read(run.join("run.json")).unwrap_or_default();
        let old: Value = serde_json::from_slice(&old).unwrap_or_default();
        // `validated` is what older runs call it.
        if [&old["modules_tested"], &old["validated"]].contains(&&Value::Bool(false)) {
            self.unverified_start = Some(format!("the run {}", run.display()));
        }
        let t = l["t"].as_f64().unwrap_or(0.0);
        self.earlier_outputs(&sys, &run.join("results.h5"), (t, step))?;
        self.steps = step;
        let modules = l["modules"].as_array().cloned().unwrap_or_default();
        self.saved_modules = (cp.clone(), modules);
        tracing::info!(target: "plan", checkpoint = %cp.display(), step, "resumed");
        self.stats
            .insert("resumed_from", json!(cp.display().to_string()));
        if let Some(n) = l["newton_iterations"].as_u64() {
            self.stats.insert("newton_iterations", json!(n));
        }
        let energy = l["energy"]
            .as_array()
            .map(|x| (x[0].as_f64(), x[1].as_f64()));
        // The outputs may be others now, and the end.
        let times = self.times.as_ref().expect("transient");
        let tol = time_tolerance(times.start, times.end);
        let next_out = times.outputs.iter().take_while(|o| **o <= t + tol).count();
        self.start_loop(Start {
            states,
            t,
            dt: l["dt"].as_f64().unwrap_or(0.0),
            next_out,
            energy: energy.and_then(|(e, d)| e.zip(d)),
        })
    }

    /// The outputs of an earlier run up to a time and step are due again here.
    fn earlier_outputs(&mut self, sys: &System, file: &Path, until: (f64, u64)) -> Res<()> {
        let (end, step) = until;
        let tol = self.times.as_ref();
        let tol = tol.map_or(0.0, |t| time_tolerance(t.start, t.end));
        if !file.exists() {
            self.host.warn(ErrorObject::new(
                warnings::STORE_RESUME_OUTPUTS,
                "the run resumed from ended without results.h5; its earlier outputs are missing here",
            ));
            return Ok(());
        }
        let names = match fem_pxf::hdf5::names(file) {
            Ok(n) => n,
            // It was killed while it wrote there. The state is elsewhere.
            Err(e) => {
                let m = format!(
                    "{} cannot be read ({e}); the outputs of the run resumed from are missing here",
                    file.display()
                );
                self.host
                    .warn(ErrorObject::new(warnings::STORE_RESUME_OUTPUTS, m));
                return Ok(());
            }
        };
        let path: Arc<Path> = file.into();
        for n in 0.. {
            let mut fields = sys.fields.iter().map(|f| format!("{}_{n:06}", f.def.name));
            if !fields.clone().all(|f| names.contains(&f)) {
                break;
            }
            let first = fields.next().unwrap_or_default();
            let o =
                fem_pxf::hdf5::read_named(file, Some(&first), &self.eng.alloc).map_err(pxf_err)?;
            let t = o.meta()["t"].as_f64().unwrap_or(0.0);
            let s = o.meta()["step"].as_u64().unwrap_or(0);
            // One of a step before the checkpoint may stand for a time after
            // it: this run comes to that time itself.
            let asked = o.meta()["t_requested"].as_f64();
            if s > step || asked.is_some_and(|a| a > end + tol) {
                break;
            }
            let due = Due::file(&path, n, t, s);
            self.due.push(match asked {
                Some(a) => due.asked(a),
                None => due,
            });
        }
        Ok(())
    }
}
