//! Checkpoints of the time loop, and going on from one (D-099).

use std::path::PathBuf;

use super::solve::Start;
use super::*;
use crate::sched::Flow;
use fem_plan::resolve::time_tolerance;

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
        let dir = self.folder.path("checkpoints");
        let dir = dir.join(format!("step_{:06}", self.steps));
        let modules = self.save_modules(&dir);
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
            "states": numbers, "histories": self.eng.history_names(), "modules": modules});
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
    pub(super) fn resume(&mut self) -> Res<Flow> {
        let sys = self.eng.system()?;
        if self.level_count() > 1 {
            return Err(ErrorObject::new(
                codes::PLAN_NOT_SUPPORTED,
                "resuming a convergence study or an adaptive run is not supported yet: a checkpoint holds one of its levels",
            )
            .with_hint("run it again, or leave out [expect.convergence] and [adapt]"));
        }
        let from = self.opts.resume.clone().unwrap_or_default();
        let (run, cp) = self.find_checkpoint(&from)?;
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
        self.start_loop(Start {
            states,
            t,
            dt: l["dt"].as_f64().unwrap_or(0.0),
            next_out: l["next_out"].as_u64().unwrap_or(1) as usize,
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
        let names = fem_pxf::hdf5::names(file).map_err(pxf_err)?;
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
