//! What the boxes of the graph do: names a function for each, and tells
//! the store when every object is needed next.

use std::time::Duration;

use fem_plan::graph::{Control, Every, Guard, Node, NodeId, NodeKind};
use fem_store::StageTick;

use super::*;
use crate::sched::{Flow, Frame, Stages, Work};

/// What a node of the graph cost, for the report.
#[derive(Clone, Debug)]
pub(super) struct NodeRuns {
    pub name: String,
    pub stage: &'static str,
    pub cores: usize,
    pub runs: u64,
    pub seconds: f64,
    /// Most memory of the budget in use while it ran.
    pub peak: u64,
    /// Bytes that went to modules and came back.
    pub moved: (u64, u64),
}

/// A node that runs now: its peak so far, and what had moved before.
#[derive(Debug)]
pub(super) struct Running {
    id: NodeId,
    peak: u64,
    moved: (u64, u64),
}

/// Every output so far; read by the report only.
pub(super) const OUTPUTS: &str = "outputs";

impl Stages for Run {
    fn begin(&mut self, node: &Node) -> Res<Work<Run>> {
        let missing = || {
            let m = format!("no work for the node {} ({})", node.id, node.name);
            ErrorObject::new(codes::PLAN_PROBLEM, m)
        };
        if let NodeKind::Call { slot, method } = &node.kind {
            let u = self.pipe.uses().into_iter().find(|u| u.slot == *slot);
            let u = u.cloned().ok_or_else(missing)?;
            return Ok(match method.as_str() {
                "generate" => Work::here(move |r: &mut Run| r.generate(&u)),
                "apply" => Work::here(move |r: &mut Run| r.transform(&u)),
                "describe" => Work::here(move |r: &mut Run| r.element_module(&u)),
                "rule" => Work::here(move |r: &mut Run| r.quadrature_module(&u)),
                "build" => return self.space_module(&u),
                "values" => return self.bc_module(&u),
                "compile" => return self.compile(&u),
                "init" => Work::here(move |r: &mut Run| r.init_integrator(&u)),
                "step" => Work::here(move |r: &mut Run| r.step(&u)),
                "eigen" => Work::here(move |r: &mut Run| r.eigen(&u)),
                "solve" => Work::here(move |r: &mut Run| r.newton_update(&u)),
                "run" => Work::here(move |r: &mut Run| r.postprocess(&u)),
                "write" => Work::here(move |r: &mut Run| r.write_files(&u)),
                _ => return Err(missing()),
            });
        }
        if let NodeKind::Span { slot } = &node.kind {
            let s = self.pipe.spans.iter().find(|s| s.slot.slot == *slot);
            let s = s.cloned().ok_or_else(missing)?;
            return Ok(Work::here(move |r: &mut Run| r.span(&s)));
        }
        if let Some(f) = node.name.strip_prefix("space.") {
            return self.space(f, None);
        }
        Ok(match node.name.as_str() {
            "relower" => Work::here(Run::relower),
            "topology" => return self.topology(),
            "constraints" => self.constraints(),
            "kernels" => return self.kernels(),
            "plans" => self.plans(),
            "halve_dt" => Work::here(Run::halve_dt),
            "initial" => Work::here(Run::initial),
            "resume" => Work::here(Run::resume),
            "restore" => Work::here(Run::restore),
            "commit_step" => Work::here(Run::commit_step),
            "checkpoint" => Work::here(Run::checkpoint_due),
            "load_start" => Work::here(Run::load_start),
            "next_load" => Work::here(Run::next_load),
            "commit_load" => Work::here(Run::commit_load),
            "guess" => Work::here(Run::guess),
            "commit_solution" => Work::here(Run::commit_solution),
            "residual" => return self.residual(),
            "jacobian" => return self.jacobian(),
            "eigen_matrices" => return self.eigen_matrices(),
            "commit_modes" => Work::here(Run::commit_modes),
            "output" => Work::here(Run::output),
            "node_fields" => Work::here(Run::node_fields),
            "commit_solved" => return self.commit_solved(),
            "measure" => Work::here(Run::measure),
            "report" => Work::here(Run::report),
            _ => return Err(missing()),
        })
    }

    /// The next module of the slot's `fallback` takes the node over. The
    /// linalg slots do that themselves (`Engine`), and an integrator that
    /// has begun to step has a state only it knows.
    fn failed(&mut self, node: &Node, why: ErrorObject) -> Res<()> {
        let slot = match &node.kind {
            NodeKind::Call { slot, method } if method != "step" => slot,
            NodeKind::Span { slot } => slot,
            _ => return Err(why),
        };
        if slot.starts_with("linalg.") || self.cancelled() > 0 {
            return Err(why);
        }
        let Some(u) = self.pipe.slot_mut(slot) else {
            return Err(why);
        };
        let old = u.record.label();
        crate::engine::next_module(&self.host, u, &old, why)?;
        self.started_slots.remove(slot);
        Ok(())
    }

    fn holds(&self, guard: &Guard) -> bool {
        match guard {
            Guard::OutputTimes => !self.due.is_empty() || !self.written.is_empty(),
            Guard::CheckpointEvery(e) => self.time.as_ref().is_some_and(|l| match *e {
                Every::Steps(n) => self.steps - l.last_checkpoint.1 >= n,
                Every::Time(dt) => l.t - l.last_checkpoint.0 >= dt - l.tol,
            }),
            Guard::NextLevels => self.level > 0,
            Guard::LastLevel => self.last_level(),
        }
    }

    fn enter(&mut self, node: &Node, control: &Control) -> Res<()> {
        match control {
            // The rest have what they need from the node before.
            Control::Newton => self.begin_newton(),
            Control::StudyLevels | Control::Adapt => {
                self.next_level = 0;
                Ok(())
            }
            Control::Module { .. } | Control::LoadSteps => {
                tracing::debug!(target: "plan", loop_ = %node.id, "loop begins");
                Ok(())
            }
        }
    }

    fn more(&mut self, control: &Control) -> Res<Flow> {
        match control {
            Control::Module { .. } => self.more_steps(),
            Control::LoadSteps => Ok(self.more_loads()),
            Control::StudyLevels | Control::Adapt => Ok(self.more_levels()),
            // The residual decides.
            Control::Newton => Ok(Flow::Next),
        }
    }

    fn leave(&mut self, control: &Control) -> Res<()> {
        match control {
            Control::Module { .. } => self.end_steps(),
            Control::LoadSteps | Control::StudyLevels => Ok(()),
            Control::Adapt => {
                self.end_adapt();
                Ok(())
            }
            Control::Newton => {
                self.end_newton();
                Ok(())
            }
        }
    }

    /// The first Ctrl-C lets the step in progress end, the second does not
    /// (D-092). The report is always written.
    fn over(&self, at: &Frame<'_>) -> Option<Status> {
        let stop = match self.cancelled() {
            0 => false,
            1 => !at.in_step(),
            _ => true,
        };
        (stop && at.node().name != REPORT).then_some(Status::Interrupted)
    }

    fn starts(&mut self, at: &Frame<'_>, now: u64) {
        let node = at.node();
        self.eng.set_grant(node.grant);
        self.note_peak();
        if let Some(w) = &self.watchdog {
            w.starts(&node.name, node.stage);
        }
        self.running.push(Running {
            id: node.id.clone(),
            peak: self.eng.store().budget().used(),
            moved: self.host.bytes_moved(),
        });
        let now = StageTick(now);
        let mut st = self.eng.store();
        st.set_tick(now);
        for id in self.used_by(node) {
            st.hint_next_use(id, Some(now));
        }
    }

    fn ended(&mut self, at: &Frame<'_>, now: u64, took: Duration) {
        let node = at.node();
        self.note_peak();
        if let Some(w) = &self.watchdog {
            w.look();
        }
        // A loop stays in the list while the nodes in it come and go.
        let at_start = self.running.iter().rposition(|r| r.id == node.id);
        let was = at_start.map(|k| self.running.remove(k));
        let now_moved = self.host.bytes_moved();
        let r = self.nodes.entry(node.id.clone()).or_insert(NodeRuns {
            name: node.name.clone(),
            stage: node.stage,
            cores: node.grant,
            runs: 0,
            seconds: 0.0,
            peak: 0,
            moved: (0, 0),
        });
        if let Some(w) = was {
            r.peak = r.peak.max(w.peak);
            r.moved.0 += now_moved.0 - w.moved.0;
            r.moved.1 += now_moved.1 - w.moved.1;
        }
        r.runs += 1;
        r.seconds += took.as_secs_f64();
        // When each object it used, and each it made, is needed again.
        let mut next: BTreeMap<ObjectId, Option<u64>> = BTreeMap::new();
        let report = at.next_use(OUTPUTS, now);
        next.extend(self.settled.drain(..).map(|id| (id, report)));
        for (name, ids) in &self.objects {
            if !node.reads.iter().chain(&node.writes).any(|x| x == name) {
                continue;
            }
            let t = at.next_use(name, now);
            for id in ids {
                let n = next.entry(*id).or_insert(None);
                *n = match (*n, t) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
            }
        }
        let mut st = self.eng.store();
        for (id, t) in next {
            st.hint_next_use(id, t.map(StageTick));
        }
    }
}

/// The last box.
pub(super) const REPORT: &str = "report";

impl Run {
    fn used_by(&self, node: &Node) -> Vec<ObjectId> {
        let of = |x: &String| self.objects.get(x.as_str()).into_iter().flatten().copied();
        node.reads.iter().chain(&node.writes).flat_map(of).collect()
    }

    /// `name` stands for these objects from now on. What it stood for
    /// before stays in the store for the report.
    pub(super) fn now_holds(&mut self, name: &'static str, ids: Vec<ObjectId>) {
        let old = self.objects.insert(name, ids).unwrap_or_default();
        self.settled.extend(old);
    }

    /// The memory in use since the last look counts for every node that runs.
    fn note_peak(&mut self) {
        let peak = self.eng.store().budget().take_window();
        for r in &mut self.running {
            r.peak = r.peak.max(peak);
        }
    }

    /// The nodes that ran, in graph order, for the report.
    pub(super) fn node_report(&self) -> Value {
        let one = |(id, r): (&NodeId, &NodeRuns)| {
            json!({"id": id.to_string(), "name": r.name, "stage": r.stage,
                   "cores": r.cores, "runs": r.runs, "seconds": r.seconds, "peak": r.peak,
                   "bytes_in": r.moved.0, "bytes_out": r.moved.1})
        };
        self.nodes.iter().map(one).collect()
    }
}
