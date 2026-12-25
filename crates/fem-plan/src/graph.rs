//! Phase 5, Graph: the run as a flowchart (D-058, D-131). One box per
//! pipeline slot and kernel stage, in graph order; arrows only point
//! forward, and every branch is decided here: the graph has only the boxes
//! this problem needs. fem-exec runs from it and from nothing else, and
//! plan.json shows it.
//!
//! Edges follow from what the boxes read and write; `uses` gives the next
//! use of every object for the spill hints (D-079); grants are the cores
//! of each box (D-091).

use std::collections::{BTreeMap, BTreeSet};

use fem_host::Tier;
use serde_json::{Value, json};

use crate::expect::{Adapt, Study, Vary};
use crate::lower::Forms;
use crate::resolve::{Pipeline, SlotUse, SpanUse, Times};

/// The linalg slot of the kernel's own solves.
const LINALG: &str = "default";

/// Who decides whether a loop goes on.
#[derive(Clone, Debug, PartialEq)]
pub enum Control {
    /// A module: the time integrator says dt and accepts or rejects the
    /// step (D-103); fem-exec stops at the end time.
    Module {
        /// Its slot.
        slot: String,
    },
    /// The kernel's Newton iteration (D-101).
    Newton,
    /// The levels of a convergence study.
    StudyLevels,
    /// The steps of a problem without time derivatives.
    LoadSteps,
    /// The meshes of `[adapt]`: solve, estimate, refine, back to the
    /// function space.
    Adapt,
}

/// How often a checkpoint is due.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Every {
    /// Every n steps.
    Steps(u64),
    /// Every so much time.
    Time(f64),
}

/// When a box runs; without a guard, always.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Guard {
    /// When the iteration reached output times; the box handles each.
    OutputTimes,
    /// When a checkpoint is due.
    CheckpointEvery(Every),
    /// On every level of a study or of `[adapt]` but the first.
    NextLevels,
    /// On the last level, whose outputs are the run's.
    LastLevel,
}

/// What a node does.
#[derive(Clone, Debug, PartialEq)]
pub enum NodeKind {
    /// Kernel work; the name says which.
    Kernel,
    /// A module call through fem-host.
    Call {
        /// Slot.
        slot: String,
        /// Operation.
        method: String,
    },
    /// Several stages one module does in place (D-014).
    Span {
        /// Slot.
        slot: String,
    },
    /// Repeats its body.
    Loop {
        /// Who decides whether to go on.
        control: Control,
        /// The body.
        body: TaskGraph,
        /// Its state can be checkpointed after an iteration (the time
        /// loop, D-099).
        checkpoint: bool,
    },
}

/// Position in graph order, one number per loop level: `6.1.2`.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct NodeId(pub Vec<u32>);

impl std::fmt::Display for NodeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let parts: Vec<String> = self.0.iter().map(u32::to_string).collect();
        f.write_str(&parts.join("."))
    }
}

/// One box.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// Place in graph order.
    pub id: NodeId,
    /// Short name.
    pub name: String,
    /// Stage.
    pub stage: &'static str,
    /// Kind.
    pub kind: NodeKind,
    /// Objects read.
    pub reads: Vec<String>,
    /// Objects written.
    pub writes: Vec<String>,
    /// Cores.
    pub grant: usize,
    /// Memory it is expected to need, when known.
    pub bytes: Option<u64>,
    /// All of these must hold for the box to run.
    pub when: Vec<Guard>,
}

impl Node {
    /// A box without a guard; its graph gives it an id and a grant.
    pub fn new(
        name: &str,
        stage: &'static str,
        kind: NodeKind,
        reads: &[&str],
        writes: &[&str],
    ) -> Node {
        let own = |l: &[&str]| l.iter().map(|s| s.to_string()).collect();
        Node {
            id: NodeId::default(),
            name: name.into(),
            stage,
            kind,
            reads: own(reads),
            writes: own(writes),
            grant: 1,
            bytes: None,
            when: vec![],
        }
    }
}

/// The boxes of the run, or of one loop.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TaskGraph {
    /// Nodes in graph order.
    pub nodes: Vec<Node>,
    /// Which node (by position) must be done before which.
    pub edges: Vec<(u32, u32)>,
    /// Object -> the nodes that need it, ascending.
    pub uses: BTreeMap<String, Vec<u32>>,
}

/// What the graph depends on.
#[derive(Copy, Clone, Debug)]
pub struct Inputs<'a> {
    /// The modules.
    pub pipe: &'a Pipeline,
    /// The lowered forms.
    pub forms: &'a Forms,
    /// The time axis.
    pub times: Option<&'a Times>,
    /// The convergence study.
    pub study: Option<&'a Study>,
    /// The adaptive refinement.
    pub adapt: Option<&'a Adapt>,
    /// The run goes on from a checkpoint.
    pub resume: bool,
    /// Cores to grant.
    pub cores: usize,
}

impl TaskGraph {
    /// The graph of these boxes, in this order, for a run on `cores` cores.
    pub fn of(nodes: Vec<Node>, cores: usize) -> TaskGraph {
        let mut g = TaskGraph {
            nodes,
            ..TaskGraph::default()
        };
        g.finish(&NodeId::default(), cores);
        g
    }

    fn push(
        &mut self,
        name: &str,
        stage: &'static str,
        kind: NodeKind,
        reads: &[&str],
        writes: &[&str],
        when: &[Guard],
    ) {
        let mut n = Node::new(name, stage, kind, reads, writes);
        n.when = when.to_vec();
        self.nodes.push(n);
    }

    /// A module in place of several stages.
    fn span(&mut self, s: &SpanUse, reads: &[&str], writes: &[&str]) {
        let kind = NodeKind::Span {
            slot: s.slot.slot.clone(),
        };
        self.push(&s.slot.slot, s.slot.stage, kind, reads, writes, &[]);
    }

    fn kernel(&mut self, name: &str, stage: &'static str, reads: &[&str], writes: &[&str]) {
        self.push(name, stage, NodeKind::Kernel, reads, writes, &[]);
    }

    fn call(&mut self, u: &SlotUse, method: &str, reads: &[&str], writes: &[&str], w: &[Guard]) {
        let kind = NodeKind::Call {
            slot: u.slot.clone(),
            method: method.into(),
        };
        self.push(method, u.stage, kind, reads, writes, w);
    }

    /// A loop; it reads what its body needs from outside and writes what
    /// its body writes.
    fn repeat(&mut self, name: &str, stage: &'static str, control: Control, body: TaskGraph) {
        let (mut reads, mut writes) = (Vec::new(), BTreeSet::new());
        for n in &body.nodes {
            for r in &n.reads {
                if !writes.contains(r) && !reads.contains(r) {
                    reads.push(r.clone());
                }
            }
            writes.extend(n.writes.iter().cloned());
        }
        let checkpoint = matches!(control, Control::Module { .. });
        let kind = NodeKind::Loop {
            control,
            body,
            checkpoint,
        };
        self.push(name, stage, kind, &[], &[], &[]);
        let n = self.nodes.last_mut().expect("just pushed");
        n.reads = reads;
        n.writes = writes.into_iter().collect();
    }

    /// Ids, edges, uses and grants, here and in the loops.
    fn finish(&mut self, at: &NodeId, cores: usize) {
        // The last writer of each object, and who read it since.
        let mut last: BTreeMap<String, (Option<u32>, Vec<u32>)> = BTreeMap::new();
        let mut edges = BTreeSet::new();
        for (i, n) in self.nodes.iter_mut().enumerate() {
            let i = i as u32;
            n.id = at.clone();
            n.id.0.push(i);
            if let NodeKind::Loop { body, .. } = &mut n.kind {
                body.finish(&n.id, cores);
            }
            for r in &n.reads {
                let (writer, readers) = last.entry(r.clone()).or_default();
                edges.extend(writer.map(|w| (w, i)));
                readers.push(i);
            }
            for w in &n.writes {
                // A new value waits for those who read the old one.
                let (writer, readers) = last.entry(w.clone()).or_default();
                edges.extend(writer.iter().chain(&*readers).map(|&b| (b, i)));
                (*writer, *readers) = (Some(i), vec![]);
            }
            for r in &n.reads {
                self.uses.entry(r.clone()).or_default().push(i);
            }
        }
        self.edges = edges.into_iter().filter(|(a, b)| a != b).collect();
        // Kernel boxes that can run at the same time share the cores.
        let mut from = 0;
        while from < self.nodes.len() {
            let mut to = from + 1;
            let kernel = |k: usize| self.nodes[k].kind == NodeKind::Kernel;
            if kernel(from) {
                let free = |k: usize| !self.before(k).any(|b| b >= from);
                while to < self.nodes.len() && kernel(to) && free(to) {
                    to += 1;
                }
            }
            let n = to - from;
            for (k, node) in self.nodes[from..to].iter_mut().enumerate() {
                node.grant = (cores / n + usize::from(k < cores % n)).max(1);
            }
            from = to;
        }
    }

    /// The nodes that must be done before node `i`.
    pub fn before(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        let to = i as u32;
        let e = self.edges.iter().filter(move |e| e.1 == to);
        e.map(|e| e.0 as usize)
    }

    /// The next node after `now` that needs `object`.
    pub fn next_use(&self, object: &str, now: u32) -> Option<u32> {
        self.uses.get(object)?.iter().copied().find(|&t| t > now)
    }

    /// The first node that needs `object`.
    pub fn first_use(&self, object: &str) -> Option<u32> {
        self.uses.get(object)?.first().copied()
    }

    /// The objects that a module in another process reads: they are made in
    /// shared memory, so that no call has to copy them (D-055). `tier` says
    /// how the module of a slot will be called.
    pub fn shared(&self, tier: &dyn Fn(&str) -> Option<Tier>) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for n in self.walk() {
            if let NodeKind::Call { slot, .. } | NodeKind::Span { slot } = &n.kind {
                if tier(slot) == Some(Tier::T1) {
                    out.extend(n.reads.iter().cloned());
                }
            }
        }
        out
    }

    /// Every node, those of the loops after their loop.
    pub fn walk(&self) -> Vec<&Node> {
        let mut out = Vec::new();
        for n in &self.nodes {
            out.push(n);
            if let NodeKind::Loop { body, .. } = &n.kind {
                out.extend(body.walk());
            }
        }
        out
    }
}

/// The graph of a run.
pub fn build(i: &Inputs<'_>) -> TaskGraph {
    let mut g = TaskGraph::default();
    let p = i.pipe;
    if let Some(m) = &p.mesher {
        g.call(m, "generate", &["geometry"], &["mesh"], &[]);
    }
    for s in p.spans.iter().filter(|s| !s.replaces("solve")) {
        let from = if s.replaces("mesh") {
            "geometry"
        } else {
            "mesh"
        };
        g.span(s, &[from], &["mesh"]);
    }
    for t in &p.transforms {
        g.call(t, "apply", &["mesh"], &["mesh"], &[]);
    }
    match (i.study, i.adapt) {
        (_, Some(_)) => {
            let mut b = TaskGraph::default();
            if let Some(r) = &p.refine {
                let next = [Guard::NextLevels];
                let from = ["mesh", "indicator", "state"];
                b.call(r, "apply", &from, &["mesh", "moved"], &next);
            }
            level(&mut b, i);
            g.repeat("adapt", "mesh_transform", Control::Adapt, b);
        }
        (None, None) => level(&mut g, i),
        (Some(s), None) => {
            let mut b = TaskGraph::default();
            let next = [Guard::NextLevels];
            match (s.vary, &p.refine) {
                (Vary::Dt, _) => {
                    b.push("halve_dt", "solve", NodeKind::Kernel, &[], &["dt"], &next);
                }
                (_, Some(r)) => b.call(r, "apply", &["mesh"], &["mesh"], &next),
                // Reported by `resolve`.
                (_, None) => {}
            }
            level(&mut b, i);
            g.repeat("levels", "solve", Control::StudyLevels, b);
        }
    }
    g.kernel("report", "write", &["outputs", "levels"], &["results.h5"]);
    TaskGraph::of(g.nodes, i.cores)
}

/// From the mesh to the measured solution: everything a study repeats.
fn level(g: &mut TaskGraph, i: &Inputs<'_>) {
    if let Some(s) = i.pipe.solver() {
        return solved(g, i, s);
    }
    g.kernel("relower", "problem", &["mesh"], &["forms"]);
    let mut elements = vec!["forms".to_string()];
    let mut rules = Vec::new();
    for f in &i.forms.fields {
        let slots = i.pipe.spaces.get(&f.name);
        if let Some(u) = slots.and_then(|s| s.element.as_ref()) {
            let out = format!("element.{}", f.name);
            g.call(u, "describe", &["forms"], &[&out], &[]);
            elements.push(out);
        }
        if let Some(u) = slots.and_then(|s| s.quadrature.as_ref()) {
            let out = format!("rules.{}", f.name);
            g.call(u, "rule", &["forms"], &[&out], &[]);
            rules.push(out);
        }
    }
    for f in &i.forms.points {
        let slots = i.pipe.spaces.get(&f.name);
        if let Some(u) = slots.and_then(|s| s.quadrature.as_ref()) {
            let out = format!("rules.{}", f.name);
            g.call(u, "rule", &["forms"], &[&out], &[]);
            rules.push(out);
        }
    }
    g.kernel("topology", "mesh", &strs(&elements), &["topology"]);
    let mut spaces = Vec::new();
    for f in &i.forms.fields {
        let own = format!("element.{}", f.name);
        let mut reads = vec!["topology"];
        reads.extend(elements.contains(&own).then_some(own.as_str()));
        let out = format!("space.{}", f.name);
        let slots = i.pipe.spaces.get(&f.name);
        match slots.and_then(|s| s.function_space.as_ref()) {
            Some(u) => g.call(u, "build", &reads, &[&out], &[]),
            None => g.kernel(&out, "function_space", &reads, &[&out]),
        }
        spaces.push(out);
    }
    let mut held = spaces.clone();
    for u in &i.pipe.bcs {
        g.call(u, "values", &strs(&spaces), &[&u.slot], &[]);
        held.push(u.slot.clone());
    }
    g.kernel("constraints", "bc", &strs(&held), &["constraints"]);
    let mut reads = strs(&spaces);
    reads.push("forms");
    g.kernel("kernels", "local_forms", &reads, &["kernels"]);
    let mut reads = strs(&spaces);
    reads.extend(["constraints", "kernels"]);
    reads.extend(strs(&rules));
    g.kernel("plans", "assemble", &reads, &["plans", "pattern"]);
    if let Some(u) = &i.pipe.form_compiler {
        g.call(u, "compile", &["plans", "kernels"], &["plans"], &[]);
    }
    let system = ["plans", "pattern"];
    match (i.forms.transient(), i.times) {
        (true, Some(t)) => time_loop(g, i, t),
        (true, None) => {
            g.kernel("eigen_matrices", "assemble", &system, &["matrices"]);
            if let Some(u) = i.pipe.linalg.get("eigen") {
                g.call(u, "eigen", &["matrices"], &["modes"], &[]);
            }
            let out = ["state", "solution"];
            g.kernel("commit_modes", "solve", &["modes"], &out);
            outputs(g, i, &[]);
        }
        (false, Some(_)) => {
            let out = ["state", "solution"];
            g.kernel("load_start", "solve", &system, &out);
            outputs(g, i, &[]);
            let mut b = TaskGraph::default();
            b.kernel("next_load", "solve", &["state"], &["state", "load"]);
            newton(&mut b, i);
            b.kernel("commit_load", "solve", &["state", "load"], &["solution"]);
            outputs(&mut b, i, &[Guard::OutputTimes]);
            g.repeat("load_steps", "solve", Control::LoadSteps, b);
        }
        (false, None) => {
            let from = ["plans", "pattern", "moved"];
            let n = if i.adapt.is_some() { 3 } else { 2 };
            g.kernel("guess", "solve", &from[..n], &["state", "load"]);
            newton(g, i);
            g.kernel(
                "commit_solution",
                "solve",
                &["state", "load"],
                &["solution"],
            );
            outputs(g, i, &[]);
        }
    }
    g.kernel("measure", "postprocess", &["state", "derived"], &["levels"]);
}

/// The same with a module that does the solve and what comes before it.
/// The spaces are those of its mesh, for the stages after it.
fn solved(g: &mut TaskGraph, i: &Inputs<'_>, s: &SpanUse) {
    let first = s.replaces("mesh") && i.study.is_none() && i.adapt.is_none();
    let from = if first { "geometry" } else { "mesh" };
    match s.replaces("mesh_transform") {
        true => g.span(s, &[from], &["mesh", "solved"]),
        false => g.span(s, &[from], &["solved"]),
    }
    g.kernel("relower", "problem", &["mesh"], &["forms"]);
    g.kernel("topology", "mesh", &["forms"], &["topology"]);
    let mut reads = vec!["solved".to_string()];
    for f in &i.forms.fields {
        let out = format!("space.{}", f.name);
        g.kernel(&out, "function_space", &["topology"], &[&out]);
        reads.push(out);
    }
    let out = ["state", "solution"];
    g.kernel("commit_solved", "solve", &strs(&reads), &out);
    outputs(g, i, &[]);
    g.kernel("measure", "postprocess", &["state", "derived"], &["levels"]);
}

fn time_loop(g: &mut TaskGraph, i: &Inputs<'_>, t: &Times) {
    let start = if i.resume { "resume" } else { "initial" };
    let system = ["plans", "pattern"];
    g.kernel(start, "solve", &system, &["state", "solution"]);
    outputs(g, i, &[]);
    // `resolve` reports a missing integrator.
    let Some(u) = &i.pipe.integrator else {
        return;
    };
    g.call(u, "init", &["plans", "state"], &["integrator"], &[]);
    if i.resume {
        let own = ["integrator"];
        g.kernel("restore", "solve", &own, &own);
    }
    let mut b = TaskGraph::default();
    let reads = ["state", "dt", "integrator", "plans", "pattern"];
    b.call(u, "step", &reads, &["state_new", "integrator"], &[]);
    let out = ["state", "dt", "solution"];
    b.kernel("commit_step", "solve", &["state_new", "state", "dt"], &out);
    outputs(&mut b, i, &[Guard::OutputTimes]);
    let every = t.checkpoint_steps.map(Every::Steps);
    if let Some(e) = every.or(t.checkpoint_every.map(Every::Time)) {
        b.push(
            "checkpoint",
            "write",
            NodeKind::Kernel,
            &["state", "dt", "integrator"],
            &["checkpoint"],
            &[Guard::CheckpointEvery(e)],
        );
    }
    let control = Control::Module {
        slot: u.slot.clone(),
    };
    g.repeat("time_loop", "solve", control, b);
}

/// The solve of a stationary form at one time: once for a linear one
/// (D-152), else Newton's method on the whole form (D-101).
fn newton(g: &mut TaskGraph, i: &Inputs<'_>) {
    if i.forms.linear {
        // One after the other, as in the loop: the matrix is most of the
        // work and gets all the cores.
        let from = ["state", "load", "plans", "pattern", "residual"];
        g.kernel("residual", "assemble", &from[..3], &["residual"]);
        g.kernel("jacobian", "assemble", &from, &["jacobian"]);
        if let Some(u) = i.pipe.linalg.get(LINALG) {
            let reads = ["state", "jacobian", "residual"];
            g.call(u, "solve", &reads, &["state"], &[]);
        }
        return;
    }
    let mut b = TaskGraph::default();
    b.kernel(
        "residual",
        "assemble",
        &["state", "load", "plans"],
        &["residual", "converged"],
    );
    b.kernel(
        "jacobian",
        "assemble",
        &["state", "load", "converged", "plans", "pattern"],
        &["jacobian"],
    );
    if let Some(u) = i.pipe.linalg.get(LINALG) {
        let reads = ["state", "jacobian", "residual"];
        b.call(u, "solve", &reads, &["state"], &[]);
    }
    g.repeat("newton", "solve", Control::Newton, b);
}

/// From a solution to the store, the postprocessors and the writers.
fn outputs(g: &mut TaskGraph, i: &Inputs<'_>, when: &[Guard]) {
    let k = NodeKind::Kernel;
    let out = ["fields", "outputs"];
    g.push("output", "write", k.clone(), &["solution"], &out, when);
    for u in &i.pipe.postprocessors {
        let out = ["derived", "outputs", "indicator"];
        let some = i.adapt.is_some_and(|a| a.slot == u.slot);
        let n = if some { 3 } else { 2 };
        g.call(u, "run", &["fields", "mesh"], &out[..n], when);
    }
    if i.pipe.writers.is_empty() {
        return;
    }
    let mut when = when.to_vec();
    if i.study.is_some() || i.adapt.is_some() {
        when.push(Guard::LastLevel);
    }
    let out = ["node_fields", "output_mesh", "outputs"];
    let from = ["fields", "derived", "mesh"];
    g.push("node_fields", "write", k, &from, &out, &when);
    for u in &i.pipe.writers {
        g.call(
            u,
            "write",
            &["node_fields", "derived", "output_mesh"],
            &["files", "output_mesh"],
            &when,
        );
    }
}

fn strs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

fn guard_json(g: &Guard) -> Value {
    match g {
        Guard::OutputTimes => json!("output_times"),
        Guard::CheckpointEvery(Every::Steps(n)) => json!({"checkpoint_every": {"steps": n}}),
        Guard::CheckpointEvery(Every::Time(t)) => json!({"checkpoint_every": {"time": t}}),
        Guard::NextLevels => json!("next_levels"),
        Guard::LastLevel => json!("last_level"),
    }
}

fn node_json(n: &Node) -> Value {
    let mut v = json!({
        "id": n.id.to_string(), "name": n.name, "stage": n.stage,
        "reads": n.reads, "writes": n.writes, "grant": n.grant,
    });
    if let Some(b) = n.bytes {
        v["bytes"] = json!(b);
    }
    if !n.when.is_empty() {
        v["when"] = n.when.iter().map(guard_json).collect();
    }
    match &n.kind {
        NodeKind::Kernel => v["kind"] = json!("kernel"),
        NodeKind::Call { slot, method } => {
            v["kind"] = json!("call");
            v["slot"] = json!(slot);
            v["method"] = json!(method);
        }
        NodeKind::Span { slot } => {
            v["kind"] = json!("span");
            v["slot"] = json!(slot);
        }
        NodeKind::Loop {
            control,
            body,
            checkpoint,
        } => {
            v["kind"] = json!("loop");
            v["control"] = match control {
                Control::Module { slot } => json!({"module": slot}),
                Control::Newton => json!("newton"),
                Control::StudyLevels => json!("study_levels"),
                Control::LoadSteps => json!("load_steps"),
                Control::Adapt => json!("adapt"),
            };
            v["checkpoint"] = json!(checkpoint);
            v["body"] = to_json(body);
        }
    }
    v
}

/// The graph as JSON, for plan.json; edges and uses name nodes by id.
pub fn to_json(g: &TaskGraph) -> Value {
    let id = |i: &u32| g.nodes[*i as usize].id.to_string();
    let edges: Vec<Value> = g.edges.iter().map(|(a, b)| json!([id(a), id(b)])).collect();
    let uses: BTreeMap<&String, Vec<String>> = g
        .uses
        .iter()
        .map(|(k, v)| (k, v.iter().map(id).collect()))
        .collect();
    json!({
        "nodes": g.nodes.iter().map(node_json).collect::<Vec<_>>(),
        "edges": edges,
        "uses": uses,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel(name: &str, reads: &[&str], writes: &[&str]) -> Node {
        Node::new(name, "solve", NodeKind::Kernel, reads, writes)
    }

    #[test]
    fn edges_follow_reads_and_writes() {
        let g = TaskGraph::of(
            vec![
                kernel("a", &[], &["x"]),
                kernel("b", &["x"], &["y"]),
                kernel("c", &["x"], &["z"]),
                // A new x waits for both readers of the old one.
                kernel("d", &[], &["x"]),
                kernel("e", &["x", "y"], &[]),
            ],
            4,
        );
        let want = [(0, 1), (0, 2), (0, 3), (1, 3), (1, 4), (2, 3), (3, 4)];
        assert_eq!(g.edges, want);
        assert_eq!(g.next_use("x", 0), Some(1));
        assert_eq!(g.next_use("y", 1), Some(4));
        assert_eq!(g.next_use("z", 2), None);
    }

    #[test]
    fn boxes_that_can_overlap_share_the_cores() {
        let nodes = || {
            vec![
                kernel("a", &[], &["x"]),
                kernel("b", &["x"], &["y"]),
                kernel("c", &["x"], &["z"]),
                kernel("d", &["y", "z"], &[]),
            ]
        };
        let grants = |cores| -> Vec<usize> {
            let g = TaskGraph::of(nodes(), cores);
            g.nodes.iter().map(|n| n.grant).collect()
        };
        assert_eq!(grants(5), [5, 3, 2, 5]);
        assert_eq!(grants(1), [1, 1, 1, 1]);
    }

    #[test]
    fn ids_in_loops_are_dotted() {
        let mut inner = TaskGraph::default();
        inner.kernel("r", "solve", &["u", "a"], &["r"]);
        inner.kernel("s", "solve", &["r"], &["u"]);
        let mut g = TaskGraph::default();
        g.kernel("a", "solve", &[], &["u", "a"]);
        g.repeat("newton", "solve", Control::Newton, inner);
        let g = TaskGraph::of(g.nodes, 2);
        let ids: Vec<String> = g.walk().iter().map(|n| n.id.to_string()).collect();
        assert_eq!(ids, ["0", "1", "1.0", "1.1"]);
        assert_eq!(g.nodes[1].reads, ["u", "a"]);
        assert_eq!(g.nodes[1].writes, ["r", "u"]);
        let v = to_json(&g);
        assert_eq!(v["nodes"][1]["control"], "newton");
        assert_eq!(v["nodes"][1]["body"]["edges"], json!([["1.0", "1.1"]]));
    }
}
