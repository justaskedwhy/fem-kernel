//! Phase 5, Graph: the task and resource graph of the run (D-058), its
//! graph order (deterministic, by id) and the next-use ticks given to
//! fem-store as spill hints (D-079). plan.json is its JSON form.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::lower::Forms;
use crate::resolve::{Pipeline, Times};

/// What a node does.
#[derive(Clone, Debug, PartialEq)]
pub enum NodeKind {
    /// Kernel work on the compute pool.
    Kernel,
    /// A module call through fem-host.
    Call {
        /// Slot.
        slot: String,
        /// Operation.
        method: String,
    },
    /// A loop whose control is a module or a kernel default.
    Loop {
        /// Who decides: continue, step size, stop.
        control: String,
        /// The body, in order.
        body: Vec<Node>,
    },
}

/// One task.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// Id = position in graph order.
    pub id: u32,
    /// Short name.
    pub name: String,
    /// Stage.
    pub stage: &'static str,
    /// Kind.
    pub kind: NodeKind,
    /// Resources read.
    pub reads: Vec<String>,
    /// Resources written.
    pub writes: Vec<String>,
}

/// The task graph.
#[derive(Clone, Debug, Default)]
pub struct TaskGraph {
    /// Nodes in graph order.
    pub nodes: Vec<Node>,
    /// Data dependencies (from, to).
    pub edges: Vec<(u32, u32)>,
    /// Resource -> ticks (node ids) at which it is used.
    pub uses: BTreeMap<String, Vec<u32>>,
}

impl TaskGraph {
    fn push(
        &mut self,
        name: &str,
        stage: &'static str,
        kind: NodeKind,
        reads: &[&str],
        writes: &[&str],
    ) {
        let id = self.nodes.len() as u32;
        self.nodes.push(Node {
            id,
            name: name.into(),
            stage,
            kind,
            reads: reads.iter().map(|s| s.to_string()).collect(),
            writes: writes.iter().map(|s| s.to_string()).collect(),
        });
    }

    fn finish(&mut self) {
        // Edges: the last writer of each resource before a reader.
        let mut last: BTreeMap<String, u32> = BTreeMap::new();
        for n in &self.nodes {
            for r in &n.reads {
                if let Some(&w) = last.get(r) {
                    self.edges.push((w, n.id));
                }
                self.uses.entry(r.clone()).or_default().push(n.id);
            }
            for w in &n.writes {
                last.insert(w.clone(), n.id);
                self.uses.entry(w.clone()).or_default().push(n.id);
            }
        }
        self.edges.sort();
        self.edges.dedup();
    }

    /// The next tick after `now` at which `res` is used.
    pub fn next_use(&self, res: &str, now: u32) -> Option<u32> {
        self.uses.get(res)?.iter().copied().find(|&t| t > now)
    }
}

/// The graph of a run.
pub fn build(pipe: &Pipeline, forms: &Forms, times: Option<&Times>) -> TaskGraph {
    let mut g = TaskGraph::default();
    g.push(
        "generate",
        "mesh",
        NodeKind::Call {
            slot: "mesher".into(),
            method: "generate".into(),
        },
        &["geometry"],
        &["mesh"],
    );
    g.push(
        "topology",
        "mesh",
        NodeKind::Kernel,
        &["mesh"],
        &["topology"],
    );
    g.push(
        "space",
        "function_space",
        NodeKind::Kernel,
        &["topology"],
        &["space", "dofmap"],
    );
    g.push(
        "constraints",
        "bc",
        NodeKind::Kernel,
        &["space"],
        &["constraints"],
    );
    g.push(
        "kernels",
        "local_forms",
        NodeKind::Kernel,
        &["space"],
        &["kernels"],
    );
    g.push(
        "plans",
        "assemble",
        NodeKind::Kernel,
        &["space", "constraints", "kernels"],
        &["plans", "pattern"],
    );
    match (&pipe.integrator, times) {
        (Some(i), Some(_)) => {
            g.push(
                "initial",
                "solve",
                NodeKind::Kernel,
                &["space", "constraints"],
                &["state"],
            );
            g.push(
                "init",
                "solve",
                NodeKind::Call {
                    slot: i.slot.clone(),
                    method: "init".into(),
                },
                &["time_system"],
                &[],
            );
            let body = vec![
                Node {
                    id: 0,
                    name: "step".into(),
                    stage: "solve",
                    kind: NodeKind::Call {
                        slot: i.slot.clone(),
                        method: "step".into(),
                    },
                    reads: vec!["state".into(), "pattern".into(), "plans".into()],
                    writes: vec!["state_new".into()],
                },
                Node {
                    id: 1,
                    name: "commit".into(),
                    stage: "solve",
                    kind: NodeKind::Kernel,
                    reads: vec!["state_new".into()],
                    writes: vec!["state".into()],
                },
                Node {
                    id: 2,
                    name: "output".into(),
                    stage: "write",
                    kind: NodeKind::Kernel,
                    reads: vec!["state".into()],
                    writes: vec!["outputs".into()],
                },
                Node {
                    id: 3,
                    name: "checkpoint".into(),
                    stage: "write",
                    kind: NodeKind::Kernel,
                    reads: vec!["state".into()],
                    writes: vec!["checkpoint".into()],
                },
            ];
            g.push(
                "time_loop",
                "solve",
                NodeKind::Loop {
                    control: i.record.label(),
                    body,
                },
                &["state", "pattern", "plans"],
                &["state", "outputs"],
            );
        }
        _ => {
            let _ = forms;
            let body = vec![
                Node {
                    id: 0,
                    name: "residual".into(),
                    stage: "assemble",
                    kind: NodeKind::Kernel,
                    reads: vec!["state".into(), "plans".into()],
                    writes: vec!["residual".into()],
                },
                Node {
                    id: 1,
                    name: "jacobian".into(),
                    stage: "assemble",
                    kind: NodeKind::Kernel,
                    reads: vec!["state".into(), "pattern".into()],
                    writes: vec!["jacobian".into()],
                },
                Node {
                    id: 2,
                    name: "solve".into(),
                    stage: "solve",
                    kind: NodeKind::Call {
                        slot: "linalg.default".into(),
                        method: "setup+solve".into(),
                    },
                    reads: vec!["jacobian".into(), "residual".into()],
                    writes: vec!["state".into()],
                },
            ];
            g.push(
                "newton",
                "solve",
                NodeKind::Loop {
                    control: "kernel Newton (D-101)".into(),
                    body,
                },
                &["plans", "pattern"],
                &["state"],
            );
            g.push(
                "output",
                "write",
                NodeKind::Kernel,
                &["state"],
                &["outputs"],
            );
        }
    }
    g.push(
        "report",
        "write",
        NodeKind::Kernel,
        &["outputs"],
        &["results.h5"],
    );
    g.finish();
    g
}

fn node_json(n: &Node) -> Value {
    let mut v = json!({
        "id": n.id, "name": n.name, "stage": n.stage,
        "reads": n.reads, "writes": n.writes,
    });
    match &n.kind {
        NodeKind::Kernel => v["kind"] = json!("kernel"),
        NodeKind::Call { slot, method } => {
            v["kind"] = json!("call");
            v["slot"] = json!(slot);
            v["method"] = json!(method);
        }
        NodeKind::Loop { control, body } => {
            v["kind"] = json!("loop");
            v["control"] = json!(control);
            v["body"] = Value::Array(body.iter().map(node_json).collect());
        }
    }
    v
}

/// The graph as JSON, for plan.json.
pub fn to_json(g: &TaskGraph) -> Value {
    json!({
        "nodes": g.nodes.iter().map(node_json).collect::<Vec<_>>(),
        "edges": g.edges,
        "uses": g.uses,
    })
}
