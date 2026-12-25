//! The scheduler (D-052, D-131, LLD 13c): runs a [`TaskGraph`] and knows
//! nothing of what its boxes do.
//!
//! One thread, the caller's, starts the nodes in graph order, each when
//! everything before it is done. Kernel nodes that do not depend on each
//! other may be on the pool at the same time, as long as their grants fit
//! the core budget. What a node changes is applied on this thread, again
//! in graph order, so a run never depends on what finished first (D-054).

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use fem_ids::{ErrorCode, IdGen, TaskId};
use fem_plan::graph::{Control, Guard, Node, NodeKind, TaskGraph};
use fem_runtime::{Runtime, TaskCtx, TaskError, TaskHandle, TaskMode, TaskSpec};
use fem_schema::ErrorObject;

use crate::Status;
use crate::engine::Res;

/// What comes after a node.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Flow {
    /// The next node.
    Next,
    /// The next iteration of the innermost loop.
    EndIteration,
    /// What follows the innermost loop.
    EndLoop,
    /// The report: the run is over.
    Stop(Status),
}

/// The end of a node: puts its results in place, on the scheduler thread.
pub(crate) type Finish<S> = Box<dyn FnOnce(&mut S) -> Res<Flow> + Send>;

type Here<S> = Box<dyn FnOnce(&mut S) -> Res<Flow>>;
type OnPool<S> = Box<dyn FnOnce(&TaskCtx) -> Res<Finish<S>> + Send>;

/// The work of a node.
pub(crate) enum Work<S> {
    /// On the scheduler thread, with nothing else running: module calls,
    /// and kernel stages that make them or need the store.
    Here(Here<S>),
    /// One task on the pool; it sees only what it was given.
    Pool(OnPool<S>),
}

impl<S: 'static> Work<S> {
    /// Work on the scheduler thread.
    pub fn here(f: impl FnOnce(&mut S) -> Res<Flow> + 'static) -> Work<S> {
        Work::Here(Box::new(f))
    }

    /// `f` on the pool, then `done` with its result.
    pub fn pool<T: Send + 'static>(
        f: impl FnOnce(&TaskCtx) -> Res<T> + Send + 'static,
        done: impl FnOnce(&mut S, T) -> Res<Flow> + Send + 'static,
    ) -> Work<S> {
        Work::Pool(Box::new(move |ctx| {
            let v = f(ctx)?;
            Ok(Box::new(move |s: &mut S| done(s, v)) as Finish<S>)
        }))
    }
}

/// Where the scheduler is: a node, the loop it is in, and so on outwards.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Frame<'a> {
    /// The graph.
    pub graph: &'a TaskGraph,
    /// The node.
    pub at: usize,
    /// The loop this graph is the body of.
    pub control: Option<&'a Control>,
    /// The place of that loop.
    pub up: Option<&'a Frame<'a>>,
}

/// Uses after `k` enclosing loops are `k << FAR` ticks away and more: later
/// than any use inside the loops, however often they repeat.
const FAR: u32 = 40;

impl<'a> Frame<'a> {
    /// The node.
    pub fn node(&self) -> &'a Node {
        &self.graph.nodes[self.at]
    }

    /// The tick of the next use of `object` after this node, when this
    /// node runs at tick `now` (D-079). In a loop that is the next
    /// iteration, if nothing later in this one uses it.
    pub fn next_use(&self, object: &str, now: u64) -> Option<u64> {
        let at = self.at as u32;
        if let Some(n) = self.graph.next_use(object, at) {
            return Some(now + u64::from(n - at));
        }
        if self.control.is_some() {
            if let Some(n) = self.graph.first_use(object) {
                let left = self.graph.nodes.len() as u64 - u64::from(at);
                return Some(now + left + u64::from(n));
            }
        }
        let (mut k, mut up) = (1u64, self.up);
        while let Some(f) = up {
            // Outside, places count, not ticks: how often the loops in
            // between repeat is not known.
            if let Some(n) = f.graph.next_use(object, f.at as u32) {
                return Some((k << FAR) + u64::from(n));
            }
            if f.control.is_some() {
                if let Some(n) = f.graph.first_use(object) {
                    let next = f.graph.nodes.len() as u64 + u64::from(n);
                    return Some((k << FAR) + next);
                }
            }
            (k, up) = (k + 1, f.up);
        }
        None
    }

    /// True inside the steps of a time or load loop.
    pub fn in_step(&self) -> bool {
        let steps = |c: &Control| matches!(c, Control::Module { .. } | Control::LoadSteps);
        self.control.is_some_and(steps) || self.up.is_some_and(Frame::in_step)
    }
}

/// What the boxes do: the part of a run the scheduler does not know.
pub(crate) trait Stages: Sized + 'static {
    /// The work of a node. Called when everything it reads is there.
    fn begin(&mut self, node: &Node) -> Res<Work<Self>>;
    /// The work of a node failed. `Ok`: something else was put in its place
    /// (the fallback of a slot), so the node begins again.
    fn failed(&mut self, node: &Node, why: ErrorObject) -> Res<()> {
        let _ = node;
        Err(why)
    }
    /// Whether a guard holds.
    fn holds(&self, guard: &Guard) -> bool;
    /// A loop begins.
    fn enter(&mut self, node: &Node, control: &Control) -> Res<()>;
    /// Before each iteration: `Next` runs it, `EndLoop` leaves the loop.
    fn more(&mut self, control: &Control) -> Res<Flow>;
    /// A loop ended by itself.
    fn leave(&mut self, control: &Control) -> Res<()>;
    /// Before a node starts: the run may be over (Ctrl-C).
    fn over(&self, at: &Frame<'_>) -> Option<Status>;
    /// A node starts at tick `now`.
    fn starts(&mut self, at: &Frame<'_>, now: u64);
    /// A node that started at tick `now` ended after `took`.
    fn ended(&mut self, at: &Frame<'_>, now: u64, took: Duration);
}

struct Flying<S> {
    at: usize,
    now: u64,
    since: Instant,
    handle: TaskHandle<Res<Finish<S>>>,
}

/// The scheduler loop.
#[derive(Debug)]
pub(crate) struct Scheduler {
    rt: Arc<Runtime>,
    tasks: IdGen<TaskId>,
    /// Counts the nodes passed, started or not.
    tick: u64,
}

impl Scheduler {
    pub fn new(rt: Arc<Runtime>) -> Scheduler {
        Scheduler {
            rt,
            tasks: IdGen::new(),
            tick: 0,
        }
    }

    /// Runs the nodes `range` of a graph.
    pub fn run<S: Stages>(
        &mut self,
        s: &mut S,
        graph: &TaskGraph,
        range: std::ops::Range<usize>,
    ) -> Res<Flow> {
        self.graph(s, graph, range, None, None)
    }

    fn graph<S: Stages>(
        &mut self,
        s: &mut S,
        graph: &TaskGraph,
        range: std::ops::Range<usize>,
        control: Option<&Control>,
        up: Option<&Frame<'_>>,
    ) -> Res<Flow> {
        let mut flying = VecDeque::new();
        let r = self.nodes(s, graph, range, control, up, &mut flying);
        // After an error, or an early end, nothing may still be running.
        for f in &flying {
            f.handle.cancel();
        }
        for f in flying {
            let _ = f.handle.wait();
        }
        r
    }

    fn nodes<S: Stages>(
        &mut self,
        s: &mut S,
        graph: &TaskGraph,
        range: std::ops::Range<usize>,
        control: Option<&Control>,
        up: Option<&Frame<'_>>,
        flying: &mut VecDeque<Flying<S>>,
    ) -> Res<Flow> {
        let frame = |at: usize| Frame {
            graph,
            at,
            control,
            up,
        };
        for at in range {
            let f = frame(at);
            let node = f.node();
            // Everything before it is done, and there are cores for it.
            // The oldest node in flight is always the one waited for.
            let budget = self.rt.budget_cores();
            let ready = |flying: &VecDeque<Flying<S>>| {
                let busy = |i: usize| flying.iter().any(|x| x.at == i);
                let used: usize = flying.iter().map(|x| graph.nodes[x.at].grant).sum();
                flying.is_empty()
                    || (node.kind == NodeKind::Kernel
                        && used + node.grant <= budget
                        && !graph.before(at).any(busy))
            };
            while !ready(flying) {
                match self.land(s, &frame, flying)? {
                    Flow::Next => {}
                    other => return Ok(other),
                }
            }
            self.tick += 1;
            let now = self.tick;
            if !node.when.iter().all(|g| s.holds(g)) {
                continue;
            }
            if let Some(status) = s.over(&f) {
                return Ok(Flow::Stop(status));
            }
            let since = Instant::now();
            let work = match &node.kind {
                NodeKind::Loop { control, body, .. } => {
                    s.starts(&f, now);
                    let flow = self.repeat(s, &f, control, body)?;
                    s.ended(&f, now, since.elapsed());
                    match flow {
                        Flow::Stop(_) => return Ok(flow),
                        _ => continue,
                    }
                }
                _ => self.start(s, node)?,
            };
            match work {
                Work::Pool(job) => {
                    s.starts(&f, now);
                    let spec = TaskSpec {
                        id: self.tasks.next(),
                        name: "node",
                        mode: TaskMode::Parallel {
                            max_cores: node.grant,
                        },
                    };
                    tracing::debug!(target: "sched", id = %node.id, name = %node.name, grant = node.grant, "start");
                    let span = stage_span(node);
                    let handle = self.rt.submit(spec, move |ctx| {
                        let _in = span.enter();
                        Ok(job(ctx))
                    });
                    flying.push_back(Flying {
                        at,
                        now,
                        since,
                        handle,
                    });
                }
                Work::Here(job) => {
                    while !flying.is_empty() {
                        match self.land(s, &frame, flying)? {
                            Flow::Next => {}
                            other => return Ok(other),
                        }
                    }
                    s.starts(&f, now);
                    tracing::debug!(target: "sched", id = %node.id, name = %node.name, grant = node.grant, "start");
                    let since = Instant::now();
                    let _in = stage_span(node).entered();
                    let flow = match job(s) {
                        Ok(f) => f,
                        Err(e) => {
                            s.failed(node, e)?;
                            self.again(s, node)?
                        }
                    };
                    s.ended(&f, now, since.elapsed());
                    if flow != Flow::Next {
                        return Ok(flow);
                    }
                }
            }
        }
        while !flying.is_empty() {
            match self.land(s, &frame, flying)? {
                Flow::Next => {}
                other => return Ok(other),
            }
        }
        Ok(Flow::Next)
    }

    /// Waits for the first node in flight and puts its results in place.
    fn land<'g, S: Stages>(
        &mut self,
        s: &mut S,
        frame: &impl Fn(usize) -> Frame<'g>,
        flying: &mut VecDeque<Flying<S>>,
    ) -> Res<Flow> {
        let Some(x) = flying.pop_front() else {
            return Ok(Flow::Next);
        };
        let done = task_result(x.handle.wait()).and_then(|finish| finish(s));
        let flow = match done {
            Ok(f) => f,
            Err(e) => {
                let f = frame(x.at);
                s.failed(f.node(), e)?;
                self.again(s, f.node())?
            }
        };
        s.ended(&frame(x.at), x.now, x.since.elapsed());
        Ok(flow)
    }

    /// The work of a node, of the first module that starts.
    fn start<S: Stages>(&mut self, s: &mut S, node: &Node) -> Res<Work<S>> {
        loop {
            match s.begin(node) {
                Ok(w) => return Ok(w),
                Err(e) => s.failed(node, e)?,
            }
        }
    }

    /// Runs a node that failed again, to its end, until it works or there is
    /// nothing left to put in its place.
    fn again<S: Stages>(&mut self, s: &mut S, node: &Node) -> Res<Flow> {
        loop {
            let done = match self.start(s, node)? {
                Work::Here(job) => job(s),
                Work::Pool(job) => {
                    let spec = TaskSpec {
                        id: self.tasks.next(),
                        name: "node",
                        mode: TaskMode::Parallel {
                            max_cores: node.grant,
                        },
                    };
                    let r = self.rt.submit(spec, move |ctx| Ok(job(ctx))).wait();
                    task_result(r).and_then(|finish| finish(s))
                }
            };
            match done {
                Ok(f) => return Ok(f),
                Err(e) => s.failed(node, e)?,
            }
        }
    }

    fn repeat<S: Stages>(
        &mut self,
        s: &mut S,
        at: &Frame<'_>,
        control: &Control,
        body: &TaskGraph,
    ) -> Res<Flow> {
        s.enter(at.node(), control)?;
        loop {
            match s.more(control)? {
                Flow::EndLoop => break,
                stop @ Flow::Stop(_) => return Ok(stop),
                _ => {}
            }
            let all = 0..body.nodes.len();
            match self.graph(s, body, all, Some(control), Some(at))? {
                Flow::Next | Flow::EndIteration => {}
                Flow::EndLoop => break,
                stop => return Ok(stop),
            }
        }
        s.leave(control)?;
        Ok(Flow::Next)
    }
}

/// What a pool task gave, its own errors and the runtime's alike.
pub(crate) fn task_result<R>(r: Result<Res<R>, TaskError>) -> Res<R> {
    let error = |code: ErrorCode, m: String| ErrorObject::new(code, m);
    match r {
        Ok(r) => r,
        Err(TaskError::Failed { code, message }) => Err(error(code, message)),
        Err(e) => Err(error(e.code(), e.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fem_ids::codes;
    use fem_runtime::RuntimeConfig;

    /// Writes down what happens. A name says what a box does: `slow` takes
    /// its time, `bad` fails, `skip` ends the iteration, `here` stays on
    /// the scheduler thread.
    #[derive(Default)]
    struct Log {
        events: Vec<String>,
        rounds: usize,
        next: Vec<(String, Option<u64>)>,
    }

    impl Stages for Log {
        fn begin(&mut self, node: &Node) -> Res<Work<Log>> {
            let name = node.name.clone();
            let has = |w: &str| name.contains(w);
            let end = if has("skip") {
                Flow::EndIteration
            } else {
                Flow::Next
            };
            let (slow, bad) = (has("slow"), has("bad"));
            let log = move |l: &mut Log, _: ()| {
                l.events.push(format!("end {name}"));
                Ok(end)
            };
            if node.name.contains("here") {
                return Ok(Work::here(move |l| log(l, ())));
            }
            let run = move |_: &TaskCtx| {
                if slow {
                    std::thread::sleep(Duration::from_millis(50));
                }
                match bad {
                    true => Err(ErrorObject::new(codes::RUNTIME_PANICKED, "bad")),
                    false => Ok(()),
                }
            };
            Ok(Work::pool(run, log))
        }
        fn holds(&self, _: &Guard) -> bool {
            self.rounds > 1
        }
        fn enter(&mut self, _: &Node, _: &Control) -> Res<()> {
            Ok(())
        }
        fn more(&mut self, _: &Control) -> Res<Flow> {
            self.rounds += 1;
            Ok(if self.rounds > 2 {
                Flow::EndLoop
            } else {
                Flow::Next
            })
        }
        fn leave(&mut self, _: &Control) -> Res<()> {
            self.events.push("leave".into());
            Ok(())
        }
        fn over(&self, _: &Frame<'_>) -> Option<Status> {
            None
        }
        fn starts(&mut self, at: &Frame<'_>, _: u64) {
            self.events.push(format!("start {}", at.node().name));
        }
        fn ended(&mut self, at: &Frame<'_>, now: u64, _: Duration) {
            let n = at.node();
            let next = n.writes.iter().map(|w| at.next_use(w, now));
            self.next.extend(next.map(|t| (n.name.clone(), t)));
        }
    }

    fn kernel(name: &str, reads: &[&str], writes: &[&str]) -> Node {
        Node::new(name, "solve", NodeKind::Kernel, reads, writes)
    }

    fn run(nodes: Vec<Node>, cores: usize) -> (Log, Res<Flow>) {
        let g = TaskGraph::of(nodes, cores);
        let rt = Runtime::new(RuntimeConfig::with_cores(cores)).unwrap();
        let mut log = Log::default();
        let r = Scheduler::new(rt).run(&mut log, &g, 0..g.nodes.len());
        (log, r)
    }

    #[test]
    fn independent_boxes_overlap_and_end_in_order() {
        let nodes = || {
            vec![
                kernel("slow", &[], &["x"]),
                kernel("quick", &[], &["y"]),
                kernel("here", &["x", "y"], &[]),
            ]
        };
        let (log, r) = run(nodes(), 2);
        assert_eq!(r.unwrap(), Flow::Next);
        let want = [
            "start slow",
            "start quick",
            "end slow",
            "end quick",
            "start here",
            "end here",
        ];
        assert_eq!(log.events, want);
        // One core: one after the other.
        let (log, _) = run(nodes(), 1);
        assert_eq!(log.events[..3], ["start slow", "end slow", "start quick"]);
    }

    #[test]
    fn the_first_error_in_order_counts() {
        let nodes = vec![
            kernel("slow bad", &[], &["x"]),
            kernel("quick", &[], &["y"]),
            kernel("here", &["y"], &[]),
        ];
        let (log, r) = run(nodes, 2);
        assert_eq!(r.unwrap_err().message, "bad");
        assert_eq!(log.events, ["start slow bad", "start quick"]);
    }

    #[test]
    fn loops_repeat_skip_and_guard() {
        let mut guarded = kernel("late", &["u"], &["v"]);
        guarded.when = vec![Guard::OutputTimes];
        let body = TaskGraph {
            nodes: vec![
                kernel("a", &["u"], &["u"]),
                guarded,
                kernel("here skip", &["u"], &[]),
                kernel("never", &["u"], &[]),
            ],
            ..TaskGraph::default()
        };
        let kind = NodeKind::Loop {
            control: Control::LoadSteps,
            body,
            checkpoint: false,
        };
        let nodes = vec![
            kernel("start", &[], &["u", "v"]),
            Node::new("loop", "solve", kind, &["u"], &["u", "v"]),
            kernel("after", &["v"], &[]),
        ];
        let (log, r) = run(nodes, 1);
        assert_eq!(r.unwrap(), Flow::Next);
        let ends: Vec<&str> = log
            .events
            .iter()
            .filter(|e| !e.starts_with("start"))
            .map(String::as_str)
            .collect();
        let want = [
            "end start",
            "end a",
            "end here skip",
            "end a",
            "end late",
            "end here skip",
            "leave",
            "end after",
        ];
        assert_eq!(ends, want);
        // `u` after `a` (tick 3): the next box. `v` is needed after the
        // loop only.
        let late = (1 << FAR) + 2;
        let next = |n: &str| log.next.iter().find(|x| x.0 == n).and_then(|x| x.1);
        assert_eq!(next("a"), Some(4));
        assert_eq!(next("late"), Some(late));
    }

    #[test]
    fn uses_outside_a_loop_are_later_than_any_inside() {
        let mut body = TaskGraph::of(vec![kernel("a", &["u"], &["x"])], 1);
        body.nodes[0].reads.push("y".into());
        let g = TaskGraph::of(
            vec![
                kernel("loop", &["u"], &["x"]),
                kernel("b", &["x"], &[]),
                kernel("c", &["w"], &[]),
            ],
            1,
        );
        let up = Frame {
            graph: &g,
            at: 0,
            control: None,
            up: None,
        };
        let c = Control::Newton;
        let f = Frame {
            graph: &body,
            at: 0,
            control: Some(&c),
            up: Some(&up),
        };
        assert_eq!(f.next_use("u", 7), Some(8));
        assert_eq!(f.next_use("w", 7), Some((1 << FAR) + 2));
        assert_eq!(f.next_use("nothing", 7), None);
        assert_eq!(up.next_use("w", 7), Some(9));
    }
}

/// The span of a node in the log; its end has the time it took.
fn stage_span(node: &Node) -> tracing::Span {
    tracing::info_span!(target: "exec", "exec.stage", id = %node.id, node = %node.name, stage = node.stage)
}
