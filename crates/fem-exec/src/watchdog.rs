//! The memory watchdog (D-153). The budget is for everything a run holds:
//! the objects in the store, the heap of the kernel and of the libraries in
//! its process, and the processes of modules. Most of a factorization is
//! never seen by the store, so a thread measures, ten times a second and
//! after every node, what the system says the processes hold.
//!
//! At 80 % of the budget it warns. At 100 % it stops the run as a second
//! Ctrl-C would: running calls are cancelled, no node starts any more, and
//! the report is written. A library that is in the middle of a factorization
//! may not listen; if the memory grows far beyond the budget meanwhile, the
//! thread writes a short record itself and ends the program, before the
//! system does so without a word.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use fem_host::Host;
use fem_ids::{codes, warnings};
use fem_plan::estimate::bytes;
use fem_plan::runfolder::rfc3339;
use fem_plan::{Diags, RunFolder};
use fem_schema::ErrorObject;
use fem_shm::footprint;
use fem_store::Budget;
use serde_json::{Value, json};

use crate::{Outcome, Status};

const EVERY: Duration = Duration::from_millis(100);
/// Nodes that follow each other faster are not looked at one by one.
const AGAIN: Duration = Duration::from_millis(20);
/// Where a run says that it goes on, until it ends: in the run folder.
const RUNNING: &str = "running.json";
/// How often it says so when nothing changes.
const SAY_AGAIN: Duration = Duration::from_secs(5);
/// The share of the budget from which it warns.
const HIGH: f64 = 0.8;
/// No run may hold more of the memory of the machine, whatever its budget.
const MACHINE: f64 = 0.9;

/// Tells the user how the run ended and ends the program: the process has
/// grown too large to wait for the work in it.
#[derive(Clone)]
pub struct LastWords(pub Arc<dyn Fn(&Outcome) + Send + Sync>);

impl std::fmt::Debug for LastWords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LastWords")
    }
}

/// What it needs to know of the run.
pub(crate) struct Watched {
    pub host: Arc<Host>,
    pub budget: Arc<Budget>,
    /// The run's Ctrl-C.
    pub cancel: Arc<AtomicU8>,
    pub folder: RunFolder,
    /// The fields of run.json known at the start.
    pub record: Value,
    /// Bytes the plan expects the run to hold; 0 when not known.
    pub estimate: u64,
    /// What the plan warned about.
    pub diags: Diags,
    pub last_words: LastWords,
}

struct Shared {
    run: Watched,
    /// Where it stops the run, and where it no longer waits for that.
    limits: (u64, u64),
    started: Instant,
    state: Mutex<State>,
    ended: Condvar,
}

/// The node that runs, its stage, and the module whose library is at work in
/// this process.
type Seen = (String, &'static str, Option<String>);

#[derive(Default)]
struct State {
    /// The node that runs, and its stage.
    at: (String, &'static str),
    looked: Option<Instant>,
    /// The most the processes held together.
    peak: u64,
    /// What they held at the last look.
    held: u64,
    /// When [`RUNNING`] was written, and what it said.
    noted: Option<(Instant, Seen, u64)>,
    /// Heap of the kernel's process at the last look, and how much of it
    /// came while a library was at work.
    heap: u64,
    libraries: BTreeMap<String, u64>,
    warned: bool,
    exceeded: Option<ErrorObject>,
    ended: bool,
}

/// The thread; it ends with this.
pub(crate) struct Watchdog {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Watchdog {
    /// Starts to look; `None` where the system does not say what a process
    /// holds.
    pub fn start(run: Watched) -> Option<Watchdog> {
        let heap = footprint(std::process::id())?.own;
        let machine = fem_store::share_of_ram(1.0);
        let stop = run
            .budget
            .limit()
            .min((machine as f64 * MACHINE) as u64)
            .max(1);
        let far = stop + (stop / 4).min(machine.saturating_sub(stop) / 2);
        let shared = Arc::new(Shared {
            run,
            limits: (stop, far),
            started: Instant::now(),
            state: Mutex::new(State {
                heap,
                ..State::default()
            }),
            ended: Condvar::new(),
        });
        let s = shared.clone();
        let thread = std::thread::Builder::new().name("fem-memory".into());
        let thread = thread.spawn(move || {
            let mut st = s.state();
            while !st.ended {
                s.look(&mut st);
                s.note(&mut st);
                let r = s.ended.wait_timeout(st, EVERY);
                st = r.unwrap_or_else(|e| e.into_inner()).0;
            }
        });
        Some(Watchdog {
            shared,
            thread: Some(thread.ok()?),
        })
    }

    /// A node starts.
    pub fn starts(&self, name: &str, stage: &'static str) {
        self.shared.state().at = (name.into(), stage);
    }

    /// A node ended.
    pub fn look(&self) {
        let mut st = self.shared.state();
        if st.looked.is_none_or(|t| t.elapsed() > AGAIN) {
            self.shared.look(&mut st);
        }
    }

    /// Why the run had to stop, if it had to.
    pub fn exceeded(&self) -> Option<ErrorObject> {
        self.shared.state().exceeded.clone()
    }

    /// Ends the thread; the most that was held.
    pub fn end(mut self) -> u64 {
        self.join();
        self.shared.state().peak
    }

    fn join(&mut self) {
        self.shared.state().ended = true;
        self.shared.ended.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
            let _ = std::fs::remove_file(self.shared.run.folder.path(RUNNING));
        }
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.join();
    }
}

/// What the run holds now, and who holds how much of it.
struct Held {
    total: u64,
    by: Vec<(String, u64)>,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn measure(&self, st: &mut State) -> Held {
        let activity = self.run.host.activity();
        let own = footprint(std::process::id()).unwrap_or_default();
        // What came or went since the last look belongs to the library that
        // is at work, if there is one.
        if let Some(m) = activity.library() {
            let n = st.libraries.entry(m).or_default();
            *n = (*n + own.own).saturating_sub(st.heap);
        }
        st.heap = own.own;
        let mut by: BTreeMap<String, u64> = st.libraries.clone();
        let (mut total, mut shared) = (own.own, own.shared);
        for (pid, module) in activity.processes() {
            // One that ended holds nothing.
            if let Some(f) = footprint(pid) {
                total += f.own;
                *by.entry(module).or_default() += f.own;
                shared = shared.max(f.shared);
            }
        }
        // All processes look at the same shared memory.
        total += shared;
        let modules: u64 = by.values().sum();
        let mut by: Vec<_> = by.into_iter().filter(|x| x.1 > 0).collect();
        by.sort_by_key(|x| std::cmp::Reverse(x.1));
        by.truncate(2);
        by.push(("the kernel".into(), total.saturating_sub(modules)));
        st.peak = st.peak.max(total);
        let budget = &self.run.budget;
        budget.set_outside(total.saturating_sub(budget.used()));
        Held { total, by }
    }

    fn look(&self, st: &mut State) {
        let (stop, far) = self.limits;
        let mut held = self.measure(st);
        let high = held.total as f64 > HIGH * stop as f64 && !st.warned;
        let over = held.total > stop && st.exceeded.is_none();
        if high || over {
            // The C library may sit on heap that is free.
            fem_shm::trim_heap();
            held = self.measure(st);
        }
        st.looked = Some(Instant::now());
        st.held = held.total;
        if held.total > stop && st.exceeded.is_none() {
            let e = self.say(
                st,
                &held,
                codes::RUN_MEMORY_EXCEEDED,
                "was stopped: it held",
            );
            tracing::error!(target: "exec", code = e.code.as_str(), "{}", e.message);
            st.exceeded = Some(e);
            st.warned = true;
            self.run.cancel.store(2, Ordering::SeqCst);
        } else if held.total as f64 > HIGH * stop as f64 && !st.warned {
            st.warned = true;
            let e = self.say(st, &held, warnings::MEMORY_HIGH, "holds");
            self.run.host.warn(e);
        }
        if held.total > far && !st.ended {
            if let Some(e) = st.exceeded.clone() {
                (self.run.last_words.0)(&self.give_up(st, e));
            }
        }
    }

    /// Leaves word of where the run is, for `fem diagnose` when the system
    /// kills it: nothing can be written then.
    fn note(&self, st: &mut State) {
        // Once a second is enough where nothing changes.
        let (node, stage) = st.at.clone();
        let (at, held) = ((node, stage, self.run.host.activity().library()), st.held);
        let same = st.noted.as_ref().is_some_and(|(t, a, h)| {
            t.elapsed() < SAY_AGAIN && *a == at && held.abs_diff(*h) < held / 10
        });
        if same {
            return;
        }
        let v = json!({
            "pid": std::process::id(), "node": at.0, "stage": at.1,
            "held": held, "budget": self.run.budget.limit(), "library": at.2,
        });
        let _ = self.run.folder.write(RUNNING, v.to_string().as_bytes());
        st.noted = Some((Instant::now(), at, held));
    }

    fn say(&self, st: &State, held: &Held, code: fem_ids::ErrorCode, verb: &str) -> ErrorObject {
        let (total, limit) = (held.total, self.run.budget.limit());
        let (node, stage) = &st.at;
        let at = match node.is_empty() {
            true => String::new(),
            false => format!(" in \"{node}\""),
        };
        let by: Vec<String> = held
            .by
            .iter()
            .map(|(who, n)| format!("{who} {}", bytes(*n)))
            .collect();
        let m = format!(
            "the run {verb} {} of its memory budget of {}{at} ({})",
            bytes(total),
            bytes(limit),
            by.join(", ")
        );
        // It had not got to its end: it wants more than it held.
        let need = self.run.estimate.max(total + total / 4);
        let ram = fem_store::share_of_ram(1.0);
        let mut e = ErrorObject::new(code, m)
            .with_hint(fem_plan::estimate::try_budget(need, ram))
            .with_detail(
                "held",
                json!(held.by.iter().cloned().collect::<BTreeMap<_, _>>()),
            )
            .with_detail("total", total)
            .with_detail("budget", limit);
        if !stage.is_empty() {
            e = e.with_stage(*stage);
        }
        e
    }

    /// The record of a run that did not stop when it was told to.
    fn give_up(&self, st: &State, e: ErrorObject) -> Outcome {
        let status = Status::OutOfMemory;
        let budget = &self.run.budget;
        let warned = self.run.host.warnings();
        let notes = |l: &[ErrorObject]| l.iter().map(crate::exec::note).collect::<Vec<_>>();
        let planned = self.run.diags.of(fem_schema::Severity::Warning);
        let mut warnings: Vec<Value> = planned
            .map(|x| crate::exec::plan_note(&self.run.diags, x))
            .collect();
        warnings.extend(notes(&warned));
        let memory = json!({
            "budget": budget.limit(), "peak": budget.peak(), "process_peak": st.peak,
        });
        let mut run = self.run.record.clone();
        run["finished"] = json!(rfc3339());
        run["status"] = json!(status.name());
        run["exit_code"] = json!(status.exit_code());
        run["memory"] = memory.clone();
        run["warnings"] = json!(warnings);
        run["errors"] = json!(notes(std::slice::from_ref(&e)));
        let report = json!({
            "status": status.name(), "wall_s": self.started.elapsed().as_secs_f64(),
            "memory": memory, "warnings": run["warnings"], "errors": run["errors"],
        });
        for (name, v) in [("run.json", &run), ("report.json", &report)] {
            let text = serde_json::to_string_pretty(v).unwrap_or_default();
            let _ = self.run.folder.write(name, text.as_bytes());
        }
        let _ = std::fs::remove_file(self.run.folder.path(RUNNING));
        let spill: PathBuf = self.run.folder.path("spill");
        let _ = std::fs::remove_dir_all(spill);
        Outcome {
            status,
            run_dir: Some(self.run.folder.root.clone()),
            diags: self.run.diags.clone(),
            errors: vec![e],
            warnings: warned,
            expect: vec![],
            plan: None,
            record: Some(run),
            unverified: vec![],
            outputs: vec![],
            steps: 0,
        }
    }
}
