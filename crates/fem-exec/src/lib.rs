//! fem-exec: carries out what fem-plan planned (LLD 13, D-129).
//!
//! It owns phases 7 Execute and 8 Report: the scheduler, the discretized
//! system, the Newton and time loops, the `core.*` services, checkpoints
//! and the report with its `[expect]` results. [`Session`] is the entry
//! point for a whole run, from the problem file on.
//!
//! ```no_run
//! let opts = fem_exec::PlanOptions::new("problem.toml");
//! let session = fem_exec::Session::open(opts).expect("loads");
//! // fem-cli installs its log subscriber at session.log_path() here.
//! let outcome = session.run();
//! std::process::exit(outcome.status.exit_code());
//! ```

// Errors are fem-schema ErrorObjects (the wire type, D-096) throughout.
#![allow(clippy::result_large_err)]

pub mod arbiter;
mod aux_inputs;
pub mod compile;
pub mod conditions;
pub mod engine;
pub mod events;
pub mod exec;
pub mod expect;
pub mod files;
pub mod norms;
pub mod output;
pub mod plugs;
pub mod points;
mod pure;
mod sched;
pub mod services;
mod since;
pub mod step;
pub mod system;
mod watchdog;
mod whole;

use std::path::PathBuf;

use fem_plan::load;
use fem_schema::ErrorObject;
use serde_json::Value;

pub use arbiter::TaskArbiter;
pub use exec::Prepared;
pub use fem_host::checkpoints::resume_command;
pub use fem_plan::estimate::line as memory_line;
pub use fem_plan::load::{expanded, merged};
pub use fem_plan::{Diags, PlanOptions, RunFolder};
pub use fem_runtime::quiet_panics;
pub use watchdog::LastWords;

/// How a run ended; maps onto exit codes (D-092, L-54).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// Planned only (`fem check` passed).
    Planned,
    /// Finished.
    Ok,
    /// Plan errors: nothing ran.
    PlanFailed,
    /// The kernel failed.
    KernelFailed,
    /// A module failed or crashed.
    ModuleFailed,
    /// Out of the memory budget.
    OutOfMemory,
    /// Ctrl-C.
    Interrupted,
    /// The run finished but an `[expect]` check did not hold.
    ExpectFailed,
    /// An iterative method did not reach its tolerance.
    NotConverged,
    /// The run finished with warnings, and `--deny-warnings` was given.
    WarningsDenied,
}

impl Status {
    /// The process exit code.
    pub fn exit_code(self) -> i32 {
        match self {
            Status::Planned | Status::Ok => 0,
            Status::PlanFailed => 1,
            Status::KernelFailed => 2,
            Status::ModuleFailed => 3,
            Status::OutOfMemory => 4,
            Status::Interrupted => 130,
            Status::ExpectFailed | Status::WarningsDenied => 5,
            Status::NotConverged => 6,
        }
    }

    /// As in run.json.
    pub fn name(self) -> &'static str {
        match self {
            Status::Planned => "planned",
            Status::Ok => "ok",
            Status::PlanFailed => "plan_failed",
            Status::KernelFailed => "kernel_failed",
            Status::ModuleFailed => "module_failed",
            Status::OutOfMemory => "out_of_memory",
            Status::Interrupted => "interrupted",
            Status::ExpectFailed => "expect_failed",
            Status::NotConverged => "not_converged",
            Status::WarningsDenied => "warnings_denied",
        }
    }

    /// The status an error ends a run with.
    pub fn of_error(e: &ErrorObject) -> Status {
        let c = e.code.as_str();
        let area = c.split('.').next().unwrap_or_default();
        match c {
            "store.over_budget"
            | "shm.oom"
            | "run.memory_exceeded"
            | "module.out_of_memory"
            | "store.reserve_impossible"
            | "plan.budget" => Status::OutOfMemory,
            "runtime.cancelled" => Status::Interrupted,
            "linalg.not_converged"
            | "linalg.breakdown"
            | "linalg.eigen_not_converged"
            | "nonlinear.not_converged"
            | "nonlinear.diverged" => Status::NotConverged,
            // The mesh of a file or of the user's [geometry]; a mesher module
            // of somebody else makes a wrong one by the same words.
            _ if ["mesh", "mesher"].contains(&area) && is_input(c) => Status::PlanFailed,
            _ => match area {
                "plan" | "resume" | "problem" | "schema" | "units" | "form" | "registry" => {
                    Status::PlanFailed
                }
                "host" | "transport" | "module" | "linalg" | "integrator" | "mesher" | "step" => {
                    Status::ModuleFailed
                }
                _ => Status::KernelFailed,
            },
        }
    }
}

/// Whether the category of a code is a mistake in what the user gave.
fn is_input(code: &str) -> bool {
    let c = fem_ids::catalog_entry(code).and_then(|c| c.category);
    c == Some(fem_ids::Category::InvalidInput)
}

/// One output written to results.h5.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputRecord {
    /// Group name in results.h5.
    pub name: String,
    /// Time (the run's time unit).
    pub t: f64,
    /// The output time asked for, when `t` is that of the nearest step.
    pub asked: Option<f64>,
    /// Committed step it came from.
    pub step: u64,
    /// Content hash.
    pub hash: String,
}

/// What a check or run produced.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// How it ended.
    pub status: Status,
    /// The run folder, if one was made.
    pub run_dir: Option<PathBuf>,
    /// Plan diagnostics (errors, warnings, notes).
    pub diags: Diags,
    /// Errors that ended the run after planning.
    pub errors: Vec<ErrorObject>,
    /// Run-time warnings.
    pub warnings: Vec<ErrorObject>,
    /// Results of the `[expect]` checks.
    pub expect: Vec<expect::ExpectResult>,
    /// plan.json.
    pub plan: Option<Value>,
    /// run.json as written.
    pub record: Option<Value>,
    /// Why the outputs are unverified (dev mode, D-023); empty = every
    /// module is tested.
    pub unverified: Vec<String>,
    /// Outputs.
    pub outputs: Vec<OutputRecord>,
    /// Committed steps.
    pub steps: u64,
}

impl Outcome {
    pub(crate) fn failed(diags: Diags) -> Outcome {
        Outcome {
            status: Status::PlanFailed,
            run_dir: None,
            diags,
            errors: vec![],
            warnings: vec![],
            expect: vec![],
            plan: None,
            record: None,
            unverified: vec![],
            outputs: vec![],
            steps: 0,
        }
    }

    /// A one-paragraph summary for people: diagnostics, then errors.
    pub fn render(&self) -> String {
        let mut s = String::new();
        if !self.diags.list.0.is_empty() {
            s.push_str(&self.diags.render());
        }
        for e in &self.errors {
            s.push_str(&e.text(fem_schema::Severity::Error, 1, None));
        }
        s
    }
}

/// A loaded problem with its run folder: open it, install the log there,
/// then check or run.
#[derive(Debug)]
pub struct Session {
    opts: PlanOptions,
    problem: load::Problem,
    folder: RunFolder,
}

impl Session {
    /// Phase 1 and the run folder. Fails with the load diagnostics.
    pub fn open(opts: PlanOptions) -> Result<Session, Box<Outcome>> {
        let runs = opts.runs();
        Session::open_in(opts, &runs)
    }

    /// For [`Session::check`]: nothing runs, so its files go to `.fem/check`
    /// and not among the runs, unless `--out` names a folder.
    pub fn open_check(opts: PlanOptions) -> Result<Session, Box<Outcome>> {
        let dir = match opts.out_name {
            Some(_) => opts.runs(),
            None => opts.checks(),
        };
        let checks = opts.checks();
        let s = Session::open_in(opts, &dir)?;
        fem_plan::RunFolder::keep_newest(&checks, exec::CHECKS_KEPT);
        Ok(s)
    }

    fn open_in(opts: PlanOptions, runs: &std::path::Path) -> Result<Session, Box<Outcome>> {
        let loaded = exec::caught(None, &opts, || Ok(load::load(&opts)));
        let problem = loaded?.map_err(|d| Box::new(Outcome::failed(d)))?;
        let folder =
            RunFolder::create(runs, opts.out_name.as_deref(), &problem.hash).map_err(|e| {
                let mut d = Diags::new(problem.sources.clone());
                d.object(&e, "");
                Box::new(Outcome::failed(d))
            })?;
        Ok(Session {
            opts,
            problem,
            folder,
        })
    }

    /// The run folder.
    pub fn folder(&self) -> &RunFolder {
        &self.folder
    }

    /// Where the log goes (D-061).
    pub fn log_path(&self) -> PathBuf {
        self.folder.log_path()
    }

    /// The loaded problem.
    pub fn problem(&self) -> &load::Problem {
        &self.problem
    }

    /// `fem check`: phases 2 to 6 (D-091).
    pub fn check(self) -> Outcome {
        self.drive(true, None)
    }

    /// Every box before the solve, for programs that look at the system
    /// itself (`fem conform`).
    pub fn prepare(self) -> Result<Prepared, Box<Outcome>> {
        exec::prepare(self.opts, self.problem, self.folder)
    }

    /// `fem run`: every phase.
    pub fn run(self) -> Outcome {
        self.drive(false, None)
    }

    /// [`Session::run`] in a process of its own: all that the process and
    /// the modules' processes hold counts against the memory budget, and a
    /// run that passes it is stopped (D-153). `last_words` is for one that
    /// cannot be stopped; it should show the outcome and end the program.
    pub fn run_alone(self, last_words: LastWords) -> Outcome {
        self.drive(false, Some(last_words))
    }

    /// A bug of the kernel ends it with an outcome like any other error.
    fn drive(self, dry: bool, last_words: Option<LastWords>) -> Outcome {
        let (folder, opts) = (self.folder.clone(), self.opts.clone());
        let run = || {
            let (o, p, f) = (self.opts, self.problem, self.folder);
            Ok(exec::drive(o, p, f, dry, last_words))
        };
        exec::caught(Some(&folder), &opts, run).unwrap_or_else(|o| *o)
    }
}

/// Keeps what is wrong with a problem that did not get as far as a run
/// folder, for `fem diagnose`. `dry`: it was only to be checked.
pub fn keep_failed(opts: &PlanOptions, out: &Outcome, dry: bool) {
    if out.run_dir.is_none() {
        exec::keep_failed(opts, out, dry);
    }
}

/// Opens and checks in one call.
pub fn check(opts: PlanOptions) -> Outcome {
    match Session::open(opts) {
        Ok(s) => s.check(),
        Err(o) => *o,
    }
}

/// Opens and runs in one call.
pub fn run(opts: PlanOptions) -> Outcome {
    match Session::open(opts) {
        Ok(s) => s.run(),
        Err(o) => *o,
    }
}
