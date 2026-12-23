//! fem-plan: turns a problem file into a run and drives it (LLD 13).
//!
//! A run goes through fixed phases: 1 Load, 2 Resolve, 3 Check, 4 Lower,
//! 5 Graph, 6 Reserve, 7 Execute, 8 Report. Every plan-time check runs
//! and all errors are collected before anything stops (D-091); `fem check`
//! stops after phase 6 without running any module.
//!
//! ```no_run
//! let opts = fem_plan::PlanOptions::new("problem.toml");
//! let session = fem_plan::Session::open(opts).expect("loads");
//! // fem-cli installs its log subscriber at session.log_path() here.
//! let outcome = session.run();
//! std::process::exit(outcome.status.exit_code());
//! ```

// Errors are fem-schema ErrorObjects (the wire type, D-096) throughout.
#![allow(clippy::result_large_err)]

pub mod arbiter;
pub mod diag;
pub mod engine;
pub mod exec;
pub mod expect;
pub mod expr;
mod git;
pub mod graph;
pub mod load;
pub mod lower;
pub mod norms;
pub mod output;
pub mod plugs;
pub mod resolve;
pub mod runfolder;
pub mod scaffold;
pub mod services;
pub mod system;
pub mod tools;
pub mod units;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicU8;

use fem_schema::ErrorObject;
use serde_json::Value;

pub use arbiter::TaskArbiter;
pub use diag::Diags;
pub use runfolder::RunFolder;

/// What fem-cli (or a test) asks for.
#[derive(Clone, Debug, Default)]
pub struct PlanOptions {
    /// The problem file.
    pub problem: PathBuf,
    /// `--set KEY=VALUE`, in order (D-104).
    pub overrides: Vec<String>,
    /// The project folder (default: the problem file's folder): its
    /// `modules/`, `modules.lock`, `runs/` and `.fem/cache/`.
    pub project_dir: Option<PathBuf>,
    /// Where run folders go (default `<project>/runs`).
    pub runs_dir: Option<PathBuf>,
    /// `--out NAME`.
    pub out_name: Option<String>,
    /// `--mem` in bytes.
    pub mem: Option<u64>,
    /// `--threads`.
    pub threads: Option<usize>,
    /// `--deterministic`.
    pub deterministic: bool,
    /// `--dev`.
    pub dev: bool,
    /// `--module-dir` folders, searched first.
    pub module_dirs: Vec<PathBuf>,
    /// `~/.fem/config.toml`, when it exists (machine settings, D-104).
    pub config: Option<PathBuf>,
    /// `--deny-warnings`: plan warnings fail the plan.
    pub deny_warnings: bool,
    /// Ctrl-C: 1 = finish the step, checkpoint, stop; 2 = stop now.
    pub cancel: Option<Arc<AtomicU8>>,
    /// `--resume`: go on from the last checkpoint of this run folder; an
    /// empty path means the latest run of the same problem that has one.
    pub resume: Option<PathBuf>,
    /// Do not search `~/.fem/modules` and `FEM_MODULE_PATH` (tests).
    pub isolated: bool,
}

impl PlanOptions {
    /// Options for `problem` with every default.
    pub fn new(problem: impl Into<PathBuf>) -> PlanOptions {
        PlanOptions {
            problem: problem.into(),
            ..PlanOptions::default()
        }
    }

    /// The project folder.
    /// Always absolute, so run folders and module call folders stay valid
    /// whatever folder a module process runs in.
    pub fn project(&self) -> PathBuf {
        let p = self.project_dir.clone().unwrap_or_else(|| {
            self.problem
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."))
        });
        let p = std::path::absolute(&p).unwrap_or(p);
        // Drop `.` components (absolute() keeps them).
        p.components()
            .filter(|c| !matches!(c, std::path::Component::CurDir))
            .collect()
    }
}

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
            Status::ExpectFailed => 5,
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
        }
    }

    /// The status an error ends a run with.
    pub fn of_error(e: &ErrorObject) -> Status {
        let c = e.code.as_str();
        let area = c.split('.').next().unwrap_or_default();
        match c {
            "store.over_budget"
            | "shm.oom"
            | "module.out_of_memory"
            | "store.reserve_impossible"
            | "plan.budget" => Status::OutOfMemory,
            "runtime.cancelled" => Status::Interrupted,
            _ => match area {
                "plan" | "problem" | "schema" | "units" | "form" | "registry" => Status::PlanFailed,
                "host" | "transport" | "module" | "linalg" | "integrator" | "mesher" | "step" => {
                    Status::ModuleFailed
                }
                _ => Status::KernelFailed,
            },
        }
    }
}

/// One output written to results.h5.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputRecord {
    /// Group name in results.h5.
    pub name: String,
    /// Time (the run's time unit).
    pub t: f64,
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
    /// Outputs.
    pub outputs: Vec<OutputRecord>,
    /// Committed steps.
    pub steps: u64,
}

impl Outcome {
    fn failed(diags: Diags) -> Outcome {
        Outcome {
            status: Status::PlanFailed,
            run_dir: None,
            diags,
            errors: vec![],
            warnings: vec![],
            expect: vec![],
            plan: None,
            record: None,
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
            s.push_str(&format!("error[{}]: {}\n", e.code.as_str(), e.message));
            if let Some(h) = &e.hint {
                s.push_str(&format!("  help: {h}\n"));
            }
            let mut c = e.cause.as_deref();
            while let Some(x) = c {
                s.push_str(&format!(
                    "  caused by [{}]: {}\n",
                    x.code.as_str(),
                    x.message
                ));
                c = x.cause.as_deref();
            }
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
        let problem = load::load(&opts).map_err(|d| Box::new(Outcome::failed(d)))?;
        let runs = opts
            .runs_dir
            .clone()
            .unwrap_or_else(|| opts.project().join("runs"));
        let folder =
            RunFolder::create(&runs, opts.out_name.as_deref(), &problem.hash).map_err(|e| {
                let mut d = Diags::new(&load::display_name(&opts.problem), &problem.text);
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
        exec::drive(self.opts, self.problem, self.folder, true)
    }

    /// `fem run`: every phase.
    pub fn run(self) -> Outcome {
        exec::drive(self.opts, self.problem, self.folder, false)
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
