//! fem-plan: turns a problem file into a plan (LLD 13).
//!
//! Phases 1 to 6 of a run: 1 Load, 2 Resolve, 3 Check, 4 Lower, 5 Graph,
//! 6 Reserve. Every plan-time check runs and all errors are collected
//! before anything stops (D-091). No module runs here; fem-exec takes the
//! plan through phases 7 and 8 (D-129).

// Errors are fem-schema ErrorObjects (the wire type, D-096) throughout.
#![allow(clippy::result_large_err)]

pub mod checks;
pub mod diag;
pub mod estimate;
pub mod expect;
pub mod expr;
pub mod facts;
pub mod files;
pub mod formulation;
pub mod goon;
pub mod graph;
pub mod load;
pub mod lower;
mod mixed;
pub mod plan;
pub mod quadrature;
pub mod resolve;
pub mod rewrite;
pub mod runfolder;
pub mod units;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicU8;

pub use diag::Diags;
pub use plan::{Plan, plan};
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
    /// `--validate off|basic|strict`.
    pub validate: Option<String>,
    /// `--keep-intermediates`.
    pub keep_intermediates: bool,
    /// Ctrl-C: 1 = finish the step, checkpoint, stop; 2 = stop now.
    pub cancel: Option<Arc<AtomicU8>>,
    /// `--resume`: go on from the last checkpoint of this run folder; an
    /// empty path means the latest run of the same problem that has one.
    pub resume: Option<PathBuf>,
    /// Do not search `~/.fem/modules` and `FEM_MODULE_PATH` (tests).
    pub isolated: bool,
    /// Modules the caller hands over itself (`fem conform`).
    pub given: Vec<fem_host::GivenModule>,
    /// Sees every call to a module (`fem conform`).
    pub observer: Option<fem_host::Observer>,
}

impl PlanOptions {
    /// Options for `problem` with every default.
    pub fn new(problem: impl Into<PathBuf>) -> PlanOptions {
        PlanOptions {
            problem: problem.into(),
            ..PlanOptions::default()
        }
    }

    /// Where run folders go.
    pub fn runs(&self) -> PathBuf {
        let given = self.runs_dir.clone();
        given.unwrap_or_else(|| self.project().join("runs"))
    }

    /// Where `fem check` keeps its last results: not among the runs.
    pub fn checks(&self) -> PathBuf {
        self.project().join(".fem").join("check")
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
