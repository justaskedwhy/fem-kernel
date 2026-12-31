//! `fem-runtime` (layer L0): owns the machine's cores and the ways work runs
//! on them.
//!
//! - **Core budget.** The kernel uses a fixed number of cores (default:
//!   physical cores minus one, D-072). A task is granted cores from the
//!   budget when it starts and gives them back when it ends; the budget never
//!   hands out more than it holds.
//! - **Compute pool.** One shared rayon pool with one thread per budgeted
//!   core (D-073). Parallel loops inside a task use only the task's granted
//!   cores.
//! - **Deterministic reductions** ([`TaskCtx::par_reduce`], D-054). Results
//!   are merged in a fixed order, never in the order threads finish, so
//!   floating-point sums are bit for bit the same on every run.
//! - **Async I/O.** A small tokio runtime (2 threads by default, D-071) for
//!   pipes, spill and checkpoint files only (D-053).
//!
//! This crate is mechanism only: which task runs next is decided by
//! fem-exec's scheduler (D-052). fem-runtime runs what it is handed within
//! the budget, and refuses a task when no core is free.
//!
//! ```
//! use fem_runtime::{Runtime, RuntimeConfig, TaskMode, TaskSpec};
//! use fem_ids::TaskId;
//!
//! let rt = Runtime::new(RuntimeConfig::with_cores(2)).unwrap();
//! let spec = TaskSpec { id: TaskId(1), name: "sum", mode: TaskMode::Parallel { max_cores: 2 } };
//! let handle = rt.submit(spec, |ctx| {
//!     Ok(ctx.par_reduce(1000, |r| r.map(|i| i as f64).sum::<f64>(), |a, b| a + b))
//! });
//! assert_eq!(handle.wait().unwrap(), 499500.0);
//! ```

#![forbid(unsafe_code)]

mod budget;
mod config;
mod io;
mod panics;
mod pool;
mod reduce;
mod task;

pub use config::{Affinity, DEFAULT_CHUNK, Determinism, RuntimeConfig};
pub use io::{IoHandle, IoTask};
pub use panics::{panic_text, quiet_panics};
pub use task::{TaskCtx, TaskError, TaskHandle, TaskMode, TaskSpec};

use std::sync::Arc;

use fem_ids::{ErrorCode, codes};

/// One per kernel process, created by fem-exec at startup.
#[derive(Debug)]
pub struct Runtime {
    cfg: RuntimeConfig,
    pool: rayon::ThreadPool,
    budget: Arc<budget::Budget>,
    io: IoHandle,
}

impl Runtime {
    /// Starts the compute pool and the I/O threads.
    pub fn new(cfg: RuntimeConfig) -> Result<Arc<Runtime>, RuntimeError> {
        cfg.validate()?;
        let pool = pool::build(&cfg)?;
        let io = IoHandle::new(cfg.io_threads)?;
        let kernel_cores = cfg.cores - cfg.module_reserve;
        tracing::info!(
            target: "runtime.start",
            cores = cfg.cores,
            kernel_cores,
            io_threads = cfg.io_threads,
            determinism = ?cfg.determinism,
            "runtime started"
        );
        Ok(Arc::new(Runtime {
            budget: Arc::new(budget::Budget::new(kernel_cores)),
            cfg,
            pool,
            io,
        }))
    }

    /// Runs `f` on the compute pool with the cores its mode asks for.
    ///
    /// `Single` takes one core; `Parallel { max_cores }` takes up to
    /// `max_cores`, as many as are free. If no core is free the task does not
    /// start, and its handle returns [`TaskError::Refused`]: the scheduler
    /// should only submit what fits ([`Runtime::free_cores`]).
    pub fn submit<R, F>(&self, spec: TaskSpec, f: F) -> TaskHandle<R>
    where
        F: FnOnce(&TaskCtx) -> Result<R, TaskError> + Send + 'static,
        R: Send + 'static,
    {
        task::submit(self, spec, f)
    }

    /// Cores not granted to any running task.
    pub fn free_cores(&self) -> usize {
        self.budget.free()
    }

    /// Cores the kernel's tasks may use in total (cores minus the module reserve).
    pub fn budget_cores(&self) -> usize {
        self.budget.total()
    }

    /// The async I/O handle (D-053).
    pub fn io(&self) -> &IoHandle {
        &self.io
    }

    /// The configuration this runtime was started with.
    pub fn config(&self) -> &RuntimeConfig {
        &self.cfg
    }
}

/// Errors starting the runtime.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RuntimeError {
    /// Zero cores, more I/O threads than cores, a reserve that leaves no
    /// core, and so on.
    #[error("invalid runtime settings: {0}")]
    InvalidConfig(String),
    /// The operating system refused to create threads.
    #[error("could not start threads: {0}")]
    PoolBuild(String),
}

impl RuntimeError {
    /// The catalog code.
    pub fn code(&self) -> ErrorCode {
        match self {
            RuntimeError::InvalidConfig(_) => codes::RUNTIME_INVALID_CONFIG,
            RuntimeError::PoolBuild(_) => codes::RUNTIME_POOL_BUILD,
        }
    }

    /// The category, from the catalog.
    pub fn category(&self) -> fem_ids::Category {
        self.code()
            .category()
            .expect("runtime codes have categories")
    }
}

#[cfg(test)]
mod tests;
