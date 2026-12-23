//! TaskSpec, TaskCtx, TaskHandle; catches panics inside tasks.

use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use fem_ids::{ErrorCode, TaskId, codes};

use crate::budget::Grant;
use crate::reduce::{merge_in_order, parts};
use crate::{Determinism, Runtime};

/// How many cores a task wants.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TaskMode {
    /// One core.
    Single,
    /// Up to `max_cores` cores, as many as are free.
    Parallel {
        /// Upper bound on granted cores.
        max_cores: usize,
    },
}

/// What fem-exec's scheduler hands over with each task.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TaskSpec {
    /// The task's id (issued in resource-graph order, D-054).
    pub id: TaskId,
    /// Short name for logs, e.g. `"assemble"`.
    pub name: &'static str,
    /// Cores wanted.
    pub mode: TaskMode,
}

/// Why a task did not produce a result.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TaskError {
    /// The task saw its cancel flag and stopped.
    #[error("task cancelled")]
    Cancelled,
    /// The task panicked: a kernel bug. The pool keeps working.
    #[error("task panicked: {message}")]
    Panicked {
        /// The panic message.
        message: String,
    },
    /// The task's own error, carried as a code and a message. fem-runtime
    /// cannot see fem-schema's ErrorObject (same layer); fem-exec rebuilds it.
    #[error("[{code}] {message}")]
    Failed {
        /// The task's error code.
        code: ErrorCode,
        /// Its message.
        message: String,
    },
    /// No core was free, so the task did not start.
    #[error("no free core for the task (wanted {requested}, {free} free)")]
    Refused {
        /// Cores the task asked for.
        requested: usize,
        /// Cores free at that moment.
        free: usize,
    },
}

impl TaskError {
    /// The catalog code (for `Failed`, the task's own code).
    pub fn code(&self) -> ErrorCode {
        match self {
            TaskError::Cancelled => codes::RUNTIME_CANCELLED,
            TaskError::Panicked { .. } => codes::RUNTIME_PANICKED,
            TaskError::Failed { code, .. } => *code,
            TaskError::Refused { .. } => codes::RUNTIME_BUDGET,
        }
    }
}

/// Given to the running task: its granted cores and the parallel helpers.
#[derive(Debug)]
pub struct TaskCtx {
    id: TaskId,
    cores: usize,
    determinism: Determinism,
    cancel: Arc<AtomicBool>,
}

impl TaskCtx {
    /// The task's id.
    pub fn id(&self) -> TaskId {
        self.id
    }

    /// Cores granted to this task.
    pub fn cores(&self) -> usize {
        self.cores
    }

    /// True once the task was cancelled. Check it between chunks of work.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }

    /// Runs `body` over parts of `0..n` on at most [`TaskCtx::cores`]
    /// threads. Parts after a cancel are skipped.
    pub fn par_for(&self, n: usize, body: impl Fn(Range<usize>) + Sync) {
        let ranges = parts(n, self.cores * 4, Determinism::FixedThreads);
        self.run_parts(&ranges, |r| {
            if !self.is_cancelled() {
                body(r);
            }
        });
    }

    /// Splits `0..n` into fixed parts, maps each, and merges the results in
    /// part order (D-054). Floating-point results are bit for bit the same
    /// for the same core count (`FixedThreads`) or for any core count
    /// (`Full`). Returns `map(0..0)` when `n` is 0.
    pub fn par_reduce<T: Send>(
        &self,
        n: usize,
        map: impl Fn(Range<usize>) -> T + Sync,
        merge: impl Fn(T, T) -> T,
    ) -> T {
        let ranges = parts(n, self.cores, self.determinism);
        if ranges.is_empty() {
            return map(0..0);
        }
        let slots: Vec<std::sync::Mutex<Option<T>>> =
            ranges.iter().map(|_| std::sync::Mutex::new(None)).collect();
        self.run_parts_indexed(&ranges, |i, r| {
            let v = map(r);
            *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(v);
        });
        let results: Vec<T> = slots
            .into_iter()
            .map(|m| {
                m.into_inner()
                    .unwrap_or_else(|e| e.into_inner())
                    .expect("every part ran")
            })
            .collect();
        merge_in_order(results, merge).expect("at least one part")
    }

    fn run_parts(&self, ranges: &[Range<usize>], f: impl Fn(Range<usize>) + Sync) {
        self.run_parts_indexed(ranges, |_, r| f(r));
    }

    /// At most `cores` workers pull parts in order from a shared counter.
    fn run_parts_indexed(&self, ranges: &[Range<usize>], f: impl Fn(usize, Range<usize>) + Sync) {
        debug_assert!(
            tokio::runtime::Handle::try_current().is_err(),
            "I/O threads must not run compute loops"
        );
        let next = AtomicUsize::new(0);
        let worker = || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(r) = ranges.get(i) else { break };
                f(i, r.clone());
            }
        };
        let workers = self.cores.min(ranges.len()).max(1);
        if workers == 1 {
            worker();
            return;
        }
        rayon::scope(|s| {
            for _ in 1..workers {
                s.spawn(|_| worker());
            }
            worker();
        });
    }
}

/// Handle to a submitted task's result.
#[derive(Debug)]
pub struct TaskHandle<R> {
    rx: crossbeam_channel::Receiver<Result<R, TaskError>>,
    cancel: Arc<AtomicBool>,
    done: Option<Result<R, TaskError>>,
}

impl<R> TaskHandle<R> {
    /// Waits for the task to finish.
    pub fn wait(mut self) -> Result<R, TaskError> {
        if let Some(r) = self.done.take() {
            return r;
        }
        self.rx.recv().unwrap_or_else(|_| {
            Err(TaskError::Panicked {
                message: "task vanished".into(),
            })
        })
    }

    /// The result if the task has finished. Returns it once.
    pub fn try_result(&mut self) -> Option<Result<R, TaskError>> {
        if let Some(r) = self.done.take() {
            return Some(r);
        }
        match self.rx.try_recv() {
            Ok(r) => Some(r),
            Err(crossbeam_channel::TryRecvError::Empty) => None,
            Err(crossbeam_channel::TryRecvError::Disconnected) => Some(Err(TaskError::Panicked {
                message: "task vanished".into(),
            })),
        }
    }

    /// Asks the task to stop; it stops at its next check of
    /// [`TaskCtx::is_cancelled`] (cancellation is cooperative).
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }
}

pub(crate) fn submit<R, F>(rt: &Runtime, spec: TaskSpec, f: F) -> TaskHandle<R>
where
    F: FnOnce(&TaskCtx) -> Result<R, TaskError> + Send + 'static,
    R: Send + 'static,
{
    let (tx, rx) = crossbeam_channel::bounded(1);
    let cancel = Arc::new(AtomicBool::new(false));
    let want = match spec.mode {
        TaskMode::Single => 1,
        TaskMode::Parallel { max_cores } => max_cores.max(1),
    };
    let Some(cores) = rt.budget.grant(want) else {
        let refused = TaskError::Refused {
            requested: want,
            free: rt.budget.free(),
        };
        return TaskHandle {
            rx,
            cancel,
            done: Some(Err(refused)),
        };
    };
    let grant = Grant {
        budget: rt.budget.clone(),
        cores,
    };
    let ctx = TaskCtx {
        id: spec.id,
        cores,
        determinism: rt.cfg.determinism,
        cancel: cancel.clone(),
    };
    rt.pool.spawn(move || {
        // The panic is caught below, so the cores always come back.
        let span = tracing::debug_span!("runtime.task", id = spec.id.0, name = spec.name, cores);
        let _enter = span.enter();
        let result = match catch_unwind(AssertUnwindSafe(|| f(&ctx))) {
            Ok(r) => r,
            Err(payload) => {
                let message = panic_message(&payload);
                tracing::error!(target: "runtime.task", id = spec.id.0, name = spec.name, %message, "task panicked");
                Err(TaskError::Panicked { message })
            }
        };
        // Give the cores back before the result is visible, so a caller that
        // has seen the result also sees the cores free.
        drop(grant);
        let _ = tx.send(result);
    });
    TaskHandle {
        rx,
        cancel,
        done: None,
    }
}

fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}
