//! Async I/O on its own threads, only for pipes, spill and checkpoint
//! files (D-053).

use std::future::Future;

use crate::{RuntimeError, TaskError};

/// Handle to the I/O threads.
#[derive(Debug)]
pub struct IoHandle {
    rt: tokio::runtime::Runtime,
}

impl IoHandle {
    pub(crate) fn new(threads: usize) -> Result<IoHandle, RuntimeError> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(threads)
            .thread_name("fem-io")
            .enable_time()
            // Sockets and child processes of T1 modules run on these threads
            // too (fem-transport, D-081), so the I/O driver is on.
            .enable_io()
            .build()
            .map_err(|e| RuntimeError::PoolBuild(e.to_string()))?;
        Ok(IoHandle { rt })
    }

    /// Runs a future on the I/O threads.
    pub fn spawn<F>(&self, fut: F) -> IoTask<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        let (tx, rx) = crossbeam_channel::bounded(1);
        self.rt.spawn(async move {
            let out = fut.await;
            let _ = tx.send(out);
        });
        IoTask { rx }
    }

    /// The tokio handle, for crates that build their own async I/O on it
    /// (fem-transport, fem-store).
    pub fn tokio(&self) -> &tokio::runtime::Handle {
        self.rt.handle()
    }
}

/// The result of an I/O future.
#[derive(Debug)]
pub struct IoTask<T> {
    rx: crossbeam_channel::Receiver<T>,
}

impl<T> IoTask<T> {
    /// Waits for the result. Call this from the scheduler thread, never from
    /// a compute thread (compute threads never block on async I/O).
    pub fn wait(self) -> Result<T, TaskError> {
        debug_assert!(
            rayon::current_thread_index().is_none(),
            "a compute thread must not block on async I/O"
        );
        self.rx.recv().map_err(|_| TaskError::Panicked {
            message: "I/O task panicked".into(),
        })
    }

    /// The result if it is ready.
    pub fn try_result(&self) -> Option<Result<T, TaskError>> {
        match self.rx.try_recv() {
            Ok(v) => Some(Ok(v)),
            Err(crossbeam_channel::TryRecvError::Empty) => None,
            Err(crossbeam_channel::TryRecvError::Disconnected) => Some(Err(TaskError::Panicked {
                message: "I/O task panicked".into(),
            })),
        }
    }
}
