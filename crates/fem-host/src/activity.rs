//! Who is at work: the processes of modules, and the libraries that a call is
//! in. A watchdog on another thread asks for it (D-153).

use std::sync::{Mutex, MutexGuard};

use fem_ids::CallId;

/// The module processes started so far and the library calls under way.
#[derive(Debug, Default)]
pub struct Activity {
    inner: Mutex<Inner>,
}

#[derive(Debug, Default)]
struct Inner {
    processes: Vec<(u32, String)>,
    calls: Vec<(CallId, String)>,
}

impl Activity {
    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A process that runs `module` has started.
    pub(crate) fn started(&self, pid: u32, module: &str) {
        let mut all = self.inner();
        // The system gives the number of an ended process to a new one.
        all.processes.retain(|p| p.0 != pid);
        all.processes.push((pid, module.into()));
    }

    /// A call goes into the library of `module`.
    pub(crate) fn enters(&self, call: CallId, module: &str) {
        self.inner().calls.push((call, module.into()));
    }

    /// The call is back.
    pub(crate) fn leaves(&self, call: CallId) {
        self.inner().calls.retain(|c| c.0 != call);
    }

    /// Process id and module of every process started, ended ones included.
    pub fn processes(&self) -> Vec<(u32, String)> {
        self.inner().processes.clone()
    }

    /// The module whose library is at work in the kernel's own process.
    pub fn library(&self) -> Option<String> {
        self.inner().calls.last().map(|c| c.1.clone())
    }
}
