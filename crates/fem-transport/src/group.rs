//! The process group of a module. Each module is started as the leader of a
//! group of its own: what it starts itself joins it, and ends with it.

use std::collections::BTreeSet;
use std::sync::{Mutex, MutexGuard};

use crate::fdpass;

/// The groups that are alive, for [`end_all`].
static ALIVE: Mutex<BTreeSet<i32>> = Mutex::new(BTreeSet::new());

fn alive() -> MutexGuard<'static, BTreeSet<i32>> {
    ALIVE.lock().unwrap_or_else(|p| p.into_inner())
}

/// Ends the group when dropped.
#[derive(Debug)]
pub(crate) struct Group(Option<i32>);

impl Group {
    /// The group that the process `pid` leads.
    pub fn of(pid: Option<u32>) -> Group {
        // 0 and 1 mean other things to `kill`.
        let id = pid.and_then(|p| i32::try_from(p).ok()).filter(|p| *p > 1);
        if let Some(id) = id {
            alive().insert(id);
        }
        Group(id)
    }

    /// Ends every process in it, at once.
    pub fn end(&mut self) {
        if let Some(id) = self.0.take() {
            alive().remove(&id);
            fdpass::kill_group(id);
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        self.end();
    }
}

/// Ends every module process and what they started, for a kernel that has to
/// go at once: nothing is dropped then, and a terminal's Ctrl-C does not
/// reach the groups of modules.
pub fn end_all() {
    for id in std::mem::take(&mut *alive()) {
        fdpass::kill_group(id);
    }
}
