//! The log of calls, for `run.json`. A run of a million steps makes millions
//! of them, so a run keeps the first and the last ones, and the totals of
//! every module over all.

use std::collections::{BTreeMap, VecDeque};

use fem_ids::CallId;
use serde_json::{Map, Value};

/// One entry of the call log, for `run.json` (D-091).
#[derive(Clone, Debug, PartialEq)]
pub struct CallLog {
    /// The call (module calls) or the request (service calls).
    pub call: CallId,
    /// The module that ran, or that asked for the service.
    pub module: String,
    /// `run:<operation>`, a lifecycle method, or a service name.
    pub method: String,
    /// Stage.
    pub stage: Option<String>,
    /// The call this one was nested in.
    pub parent: Option<CallId>,
    /// Inputs: port = content hash.
    pub inputs: Vec<(String, String)>,
    /// Manifest of the module that ran, or asked for the service.
    pub manifest: String,
    /// Of a service: its version and who provides it, `kernel` or a module.
    pub service: Option<(String, String)>,
    /// Params; long ones as hash and size.
    pub params: Map<String, Value>,
    /// The seeds of random numbers among the params of the call and of the
    /// slot.
    pub seeds: Map<String, Value>,
    /// Size of the inputs and outputs.
    pub bytes: (u64, u64),
    /// Most memory the module's process held during the call.
    pub peak_memory: Option<u64>,
    /// Seconds.
    pub duration_s: f64,
    /// Of these, what the kernel took around the module: checks, leases,
    /// and copies into shared memory.
    pub around_s: f64,
    /// What the module measured itself (`metrics` of its result).
    pub metrics: Map<String, Value>,
    /// Succeeded.
    pub ok: bool,
}

/// What a module cost: its calls, their time and data, and the most memory
/// its process held in one of them. A call made during another counts in
/// both.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModuleTotal {
    /// Calls of the module.
    pub calls: u64,
    /// Services it asked for.
    pub services: u64,
    /// Seconds in its calls.
    pub seconds: f64,
    /// Of these, what the kernel took around the module.
    pub around_s: f64,
    /// Size of the inputs and outputs.
    pub bytes: (u64, u64),
    /// Most memory its process held during a call.
    pub peak_memory: Option<u64>,
}

/// The log: the first and the last calls, half of `kept` each.
#[derive(Debug, Default)]
pub(crate) struct CallBook {
    kept: Option<usize>,
    first: Vec<CallLog>,
    last: VecDeque<CallLog>,
    pub left_out: u64,
    pub totals: BTreeMap<String, ModuleTotal>,
}

impl CallBook {
    pub fn new(kept: Option<usize>) -> CallBook {
        CallBook {
            kept,
            ..CallBook::default()
        }
    }

    pub fn push(&mut self, c: CallLog) {
        let t = self.totals.entry(c.module.clone()).or_default();
        if c.service.is_some() {
            t.services += 1;
        } else {
            t.calls += 1;
            t.seconds += c.duration_s;
            t.around_s += c.around_s;
            t.bytes = (t.bytes.0 + c.bytes.0, t.bytes.1 + c.bytes.1);
            t.peak_memory = t.peak_memory.max(c.peak_memory);
        }
        let half = self.kept.map_or(usize::MAX, |n| n.div_ceil(2));
        if self.first.len() < half {
            self.first.push(c);
            return;
        }
        self.last.push_back(c);
        if self.last.len() > half {
            self.last.pop_front();
            self.left_out += 1;
        }
    }

    pub fn list(&self) -> Vec<CallLog> {
        self.first.iter().chain(&self.last).cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(n: u64) -> CallLog {
        CallLog {
            call: CallId(n),
            module: "a@1.0.0".into(),
            method: "run:step".into(),
            stage: None,
            parent: None,
            inputs: vec![],
            manifest: String::new(),
            service: None,
            params: Map::new(),
            seeds: Map::new(),
            bytes: (10, 1),
            peak_memory: Some(n),
            duration_s: 0.5,
            around_s: 0.0,
            metrics: Map::new(),
            ok: true,
        }
    }

    #[test]
    fn a_long_run_keeps_the_first_and_the_last_calls() {
        let mut b = CallBook::new(Some(4));
        (0..100).for_each(|n| b.push(call(n)));
        let of = |b: &CallBook| b.list().iter().map(|c| c.call.0).collect::<Vec<_>>();
        assert_eq!(of(&b), [0, 1, 98, 99]);
        assert_eq!(b.left_out, 96);
        let t = &b.totals["a@1.0.0"];
        assert_eq!((t.calls, t.seconds, t.bytes), (100, 50.0, (1000, 100)));
        assert_eq!(t.peak_memory, Some(99));
        let mut all = CallBook::new(None);
        (0..100).for_each(|n| all.push(call(n)));
        assert_eq!((all.list().len(), all.left_out), (100, 0));
    }
}
