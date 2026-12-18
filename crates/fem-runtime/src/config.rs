//! Runtime settings (D-071, D-072, D-094).

use crate::RuntimeError;

/// How the runtime is set up. Every field is also a problem-file key under
/// `[runtime]` and a CLI flag; fem-plan resolves the precedence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// Compute threads = cores in the budget. Default: physical cores minus
    /// one, at least one (D-072).
    pub cores: usize,
    /// Async I/O threads. Default 2 (D-071).
    pub io_threads: usize,
    /// How parallel reductions are cut (D-054).
    pub determinism: Determinism,
    /// Pin compute threads to cores. Default off (D-094). On macOS pinning
    /// is not available and this setting is ignored.
    pub affinity: Affinity,
    /// Cores kept back from kernel tasks for modules that run at the same
    /// time. Default 0 (D-094).
    pub module_reserve: usize,
}

/// How `par_reduce` cuts its range (D-054).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Determinism {
    /// One part per granted core: the same result for the same thread count.
    /// The default.
    FixedThreads,
    /// Parts of exactly `chunk` items, whatever the core count: the same
    /// result for any thread count (`--deterministic`).
    Full {
        /// Items per part (default 1024, D-071).
        chunk: usize,
    },
}

/// Thread pinning (D-094).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum Affinity {
    /// No pinning (default).
    #[default]
    Off,
    /// Thread i on core i.
    Compact,
    /// Threads spread evenly over all cores.
    Spread,
    /// Thread i on the i-th listed core (e.g. parsed from "0-7").
    List(Vec<usize>),
}

impl Affinity {
    /// Parses `off`, `compact`, `spread` or a core list such as `"0-3,8"`.
    pub fn parse(text: &str) -> Result<Affinity, RuntimeError> {
        let bad = || {
            RuntimeError::InvalidConfig(format!(
                "affinity {text:?}: expected off, compact, spread or a core list"
            ))
        };
        match text.trim() {
            "off" => return Ok(Affinity::Off),
            "compact" => return Ok(Affinity::Compact),
            "spread" => return Ok(Affinity::Spread),
            _ => {}
        }
        let mut cores = Vec::new();
        for part in text.split(',') {
            let part = part.trim();
            if let Some((a, b)) = part.split_once('-') {
                let (a, b): (usize, usize) = (
                    a.trim().parse().map_err(|_| bad())?,
                    b.trim().parse().map_err(|_| bad())?,
                );
                if a > b {
                    return Err(bad());
                }
                cores.extend(a..=b);
            } else {
                cores.push(part.parse().map_err(|_| bad())?);
            }
        }
        if cores.is_empty() {
            Err(bad())
        } else {
            Ok(Affinity::List(cores))
        }
    }
}

/// Default chunk for `--deterministic` (D-071).
pub const DEFAULT_CHUNK: usize = 1024;

impl RuntimeConfig {
    /// The defaults for this machine: physical cores minus one (at least one),
    /// two I/O threads (fewer on a one-core budget), fixed-thread determinism.
    pub fn auto() -> RuntimeConfig {
        let cores = num_cpus::get_physical().saturating_sub(1).max(1);
        RuntimeConfig::with_cores(cores)
    }

    /// Defaults with an explicit core count (`--threads`).
    pub fn with_cores(cores: usize) -> RuntimeConfig {
        RuntimeConfig {
            cores,
            io_threads: 2.min(cores.max(1)),
            determinism: Determinism::FixedThreads,
            affinity: Affinity::Off,
            module_reserve: 0,
        }
    }

    /// Checks the settings; the runtime refuses to start otherwise.
    pub fn validate(&self) -> Result<(), RuntimeError> {
        let bad = |m: String| Err(RuntimeError::InvalidConfig(m));
        if self.cores == 0 {
            return bad("threads must be at least 1".into());
        }
        if self.io_threads == 0 {
            return bad("io_threads must be at least 1".into());
        }
        if self.io_threads > self.cores {
            return bad(format!(
                "io_threads ({}) is more than threads ({})",
                self.io_threads, self.cores
            ));
        }
        if self.module_reserve >= self.cores {
            return bad(format!(
                "module_reserve ({}) leaves no core for the kernel (threads = {})",
                self.module_reserve, self.cores
            ));
        }
        if let Determinism::Full { chunk: 0 } = self.determinism {
            return bad("deterministic_chunk must be at least 1".into());
        }
        if let Affinity::List(list) = &self.affinity {
            if list.len() < self.cores {
                return bad(format!(
                    "affinity lists {} cores for {} threads",
                    list.len(),
                    self.cores
                ));
            }
        }
        Ok(())
    }
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        RuntimeConfig::auto()
    }
}
