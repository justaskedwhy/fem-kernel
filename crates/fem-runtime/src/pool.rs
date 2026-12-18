//! The shared rayon pool (D-073).

use crate::{Affinity, RuntimeConfig, RuntimeError};

pub(crate) fn build(cfg: &RuntimeConfig) -> Result<rayon::ThreadPool, RuntimeError> {
    let pins = pin_plan(cfg);
    rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.cores)
        .thread_name(|i| format!("fem-compute-{i}"))
        .start_handler(move |i| {
            if let Some(core) = pins.as_ref().and_then(|p| p.get(i)) {
                if !core_affinity::set_for_current(*core) {
                    tracing::warn!(target: "runtime.affinity", thread = i, core = core.id, "could not pin thread");
                }
            }
        })
        .build()
        .map_err(|e| RuntimeError::PoolBuild(e.to_string()))
}

/// Which core each compute thread is pinned to, or `None` for no pinning.
fn pin_plan(cfg: &RuntimeConfig) -> Option<Vec<core_affinity::CoreId>> {
    if cfg.affinity == Affinity::Off {
        return None;
    }
    let available = core_affinity::get_core_ids().filter(|c| !c.is_empty());
    let Some(available) = available else {
        tracing::warn!(target: "runtime.affinity", "thread pinning is not available on this system; ignored");
        return None;
    };
    let n = available.len();
    let ids: Vec<usize> = match &cfg.affinity {
        Affinity::Off => return None,
        Affinity::Compact => (0..cfg.cores).map(|i| i % n).collect(),
        Affinity::Spread => (0..cfg.cores)
            .map(|i| (i * n / cfg.cores.max(1)) % n)
            .collect(),
        Affinity::List(list) => list.iter().map(|c| c % n).collect(),
    };
    Some(ids.into_iter().map(|i| available[i]).collect())
}
