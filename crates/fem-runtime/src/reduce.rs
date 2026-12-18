//! How a range is cut into parts, and the ordered merge (D-054).

use std::ops::Range;

use crate::Determinism;

/// Cuts `0..n` into parts. `FixedThreads`: one part per granted core
/// (fewer if `n` is small). `Full`: parts of exactly `chunk` items, whatever
/// the core count, so the result does not depend on it.
pub(crate) fn parts(n: usize, cores: usize, mode: Determinism) -> Vec<Range<usize>> {
    if n == 0 {
        return Vec::new();
    }
    match mode {
        Determinism::FixedThreads => {
            let k = cores.clamp(1, n);
            (0..k).map(|i| (i * n / k)..((i + 1) * n / k)).collect()
        }
        Determinism::Full { chunk } => {
            let chunk = chunk.max(1);
            (0..n.div_ceil(chunk))
                .map(|i| (i * chunk)..((i + 1) * chunk).min(n))
                .collect()
        }
    }
}

/// Merges part results strictly left to right: `((r0 ⊕ r1) ⊕ r2) ⊕ …`.
pub(crate) fn merge_in_order<T>(results: Vec<T>, merge: impl Fn(T, T) -> T) -> Option<T> {
    results.into_iter().reduce(merge)
}
