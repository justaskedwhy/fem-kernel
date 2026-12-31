//! `fem-store` (layer L2): every object the kernel holds, and the memory
//! budget they must fit in (D-056, D-065, D-066).
//!
//! - **Budget**: bytes in use (counted by fem-shm's release hook), bytes
//!   reserved at plan time, warnings when use looks wrong.
//! - **Object table**: immutable PXF objects by id, deduplicated by content
//!   hash, in RAM or spilled to bin files (furthest next use first, D-079).
//! - **History** (D-035, D-080): series of vectors a module appends to and
//!   drops from; weighted sums run inside the kernel with Kahan summation.
//! - **Cache** (D-039) and **checkpoints**.
//! - **Step staging** (D-099, D-101): a step's history changes and qp_state
//!   writes are kept or discarded together.
//!
//! fem-store is mechanism only: it never decides what a module keeps or
//! when it lets go; it does what it is asked and says no when there is no
//! room.
//!
//! ```
//! use fem_store::{Store, StoreConfig, Owner};
//! let dir = tempfile::tempdir().unwrap();
//! let mut cfg = StoreConfig::new(dir.path().join("spill"), dir.path().join("cache"));
//! cfg.limit = 1 << 20;
//! let mut store = Store::new(cfg).unwrap();
//! let r = store.reserve(1000, Owner::Kernel("mesh")).unwrap();
//! assert_eq!(store.budget().reserved(), 1000);
//! drop(r);
//! assert_eq!(store.budget().reserved(), 0);
//! ```

#![forbid(unsafe_code)]

mod budget;
mod cache;
mod checkpoint;
mod error;
mod history;
mod stage;
mod store;

pub use budget::{
    Budget, Machine, Owner, Reservation, SPILL_AT, StoreHook, StoreWarning, default_limit, machine,
    share_of_ram,
};
pub use cache::CacheKey;
pub use checkpoint::{MANIFEST, RestoreReport};
pub use error::{Result, StoreError};
pub use history::{HistoryInfo, MAX_ENTRIES_PER_CHUNK, SumMode};
pub use stage::{StateSet, StepStage};
pub use store::{EntryInfo, Residence, StageTick, Store, StoreConfig};

#[cfg(test)]
mod tests;
