//! Errors of the object store, each with its catalog code (error catalog,
//! "Memory and objects").

use fem_ids::{Category, ErrorCode, HistoryId, ObjectId, codes};
use fem_pxf::PxfError;
use fem_shm::ShmError;

/// Shorthand for results of this crate.
pub type Result<T> = std::result::Result<T, StoreError>;

/// Everything fem-store can refuse.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StoreError {
    /// Nothing more can be spilled and the request still does not fit.
    #[error(
        "memory budget exhausted: {need} bytes needed, {free} free of {limit}; biggest holders: {holders}"
    )]
    OverBudget {
        /// Bytes asked for.
        need: u64,
        /// Bytes free after spilling everything that could be spilled.
        free: u64,
        /// The budget limit.
        limit: u64,
        /// The biggest holders by owner, largest first.
        holders: String,
    },
    /// A reservation larger than what the whole budget can ever give.
    #[error(
        "reservation of {bytes} bytes for {owner} can never fit: {reserved} bytes already reserved, limit {limit}"
    )]
    ReserveImpossible {
        /// Bytes asked for.
        bytes: u64,
        /// Who asked.
        owner: String,
        /// Bytes already promised to others.
        reserved: u64,
        /// The budget limit.
        limit: u64,
    },
    /// fem-shm refused the memory.
    #[error("allocation failed: {0}")]
    Alloc(#[from] ShmError),
    /// Writing a spill file failed.
    #[error("spill write to {path} failed: {msg}")]
    SpillIo {
        /// The spill file.
        path: String,
        /// What went wrong.
        msg: String,
    },
    /// No object with this id.
    #[error("object {0} is not in the store")]
    NotFound(ObjectId),
    /// The history is at its capacity, or the budget has no room for it.
    #[error("history {id} is full: {reason}")]
    HistoryFull {
        /// The history.
        id: HistoryId,
        /// Capacity reached or budget exhausted.
        reason: String,
    },
    /// No history with this id.
    #[error("history {0} is not open")]
    HistoryUnknown(HistoryId),
    /// No qp_state field with this name.
    #[error("qp_state field {0:?} is not open")]
    QpUnknown(String),
    /// A read, combine or drop names entries that are not stored.
    #[error("history {id}: {msg}")]
    HistoryRange {
        /// The history.
        id: HistoryId,
        /// What was asked and what is there.
        msg: String,
    },
    /// An entry has the wrong length or dtype.
    #[error("history {id}: {msg}")]
    HistoryShape {
        /// The history (0 when the history is being opened).
        id: HistoryId,
        /// What was expected and what was given.
        msg: String,
    },
    /// A cache file failed its hash check; it was removed.
    #[error("cache entry {path} is corrupt and was removed: {msg}")]
    CacheCorrupt {
        /// The cache file.
        path: String,
        /// What the check found.
        msg: String,
    },
    /// Writing a checkpoint failed.
    #[error("checkpoint write to {path} failed: {msg}")]
    Checkpoint {
        /// The checkpoint folder.
        path: String,
        /// What went wrong.
        msg: String,
    },
    /// A checkpoint folder without its manifest (the run stopped while
    /// writing it).
    #[error("checkpoint {path} is incomplete (no manifest)")]
    CheckpointIncomplete {
        /// The checkpoint folder.
        path: String,
    },
    /// Reading a checkpoint back failed.
    #[error("restore from {path} failed: {msg}")]
    Restore {
        /// The checkpoint folder.
        path: String,
        /// What went wrong.
        msg: String,
    },
    /// A PXF encode or decode error.
    #[error(transparent)]
    Pxf(#[from] PxfError),
}

impl StoreError {
    /// The catalog code.
    pub fn code(&self) -> ErrorCode {
        match self {
            StoreError::OverBudget { .. } => codes::STORE_OVER_BUDGET,
            StoreError::ReserveImpossible { .. } => codes::STORE_RESERVE_IMPOSSIBLE,
            StoreError::Alloc(_) => codes::STORE_ALLOC,
            StoreError::SpillIo { .. } => codes::STORE_SPILL_IO,
            StoreError::NotFound(_) | StoreError::QpUnknown(_) => codes::STORE_NOT_FOUND,
            StoreError::HistoryFull { .. } => codes::STORE_HISTORY_FULL,
            StoreError::HistoryUnknown(_) => codes::STORE_HISTORY_UNKNOWN,
            StoreError::HistoryRange { .. } => codes::STORE_HISTORY_RANGE,
            StoreError::HistoryShape { .. } => codes::STORE_HISTORY_SHAPE,
            StoreError::CacheCorrupt { .. } => codes::STORE_CACHE_CORRUPT,
            StoreError::Checkpoint { .. } => codes::STORE_CHECKPOINT,
            StoreError::CheckpointIncomplete { .. } => codes::STORE_CHECKPOINT_INCOMPLETE,
            StoreError::Restore { .. } => codes::STORE_RESTORE,
            StoreError::Pxf(e) => e.code(),
        }
    }

    /// The category of the code.
    pub fn category(&self) -> Category {
        self.code().category().unwrap_or(Category::Internal)
    }

    pub(crate) fn spill_io(path: &std::path::Path, e: impl std::fmt::Display) -> StoreError {
        StoreError::SpillIo {
            path: path.display().to_string(),
            msg: e.to_string(),
        }
    }

    pub(crate) fn checkpoint(path: &std::path::Path, e: impl std::fmt::Display) -> StoreError {
        StoreError::Checkpoint {
            path: path.display().to_string(),
            msg: e.to_string(),
        }
    }

    pub(crate) fn restore(path: &std::path::Path, e: impl std::fmt::Display) -> StoreError {
        StoreError::Restore {
            path: path.display().to_string(),
            msg: e.to_string(),
        }
    }
}
