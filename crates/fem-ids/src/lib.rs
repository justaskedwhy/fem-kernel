//! `fem-ids` (base layer, D-069): the identity "atoms" every crate shares.
//!
//! The foundation crates (L0) may not depend on each other, but several of
//! them must talk about the same things: a task, a memory segment, a lease, an
//! error code. Those small types live here, one layer below everything else.
//!
//! What is in this crate, and nothing more:
//!
//! - Numeric ids ([`TaskId`], [`SegmentId`], [`LeaseId`], [`ObjectId`],
//!   [`CallId`], [`RunId`], [`HistoryId`]). Each is a *newtype*: a struct that
//!   wraps one integer, so the compiler stops you from passing a `TaskId` where
//!   an `ObjectId` is expected.
//! - Name ids ([`ModuleId`], [`StageId`], [`ServiceName`]): shared strings.
//! - [`Hash256`], a 32-byte BLAKE3 content hash (D-067).
//! - [`ErrorCode`] and [`Category`], plus the generated [`codes`] constants
//!   from `schemas/error/catalog.toml` (D-096, D-106).
//! - [`IdGen`], a thread-safe counter that hands out ids starting at 1.
//!
//! On the wire every id is a plain number or string (`#[serde(transparent)]`),
//! so SDKs in other languages see ordinary values.
//!
//! The crate does no parsing, validation or I/O. For example a [`ModuleId`]'s
//! format (`publisher.name`) is checked by fem-host, not here.

#![forbid(unsafe_code)]

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

mod category;
mod gen_catalog;

pub use category::{CatalogEntry, Category, Explain, Level};
pub use gen_catalog::{ERRORS, WARNINGS, codes, warnings};

/// The category of a catalog error code. `None` for the two wrapper codes
/// (`host.service_failed`, `host.module_error`), which take the category of
/// the error they carry, and for codes not in the catalog.
pub fn category_of(code: &str) -> Option<Category> {
    ERRORS
        .binary_search_by(|e| e.code.0.cmp(code))
        .ok()
        .and_then(|i| ERRORS[i].category)
}

/// The catalog entry of an error or a warning. A code that is both has two
/// entries with one explanation; this is the error.
pub fn catalog_entry(code: &str) -> Option<&'static CatalogEntry> {
    let mut all = ERRORS.iter().chain(WARNINGS);
    all.find(|e| e.code.0 == code)
}

/// Largest numeric id ever issued: 2^53 - 1. Languages that keep JSON
/// numbers as doubles (JavaScript, some JSON tools) read every id below this
/// exactly.
pub const MAX_WIRE_ID: u64 = (1 << 53) - 1;

/// Common behaviour of the numeric ids, so [`IdGen`] can hand out any of them.
pub trait NumericId:
    Copy + Eq + Ord + std::hash::Hash + fmt::Debug + Send + Sync + 'static
{
    /// Largest value this id kind may hold.
    const MAX: u64;
    /// Builds the id from a raw number. The caller guarantees `raw <= Self::MAX`.
    fn from_raw(raw: u64) -> Self;
    /// The raw number inside the id.
    fn raw(self) -> u64;
}

// One macro writes every numeric id the same way (LLD section 0).
macro_rules! numeric_id {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        #[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Serialize, Deserialize)]
        #[serde(transparent)] // on the wire: just a number
        pub struct $name(pub $t);

        impl NumericId for $name {
            const MAX: u64 = if (<$t>::MAX as u64) < MAX_WIRE_ID { <$t>::MAX as u64 } else { MAX_WIRE_ID };
            fn from_raw(raw: u64) -> Self {
                debug_assert!(raw <= Self::MAX);
                $name(raw as $t)
            }
            fn raw(self) -> u64 {
                self.0 as u64
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(&self.0, f)
            }
        }
    };
}

numeric_id!(
    /// A kernel task, issued by fem-exec's scheduler and run by fem-runtime.
    TaskId,
    u32
);
numeric_id!(
    /// A memory segment, issued by fem-shm.
    SegmentId,
    u64
);
numeric_id!(
    /// A read or write lease on a segment, issued by a lease arbiter (D-064).
    LeaseId,
    u64
);
numeric_id!(
    /// A published object, issued by fem-store.
    ObjectId,
    u64
);
numeric_id!(
    /// One call into a module, issued by fem-host.
    CallId,
    u64
);
numeric_id!(
    /// One run of the kernel; names the run folder and its checkpoints.
    RunId,
    u64
);
numeric_id!(
    /// A history series a module appends to (D-035).
    HistoryId,
    u64
);

// Name ids: a cheaply clonable shared string (`Arc<str>`).
macro_rules! name_id {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Serialize, Deserialize)]
        #[serde(transparent)] // on the wire: just a string
        pub struct $name(pub Arc<str>);

        impl $name {
            /// Builds the id from any string.
            pub fn new(s: impl Into<Arc<str>>) -> Self {
                $name(s.into())
            }
            /// The id as text.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl From<&str> for $name {
            fn from(s: &str) -> Self {
                $name(s.into())
            }
        }
    };
}

name_id!(
    /// A module's id, chosen by its author, e.g. `"fem.ref.bdf"` (D-105).
    ModuleId
);
name_id!(
    /// A pipeline stage, e.g. `"assemble"`.
    StageId
);
name_id!(
    /// A kernel service name, e.g. `"core.history.append"` (D-115).
    ServiceName
);

/// A 32-byte BLAKE3 content hash (D-067). Printed and sent as 64 lower-case
/// hex characters.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Hash256(pub [u8; 32]);

impl Hash256 {
    /// The hash as 64 lower-case hex characters.
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for b in self.0 {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0xf) as usize] as char);
        }
        s
    }

    /// Reads 64 hex characters (either case). Returns `None` for anything else.
    pub fn from_hex(s: &str) -> Option<Hash256> {
        let bytes = s.as_bytes();
        if bytes.len() != 64 {
            return None;
        }
        let nibble = |c: u8| match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        };
        let mut out = [0u8; 32];
        for (i, pair) in bytes.chunks_exact(2).enumerate() {
            out[i] = (nibble(pair[0])? << 4) | nibble(pair[1])?;
        }
        Some(Hash256(out))
    }
}

impl fmt::Display for Hash256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl fmt::Debug for Hash256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Hash256({})", self.to_hex())
    }
}

impl Serialize for Hash256 {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for Hash256 {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = <std::borrow::Cow<'de, str>>::deserialize(d)?;
        Hash256::from_hex(&s)
            .ok_or_else(|| serde::de::Error::custom("expected 64 hex characters for a Hash256"))
    }
}

/// A stable, dotted error code such as `"units.unknown_symbol"` (D-096).
///
/// Every kernel error enum has `fn code(&self) -> ErrorCode`. Kernel codes are
/// the constants in [`codes`]; use [`category_of`] to look up a code's
/// [`Category`]. The code is serialized as a plain string. Codes from modules
/// arrive at run time and are not `'static`; fem-schema's `ErrorObject` keeps
/// those as `String`.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct ErrorCode(pub &'static str);

impl ErrorCode {
    /// The code as text.
    pub const fn as_str(self) -> &'static str {
        self.0
    }

    /// The code's category, from the catalog. `None` for the two wrapper
    /// codes whose category comes from the error they carry, and for codes
    /// not in the catalog.
    pub fn category(self) -> Option<Category> {
        category_of(self.0)
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl Serialize for ErrorCode {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.0)
    }
}

/// Hands out ids of one kind in order, starting at 1 (0 is never issued, so 0
/// can mean "none" on the wire). Safe to share between threads.
///
/// One generator per id kind per run. Ids that affect results must be issued
/// in resource-graph order by the caller (D-054); the generator itself only
/// promises uniqueness.
pub struct IdGen<T: NumericId> {
    next: AtomicU64,
    _kind: PhantomData<fn() -> T>,
}

impl<T: NumericId> IdGen<T> {
    /// A generator whose first id is 1.
    pub const fn new() -> Self {
        IdGen {
            next: AtomicU64::new(1),
            _kind: PhantomData,
        }
    }

    /// The next id.
    ///
    /// # Panics
    ///
    /// Panics if the id kind is exhausted (`T::MAX` ids were issued). That is
    /// a kernel bug: no run issues 2^32 tasks or 2^53 objects.
    pub fn next(&self) -> T {
        let raw = self.next.fetch_add(1, Ordering::Relaxed);
        assert!(
            raw <= T::MAX,
            "IdGen exhausted for {}",
            std::any::type_name::<T>()
        );
        T::from_raw(raw)
    }

    /// How many ids were issued so far.
    pub fn issued(&self) -> u64 {
        self.next.load(Ordering::Relaxed).saturating_sub(1)
    }
}

impl<T: NumericId> Default for IdGen<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: NumericId> fmt::Debug for IdGen<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IdGen")
            .field("kind", &std::any::type_name::<T>())
            .field("issued", &self.issued())
            .finish()
    }
}

#[cfg(test)]
mod tests;
