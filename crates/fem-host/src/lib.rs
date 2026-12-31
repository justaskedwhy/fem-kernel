//! fem-host: modules (LLD 11). The registry and `modules.lock` (D-016,
//! D-105), one [`ModuleHandle`] per tier (T0 files, T1 a process on a
//! socket, T2 a library through `fem_module.h`, D-088), the service table
//! and broker for a module's requests (D-029, D-098), batches (D-101), the
//! lease arbiter for module calls (D-064, D-068), the hash check of shared
//! inputs where the OS has no seals (D-065), dev mode (D-023, D-116) and
//! the plugs that let modules stand in for kernel traits.
//!
//! The usual flow, as fem-exec drives it:
//!
//! ```no_run
//! # use fem_host::*;
//! # fn f(host: &Host) -> Result<(), fem_schema::ErrorObject> {
//! let la = host.start("test.linalg", "linalg.default", serde_json::json!({}))?;
//! let out = host.call(la, CallSpec::run("setup"))?;
//! # let _ = out; Ok(()) }
//! ```
//!
//! Calls are synchronous: the module's requests are served on the thread
//! that made the call, while the I/O threads keep the sockets moving
//! (D-053). One call at a time per instance (D-087).

// Errors are ErrorObjects, the wire type of D-096, everywhere in this
// crate: they travel to modules and into run.json unchanged. They are
// large, but rare; boxing them would only add noise.
#![allow(clippy::result_large_err)]

pub mod abi;
pub mod activity;
pub mod arbiter;
pub mod batch;
pub mod calls;
pub mod checkpoints;
pub mod dev;
pub mod fit;
pub mod formulation;
pub mod handle;
pub mod host;
pub mod known;
pub mod negotiate;
pub mod plugs;
pub mod record;
pub mod registry;
pub mod services;
pub mod space;
pub mod usage;

pub use abi::{ABI_VERSION, T2Handle};
pub use arbiter::ModuleArbiter;
pub use batch::{BatchExecutor, EntryResult};
pub use calls::{CallLog, ModuleTotal};
pub use fem_transport::end_all as end_all_modules;
pub use handle::{
    CallbackReply, Callbacks, ModuleHandle, NoCallbacks, Request, Response, T0Handle, T1Handle,
    Tier, list_item,
};
pub use host::{
    CallOutput, CallSpec, Called, Host, HostConfig, Instance, InstanceId, KERNEL_API, Observer,
    TimeStep, UnitsCheck,
};
pub use known::{KNOWN_MODULES, KnownModules, Trust};
pub use registry::{
    CONFORMANCE_SUITE, DiffLine, GivenModule, LOCK_FILE, LockState, MANIFEST_FILE, ModuleRecord,
    ModulesLock, OpenModule, Origin, Registry, SearchPath, UpdatePolicy, check_lock,
    check_module_id, diff, load_module, tree_files, tree_hash,
};
pub use services::{FnService, ObjTable, ServiceCtx, ServiceProvider, ServiceSet, ServiceTable};
