//! `fem-transport` (layer L2): moves messages and data between the kernel
//! and out-of-process modules (D-081). It knows how to talk, not what a call
//! means: which method, when and with which leases is fem-host's job.
//!
//! | Tier | What fem-transport does |
//! |------|-------------------------|
//! | T0 | writes inputs as HDF5 files in a call folder, runs the command, reads the outputs ([`t0`]) |
//! | T1 | starts the process once, keeps a Unix socket open, sends framed JSON-RPC, hands over shared memory ([`ModuleProcess`]) |
//! | T2 | nothing: in-process C ABI calls are fem-host's |
//!
//! Wire format: a u32 little-endian length, then UTF-8 JSON, at most 16 MiB
//! ([`frame`]). Arrays never travel inside frames, only `shm://` refs; the
//! memory itself goes over the same socket as a descriptor (SCM_RIGHTS),
//! once per segment ([`fdpass`]). A module's stdout and stderr go to the
//! run log, tagged with its id, and never interfere with the protocol.
//!
//! The module finds its socket at descriptor 3 (`FEM_SOCKET_FD=3`) and its
//! core grant in `FEM_THREADS`. Each module leads a process group of its own,
//! and the whole group ends with it.

// This crate is one of the two places where `unsafe` code is allowed (D-019):
// descriptor passing and the child-process setup, all in `fdpass`.
#![allow(unsafe_code)]

mod error;
pub mod fdpass;
pub mod frame;
mod group;
mod message;
mod process;
pub mod t0;

pub use error::{Result, TransportError};
pub use group::end_all;
pub use message::{Id, Message, RpcError};
pub use process::{Handler, MAX_LINE, ModuleProcess, NoServices, Reply, STDERR_TAIL, SpawnSpec};
pub use t0::{T0Call, T0Output};

#[cfg(test)]
mod tests;
