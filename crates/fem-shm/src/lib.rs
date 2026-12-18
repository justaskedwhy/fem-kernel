//! `fem-shm` (layer L0): Shared memory segments, mmap, pointer views and the release hook.
//!
//! Milestone M0 placeholder: this crate is empty on purpose. It exists so the
//! workspace and its dependency layers build and are checked by CI.

// This crate is one of the two places where `unsafe` code is allowed (D-019).
#![allow(unsafe_code)]

#[cfg(test)]
mod tests {
    #[test]
    fn crate_builds() {}
}
