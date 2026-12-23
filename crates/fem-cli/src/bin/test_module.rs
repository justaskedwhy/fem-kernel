//! The fem-host test module, built again here so fem-cli's end-to-end
//! tests can start it (Cargo gives integration tests only their own
//! crate's binaries). Not shipped; see crates/fem-host/src/bin/test_module.rs.

#[path = "../../../fem-host/src/bin/test_module.rs"]
mod inner;

fn main() {
    inner::main()
}
