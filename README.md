# fem-kernel

A modular finite element framework. The core pipeline (this kernel, written in
Rust) stays fixed; anyone can write plug-in **modules** in any language (new
mesh systems, elements, solvers, time integrators, writers) and run them
through the standard examples.

Status: **milestone M1, base crates.** `fem-ids`, `fem-units`, `fem-schema`,
`fem-runtime` and `fem-shm` are implemented and tested. The other crates are
still empty (M2 onwards).

## Layout

| Path | What lives there |
|---|---|
| `crates/` | The 16 kernel crates, one folder each (see [docs/crate-layers.md](docs/crate-layers.md)) |
| `schemas/` | Central JSON Schemas; Rust and SDK types are generated from them |
| `catalog.toml` | Names everyone must agree on: services, error codes, module types |
| `modules/` | Reference modules, each with its own `fem-module.toml` |
| `sdk/` | SDKs for writing modules: Python, C++ (Julia later) |
| `examples/` | Standard examples E1 to E17 with their expected results |
| `docs/` | Developer documentation |

## Building (new to Rust? start here)

1. Install Rust with [rustup](https://rustup.rs). This gives you `cargo`,
   Rust's build tool and package manager.
2. From the repository root:

```sh
cargo build                 # compile every crate in the workspace
cargo test                  # run all tests
cargo run -p fem-cli        # run the `fem` command line tool
cargo fmt --all             # format the code (rules in rustfmt.toml)
cargo clippy --all-targets  # Rust's linter: catches common mistakes
cargo xtask gen             # regenerate Rust types from schemas/ (see schemas/README.md)
cargo xtask check           # fail if the generated files are out of date
```

A **crate** is Rust's unit of compilation, like a library or package. A
**workspace** is a group of crates built together; it is defined in the root
`Cargo.toml` and shares one `Cargo.lock` (exact dependency versions) and one
`target/` build folder.

CI runs the same build, test, fmt and clippy steps on Linux and macOS for every
pull request. Warnings fail the build.

## Supported platforms

Linux and macOS. Windows is not supported for now.

## License

Apache-2.0, see [LICENSE](LICENSE). Modules declare their own SPDX license.
