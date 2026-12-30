# fem-kernel

A modular finite element framework. The core pipeline (this kernel, written in
Rust) stays fixed; anyone can write plug-in **modules** in any language (new
mesh systems, elements, solvers, time integrators, writers) and run them
through the standard examples.

A problem is a TOML file with the equation in weak form. The kernel reads it, plans
the run, calls the modules, checks what they return, and assembles, steps and stores.

```sh
cargo build --release -p fem-cli && cargo xtask modules --release
target/release/fem run examples/E01_poisson/problem.toml
target/release/fem new problem mine      # a file of your own that runs as it is
```

**[The user guide](docs/book/src/index.md)** covers installing, problem files, writing
and testing modules, every module type and the standard examples. Read it on GitHub
from [its table of contents](docs/book/src/SUMMARY.md), or build it with
[mdBook](https://rust-lang.github.io/mdBook/): `mdbook serve docs/book --open`.

Status: the kernel, 14 reference modules, the Python and C++ SDKs and the
conformance tests are there (milestones M0 to M6). Nothing is released yet, and
interfaces may still change. [docs/deferred.md](docs/deferred.md) lists what the kernel
refuses for now.

## Layout

| Path | What lives there |
|---|---|
| `crates/` | The 20 kernel crates and a few helpers for modules, one folder each (see [docs/crate-layers.md](docs/crate-layers.md)) |
| `schemas/` | Central JSON Schemas; Rust and SDK types are generated from them |
| `catalog.toml` | Names everyone must agree on: services, error codes, module types |
| `modules/` | Reference modules, each with its own `fem-module.toml` |
| `sdk/` | SDKs for writing modules: Python, C++ (Julia later) |
| `examples/` | Standard examples with their expected results |
| `docs/` | The user guide (`docs/book/`) and developer documentation |

## Building (new to Rust? start here)

1. Install Rust with [rustup](https://rustup.rs). This gives you `cargo`,
   Rust's build tool and package manager.
2. Install a C compiler and the HDF5 library:
   `sudo apt-get install build-essential libhdf5-dev` on Debian and Ubuntu,
   `brew install hdf5` on macOS. On macOS, also tell the build where it is:
   `export HDF5_DIR=$(brew --prefix hdf5)`.
3. From the repository root:

```sh
cargo build                 # compile every crate in the workspace
FEM_SKIP_LARGE_TESTS=1 cargo test   # run the tests, but for one with an array of 4 GiB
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

CI runs the same build, test, fmt and clippy steps on Linux for every
pull request. Warnings fail the build.

## Supported platforms

Linux and macOS. Windows is not supported for now.

## License

Apache-2.0, see [LICENSE](LICENSE). Modules declare their own SPDX license.
