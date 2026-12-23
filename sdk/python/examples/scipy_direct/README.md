# example.scipy_direct

A linear solver module in Python: scipy's sparse LU behind the `linalg`
interface. The whole module is `scipy_direct/__init__.py`.

From the repository root, with Rust, Python 3.10 or newer and the HDF5 library
(`libhdf5-dev` on Ubuntu, `brew install hdf5` on macOS):

```sh
cargo build --release -p fem-cli
cargo xtask modules --out target/modules

python3 -m venv target/venv
. target/venv/bin/activate
pip install ./sdk/python scipy

FEM_BUILTIN_MODULES=$PWD/target/modules target/release/fem run \
    examples/E01_poisson/problem.toml \
    --dev --module-dir $PWD/sdk/python/examples \
    --set linalg.default.use=example.scipy_direct@^0.1
```

The run ends with `expect pass convergence`, the same check that the built-in
solver has to pass. `--dev` lets a module run that is not pinned in
`modules.lock`; `--module-dir` must be an absolute path or relative to the
project folder.
