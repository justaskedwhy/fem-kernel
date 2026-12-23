# example.eigen_direct

A linear solver module in C++: Eigen's sparse LU and Cholesky behind the `linalg`
interface. It builds in both tiers, and the kernel takes the first `[[entry.driver]]`
of the manifest that it can use. It needs Eigen 3.4 or 5 (`libeigen3-dev` on Ubuntu,
`brew install eigen@3` on macOS).

With the SDK installed as in `../../README.md`, from this folder:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=<where the SDK is installed>
cmake --build build && ctest --test-dir build
```

Then, from the repository root and with the kernel and the reference modules built as
in `sdk/python/examples/scipy_direct/README.md`:

```sh
FEM_BUILTIN_MODULES=$PWD/target/modules target/release/fem run \
    examples/E01_poisson/problem.toml \
    --dev --module-dir $PWD/sdk/cpp/examples \
    --set linalg.default.use=example.eigen_direct@^0.1
```

The run ends with `expect pass convergence`, the same check that the built-in solver
has to pass.
