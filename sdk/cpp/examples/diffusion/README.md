# example.diffusion

Element matrices and vectors of `-div(k0 grad u)` in C++, the smallest formulation there
is. Its test compares it with the kernel's reference evaluator on random cells.

With the SDK installed as in `../../README.md`, from this folder:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=<where the SDK is installed>
cmake --build build && ctest --test-dir build
```

With `fem` on the `PATH` when the first `cmake` runs, and the reference modules where it finds
them (`FEM_BUILTIN_MODULES`, see [the examples](../../../../examples/README.md)), `ctest` also
runs the conformance tests with the real kernel. They compare the module with the weak form in
`conformance/problem.toml`. Without `fem`, `cmake` says that they are left out.
