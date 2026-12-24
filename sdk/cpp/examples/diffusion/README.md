# example.diffusion

Element matrices and vectors of `-div(k0 grad u)` in C++, the smallest formulation there
is. Its test compares it with the kernel's reference evaluator on random cells.

With the SDK installed as in `../../README.md`, from this folder:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=<where the SDK is installed>
cmake --build build && ctest --test-dir build
```
