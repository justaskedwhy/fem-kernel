# example.backward_euler

A time integrator in C++: backward Euler with a step size chosen from an error
estimate. It shows service calls in batches, constrained values that change in time,
and landing on output times.

With the SDK installed as in `../../README.md`, from this folder:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=<where the SDK is installed>
cmake --build build && ctest --test-dir build
```
