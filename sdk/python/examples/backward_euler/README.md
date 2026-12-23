# example.backward_euler

A time integrator in Python: backward Euler with a step size chosen from an
error estimate. It shows service calls in batches, constrained values that change
in time, landing on output times and `helpers.PI`.

With the kernel and the reference modules built as in `../scipy_direct/README.md`:

```sh
FEM_BUILTIN_MODULES=$PWD/target/modules target/release/fem run \
    <a time-dependent problem.toml> \
    --dev --module-dir $PWD/sdk/python/examples \
    --set time.use=example.backward_euler@^0.1
```

A problem that sets params of another integrator needs them removed from its
`[time]` table first: this one takes `rtol` and `atol`.

Its tests need no kernel:

```sh
cd sdk/python/examples/backward_euler && pytest
```
