# example.backward_euler

A time integrator in Python: backward Euler with a step size chosen from an
error estimate. It shows service calls in batches, constrained values that change
in time, landing on output times and `helpers.PI`.

With the kernel and the reference modules built as in `../scipy_direct/README.md`, it takes the
place of the integrator in the heat equation of standard example E6:

```sh
export FEM_BUILTIN_MODULES=$PWD/target/modules
target/release/fem run examples/E06_heat/problem.toml \
    --dev --module-dir $PWD/sdk/python/examples \
    --set time_integrator.use=example.backward_euler@^0.1 \
    --set 'time_integrator.params={}' --set 'expect={}'
```

The last line takes out the params of the integrator that it replaces, because this one has `rtol` and `atol`
only, and the check of the example. That check halves `dt0` and wants half the error; a scheme that chooses its own steps
does not follow `dt0`. The value in the middle at t = 0.1 is 0.1404, and the exact one exp(-0.2 pi^2) = 0.1389.

`fem test` makes these changes itself and runs E6 with a check that fits; every other example has no time steps or is of
second order, and is skipped:

```sh
target/release/fem test --examples sdk/python/examples/backward_euler
```

```text
pass E06_heat/bdf2 (without `order` of fem.ref.bdf)
pass E06_heat/problem (without `order` of fem.ref.bdf)
```

Its tests need no kernel:

```sh
cd sdk/python/examples/backward_euler && pytest
```
