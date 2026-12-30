# example.newmark

A time integrator of second order in Python: Newmark's method for `M u'' + C u' + K u = F(t, u)`,
in about 100 lines. Read `../backward_euler` first for an equation of first order with a step
size that adapts itself; this one keeps the step size.

| What it shows | Where in `newmark/__init__.py` |
| --- | --- |
| Refusing an equation that the method does not fit | `init` |
| An equation without damping (no `C`) or without `K` | `there` |
| Keeping the acceleration, which the kernel's state does not have | `ctx.state["a"]` |
| Going on after `fem run --resume` | `checkpoint` and `restore` |
| The first acceleration from the equation | `first_acceleration` |
| A nonlinear force, with the kernel's Newton solver | `core.nonlinear.solve` in `step` |

`beta = 1/4` and `gamma = 1/2` are the default: second order, stable for every step size, and no
damping of its own. `problem.toml` is a damped elastic wave with a known solution; the rate in
time must be 2. Its numbers are dimensionless.

With the kernel and the reference modules built as in `../scipy_direct/README.md`:

```sh
export FEM_BUILTIN_MODULES=$PWD/target/modules
target/release/fem run sdk/python/examples/newmark/problem.toml \
    --dev --module-dir $PWD/sdk/python/examples
target/release/fem conform sdk/python/examples/newmark
```

Its tests need no kernel:

```sh
cd sdk/python/examples/newmark && pytest
```
