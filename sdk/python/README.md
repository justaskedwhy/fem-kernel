# fem-sdk

Write modules for the FEM kernel in Python, as a few plain functions. The kernel
runs the pipeline and owns the memory; your module gets its inputs as numpy
arrays over that memory and fills arrays the kernel hands out. Nothing is copied
on the way.

## Starting a module

```sh
fem new --lang python linalg mylab.my_solver
```

makes the folder `mylab.my_solver` with a manifest, a small working solver, a test and a
README. Any of the 14 module types can stand in the place of `linalg`, and
`provider` for a module that only answers [hooks](../../docs/book/src/reference/hooks.md).

## A complete module

A linear solver, in two files. `fem-module.toml` says what the module is:

```toml
manifest_version = 1

[module]
id = "mylab.dense"              # <publisher>.<name>
version = "0.1.0"
type = "linalg"
license = "Apache-2.0"

[interface]
implements = ["linalg/1"]

[[entry.driver]]
tier = "T1"                     # one process, shared memory
command = ["python3", "-m", "dense"]

[parameters]
type = "object"
additionalProperties = false

[parameters.properties.refine]
description = "Steps of iterative refinement"
type = "integer"
minimum = 0
default = 0
```

and `dense/__init__.py` does the work:

```python
import numpy as np
from fem_sdk import FemError, Module, codes

mod = Module.from_manifest(__file__)


@mod.setup
def setup(ctx, call):
    ctx.state["a"] = call.inputs.matrix.to_dense()


@mod.solve
def solve(ctx, call):
    a, b, x = ctx.state["a"], call.inputs.rhs, call.out.solution
    try:
        x[:] = np.linalg.solve(a, b)
        for _ in range(ctx.params.refine):
            x += np.linalg.solve(a, b - a @ x)
    except np.linalg.LinAlgError as e:
        raise FemError(codes.linalg.singular, str(e)) from e
    return {"report": {"converged": True, "iterations": 1}}
```

with `dense/__main__.py` to start it:

```python
from . import mod

mod.serve()
```

Try it on a problem of yours:

```sh
fem run problem.toml --dev --module-dir <folder that holds the module's folder> \
    --set linalg.default.use=mylab.dense@^0.1
```

`fem new --lang python linalg mylab.dense` writes such a folder for any of the
14 module types, with every operation of the interface explained and a test.

## What a function gets

| | |
|---|---|
| `call.inputs.<port>` | the input: an array (`Vector`, `Solution`), or an object of `fem_sdk.pxf` such as `Mesh` and `CsrMatrix`. Read-only |
| `call.out.<port>` | the output array to fill, in kernel memory. It starts as NaN, so an entry that was left out is found. Returning a value works too, and is copied once |
| `call.<param>` | what the operation is called with: `call.t`, `call.dt`; `call.params` are the module's own params |
| `ctx.state` | a dict that lasts from call to call; not with [T0](#files-instead-of-shared-memory) |
| `ctx.core.<object>.<verb>` | the kernel's services, such as `ctx.core.linalg.solve(a, b)`. The manifest lists those the module uses in `[requires.services]` |
| `ctx.batch()` | several services in one message: `with ctx.batch() as b: b.core...`. A result can be the input of the next call; read it after the block, which is when everything is computed |
| `ctx.alloc(shape, dtype, units)` | memory shared with the kernel |
| `ctx.log`, `ctx.progress(0.4)` | what the user sees |
| `ctx.check_cancel()` | call it in long loops; it raises `Cancelled`, which `except Exception` does not catch, when the user stops the run |

Inputs are valid during the call only. To keep one, copy it: `np.array(x)`.

Raise `FemError(code, message)` for anything that goes wrong. `fem_sdk.codes`
has the standard codes; a code of your own starts with your module's id and
names its category. A service of the kernel that could not compute, such as a solve that does
not converge, raises `NumericalError`, a `FemError` too: catch that one to try a smaller step.

## Time integrators

One step per call; the answer is `accept`, `reject` or `stop`:

```python
@mod.step
def step(ctx, call):
    dt = min(call.dt, call.t_next_output - call.t)  # land on output times
    ...
    ok, dt_next = control(dt, error)  # helpers.PI(order=2)
    return accept(dt_taken=dt, dt_next=dt_next) if ok else reject(dt_next)
```

`dt_taken` is the size the step had, `call.dt` or less, and `dt_next` the one to try next.
`stop("steady")` ends the run at the state that the step began with, and
`stop("steady", keep_step=True)` at the new one, which the step has to fill as for `accept`.

`fem_sdk.helpers` has step-size controllers, error norms and a retry loop.
`examples/backward_euler` is an adaptive integrator with all of it, `examples/newmark` one of
second order.

## Tests without the kernel

`FakeKernel` runs a module inside the test, checks every message against the
kernel's schemas and has small versions of all services:

```python
from fem_sdk.testing import FakeKernel, systems


def test_decay():
    k = FakeKernel(mod, params={"rtol": 1e-6}, system=systems.scalar_decay(rate=2.0))
    run = k.integrate(t_end=1.0, dt0=0.1, u0=[1.0])
    assert abs(run.u[-1][0] - np.exp(-2.0)) < 1e-3
```

For one operation: `k.call("solve", rhs=np.ones(4)).solution`. `FakeKernel(".")` takes the
module in a folder. `fem_sdk.testing.fixtures` has the meshes of the kernel's own tests and
their cells as a formulation gets them, and `k.replay(folder)` makes the calls again that
`fem conform --keep` kept (this needs h5py).

## Tests with the kernel

`fem conform . --level strict` tests a module with the real kernel, and
`fem test --examples .` runs the standard examples with it. From pytest:

```python
from fem_sdk.testing import conformance


def test_conformance():
    conformance(".", level="strict", examples=False)
```

It needs `fem` on the PATH, or in the variable `FEM`. A module from `fem new` has these
tests, and a GitHub workflow that runs them.
[Testing a module](../../docs/book/src/writing/testing.md) says more.

## Files instead of shared memory

With `tier = "T0"` the kernel starts the module once per call and exchanges HDF5
files. The code stays the same, but services are not available, and state is kept
between calls by `@mod.checkpoint` and `@mod.restore`. It needs
`pip install "./sdk/python[t0]"` from a clone.

## Installing

Python 3.10 or newer on Linux or macOS. The package is not on any index yet:

```sh
pip install ./sdk/python        # from a clone; needs a Rust toolchain
```

## Working on the SDK

```sh
pip install -e "./sdk/python[test,lint]"
cd sdk/python && pytest && ruff check . && ruff format --check . && mypy fem_sdk
```

`fem_sdk/codes.py`, `services.py`, `_pxf_types.py`, `msg/` and `interfaces/` are
generated from `schemas/` by `cargo xtask gen`.
