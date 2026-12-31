# With Python

Install the SDK as described in [Installing](../start/install.md#the-python-sdk), then:

```sh
pip install pytest
fem new --lang python linalg mylab.dense
cd mylab.dense
pytest
```

`pytest` runs the tests of the module. It does not come with the SDK.

A module is a `Module` and one function per operation:

```python
import numpy as np
from fem_sdk import FemError, Module, codes

mod = Module.from_manifest(__file__)


@mod.setup
def setup(ctx, call):
    ctx.state["a"] = call.inputs.matrix.to_dense()


@mod.solve
def solve(ctx, call):
    try:
        call.out.solution[:] = np.linalg.solve(ctx.state["a"], call.inputs.rhs)
    except np.linalg.LinAlgError as e:
        raise FemError(codes.linalg.singular, str(e)) from e
    return {"report": {"converged": True, "iterations": 1}}
```

| | |
|---|---|
| `call.inputs.<port>` | an array, or an object such as `Mesh` or `CsrMatrix`. Read-only, and valid during the call only |
| `call.out.<port>` | an array to fill, in the kernel's memory. It starts as NaN, so an entry that you forget is found |
| `call.params`, `call.<param>` | the params of the slot, and those of the call |
| `ctx.state` | what you keep between calls. In T0 nothing stays: see [Checkpoints](#checkpoints) |
| `ctx.core.<object>.<verb>` | the kernel's [services](../reference/services.md) |
| `ctx.batch()` | several services in one message; its arrays are filled when the `with` block ends |
| `ctx.core.cache` | what to keep from run to run; `put` says whether it was stored |
| `ctx.check_cancel()` | for long loops: raises when the user stops the run |

An input and the result of a service show memory of the kernel. Keep a copy, `np.array(x)`, in `ctx.state`: `--dev`
warns of an array that is still used after its call. An output belongs to the kernel once the function has
returned. Writing to it later is an error, "assignment destination is read-only"; through a view
that you made before, such as `call.out.u_new[1:]`, it ends the module with a segmentation fault, and
`transport.closed` shows the line that wrote.

A param called `values`, `items`, `keys` or `get` is read as `call.params["values"]`, because
`call.params.values` is the method of a dict. `call.quantity("dt")` has a `value` and a `unit`, and
`.in_unit("s")` gives the number after it checked that this is the unit. Quantities can be scaled, not
added: use `.in_unit(...)` to calculate.

The page of each [module type](../types/index.md) lists its operations with their inputs and
outputs, and shows the code that `fem new` writes.

## Services

List what you use in the manifest, and call it:

```toml
[requires.services]
"core.assemble.combination" = "^1"
"core.assemble.force" = "^1"
"core.constraints.apply" = "^1"
"core.linalg.solve" = "^1"
"core.vector.combine" = "^1"
```

```python
from fem_sdk import accept


@mod.step
def step(ctx, call):
    t, dt, u = call.t, call.dt, call.state.u
    x = ctx.core.constraints.apply(u, t + dt)  # u with the prescribed values of the new time
    with ctx.batch() as b:
        lhs = [(1 / dt, "M"), (1.0, "K")]
        stiff = b.core.assemble.combination(lhs, mode="action", x=x)
        mass = b.core.assemble.combination([(1 / dt, "M")], mode="action", x=u)
        force = b.core.assemble.force(t + dt)
        rhs = b.core.vector.combine([(-1.0, stiff), (1.0, mass), (1.0, force)])
        d = b.core.linalg.solve(b.core.assemble.combination(lhs), rhs)
        b.core.vector.combine([(1.0, x), (1.0, d)], out=call.out.u_new)
    return accept(dt_taken=dt, dt_next=dt)
```

This is a step of backward Euler. It solves for the change `d` and adds it to `x`, because the
kernel's matrices and vectors give 0 for `d` where values are prescribed. A step that solves for
`u_new` itself would put 0 there.

Inside a batch, a result can go into the next call before it is there. The whole batch is
one message, which matters when steps are short. Nothing is computed before the block ends:
read a result after it, not inside. A call of `ctx.core` itself while a batch is open is an error.

`constraints.apply` returns a new vector and leaves its argument alone. To write into an array of your
own, or into an output, pass it: `out=call.out.u_new`. With `out=x` it changes `x` itself.

### When a service fails

A solve that does not converge raises `NumericalError`, a kind of `FemError`. Catch that one to try again
with a smaller step, and leave the others, which are mistakes:

```python
from fem_sdk import NumericalError, accept, reject


@mod.step
def step(ctx, call):
    dt = call.dt
    guess = ctx.core.constraints.apply(call.state.u, call.t + dt)
    b = ctx.core.assemble.combination([(-1 / dt, "M")], mode="action", x=call.state.u)
    terms = [(1 / dt, "M"), (1.0, "K")]
    try:
        ctx.core.nonlinear.solve(guess, call.t + dt, terms=terms, b=b, out=call.out.u_new)
    except NumericalError:
        return reject(dt / 2)
    return accept(dt_taken=dt, dt_next=dt)
```

Ctrl-C arrives as `Cancelled`, which `except Exception` does not catch.

### What is kept from run to run

`ctx.core.cache` and [cached services](manifest.md#service) are found again by the version of the module. After a
change of the code, raise the version or run `fem cache clear`. With `--dev` the files of the module
count as well, so nothing has to be done.

## Checkpoints

`ctx.state` lives in the memory of the module. A run that goes on from a
[checkpoint](../problem/time.md) with `--resume` starts the module again, so give back what it needs:

```python
@mod.checkpoint
def checkpoint(ctx):
    return {"rate": ctx.state["rate"]}


@mod.restore
def restore(ctx, data):
    ctx.state["rate"] = data["rate"]
```

`checkpoint` returns numbers, texts, bytes, NumPy arrays, and lists, tuples and dicts of them;
`restore` gets the same after `init`. Anything else, such as a function, cannot be saved: a warning
names it and its type. Without the two functions, a run with `--resume` warns and names the keys of
`ctx.state` that are lost. A solver needs neither, because it is set up again.

In [T0](ladder.md) nothing stays in memory between calls: every call is a new start of the program. Write
`@mod.checkpoint` and `@mod.restore`, or use T1. A module that leaves something in `ctx.state`
without them is told so.

## Types

`fem new` writes the types of `ctx` and `call`, so an editor knows every input, param and service.
`fem_sdk.typing` has a class for the call of each operation:

```python
from fem_sdk.typing import Ctx, SolveCall


@mod.solve
def solve(ctx: Ctx, call: SolveCall) -> dict[str, object]: ...
```

They are for [pyright](https://microsoft.github.io/pyright) or your editor. Nothing checks them at
run time.

## Operators for weak forms

A module of any type may add operators to the language of weak forms. Such an operator is a
service of the module and a table that describes it:

```toml
[[provides.service]]
name = "ext.mylab.memory.past"
version = "1.0"
outputs = { weight = "number", memory = "Vector?" }

[[provides.operator]]
name = "past"
class = "time.memory.exponential"
args = [{ shape = "scalar", units = "1" }, { shape = "scalar", units = "s^-1" }]
result = { shape = "scalar", units = "s" }
eval_service = "ext.mylab.memory.past"
```

The first word of `class` says what the operator acts on, and what the service gets:

- `space`, also without a class: the values of the arguments at a batch of points. It returns
  the values of the result there. With `derivative` or `allow_fd` the kernel can put it into a
  Jacobian.
- `time`: the history of the unknown that is its first argument. The kernel keeps every accepted
  solution and passes `history`, a handle, the time `t` and the other arguments, which are
  constants, in `args`. The operator must be linear in the history: the service returns the
  `weight` of the solution at `t`, which is not known yet, and in `memory` the part that is
  known, one number for each dof.

This one is the integral of exp(-c (t - s)) u(s) over the past, with the trapezoidal rule:

```python
import numpy as np


@mod.service("ext.mylab.memory.past")
def past(ctx, call):
    t, c, history = call.t, call.args[0], call.history
    times = ctx.core.history.times(history).times  # the newest first
    first = sum(s >= t for s in times)
    at = np.array([t, *times[first:]])
    half = 0.5 * -np.diff(at)
    w = np.append(half, 0) + np.insert(half, 0, 0)
    w *= np.exp(-c * (t - at))
    if len(w) == 1:
        return {"weight": w[0]}
    memory = ctx.core.history.combine(history, list(w[1:]), first=first)
    return {"weight": w[0], "memory": memory}
```

The manifest also lists `core.history.times` and `core.history.combine` under
`[requires.services]`. [Equations](../problem/equations.md#operators-of-modules) shows how a
problem uses an operator.

## Testing without the kernel

`FakeKernel` plays the kernel in the test, checks every message, and has small versions of
all services:

```python
import numpy as np
from fem_sdk import pxf
from fem_sdk.testing import FakeKernel, systems

from mylab_dense import mod          # the package of the module mylab.dense
from mylab_my_scheme import mod as integrator


def test_solve():
    # 4 1 / 1 3
    a = pxf.CsrMatrix.build([0, 2, 4], [0, 1, 0, 1], [4.0, 1.0, 1.0, 3.0], (2, 2))
    k = FakeKernel(mod)
    k.call("setup", matrix=a)
    r = k.call("solve", rhs=np.array([1.0, 2.0]))
    assert np.allclose(a @ r.solution, [1, 2])


def test_decay():
    k = FakeKernel(integrator, system=systems.scalar_decay(rate=2.0))
    run = k.integrate(t_end=1.0, dt0=0.1, u0=[1.0])
    assert abs(run.u[-1][0] - np.exp(-2.0)) < 0.1
```

`FakeKernel("path/to/module")` takes the module by its folder, with the params its manifest
allows. `fem_sdk.testing.fixtures` has the meshes of the kernel's own tests: `fixtures.names()`,
`fixtures.mesh("square_tri")` and `fixtures.cell_batch("square_tri")`, the cells of a mesh as a
formulation gets them. [A test that fails](testing.md#a-test-that-fails) in `fem conform` can be
made again with `FakeKernel.replay`.

Times such as `call.dt` are plain numbers in the unit `call.time_unit`; `call.quantity("dt")`
has both.

`fem_sdk.testing.conformance(folder, level="strict")` runs `fem conform` from a test.

The [README of the SDK](https://github.com/justaskedwhy/fem-kernel/tree/main/sdk/python) has
the rest: step-size controllers, error norms, files instead of shared memory. Its
[`examples/`](https://github.com/justaskedwhy/fem-kernel/tree/main/sdk/python/examples) are complete modules, each with a
problem file whose answer is known, and tests:

| Example | |
|---|---|
| `scipy_direct` | a linear solver |
| `backward_euler` | a time integrator for `u'` that chooses its step size |
| `newmark` | a time integrator for `u''`: damping, a nonlinear force, `--resume` |
| `quadratic` | an element of order 1 and 2 on triangles and quadrilaterals |
| `standard_solid` | a formulation with memory: a viscoelastic solid |
