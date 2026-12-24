# With Python

Install the SDK as described in [Installing](../start/install.md#the-python-sdk), then:

```sh
fem new --lang python linalg mylab.dense
cd mylab.dense
pytest
```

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
| `call.out.<port>` | an array to fill, in the kernel's memory |
| `call.params`, `call.<param>` | the params of the slot, and those of the call |
| `ctx.state` | what you keep between calls |
| `ctx.core.<object>.<verb>` | the kernel's [services](../reference/services.md) |
| `ctx.batch()` | several services in one message |
| `ctx.check_cancel()` | for long loops: raises when the user stops the run |

The page of each [module type](../types/index.md) lists its operations with their inputs and
outputs, and shows the code that `fem new` writes.

## Services

List what you use in the manifest, and call it:

```toml
[requires.services]
"core.assemble.combination" = "^1"
"core.assemble.rhs" = "^1"
"core.linalg.solve" = "^1"
"core.vector.combine" = "^1"
```

```python
with ctx.batch() as b:
    a = b.core.assemble.combination([(1 / dt, "M"), (1.0, "K")])
    mass = b.core.assemble.combination([(1 / dt, "M")], mode="action", x=u)
    rhs = b.core.vector.combine([(1.0, mass), (-1.0, b.core.assemble.rhs(t + dt))])
    b.core.linalg.solve(a, rhs, out=u_new)
```

Inside a batch, a result can go into the next call before it is there. The whole batch is
one message, which matters when steps are short.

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

`fem_sdk.testing.conformance(folder, level="strict")` runs `fem conform` from a test.

The [README of the SDK](https://github.com/justaskedwhy/fem-kernel/tree/main/sdk/python) has
the rest: step-size controllers, error norms, files instead of shared memory. Its
`examples/` hold a complete solver and an adaptive time integrator.
