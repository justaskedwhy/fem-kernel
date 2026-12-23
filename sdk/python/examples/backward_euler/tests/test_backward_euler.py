import numpy as np
from backward_euler import mod

from fem_sdk.testing import FakeKernel, systems


def error(rtol):
    k = FakeKernel(mod, params={"rtol": rtol})
    k.system = systems.scalar_decay(rate=2.0)
    run = k.integrate(t_end=1.0, dt0=0.1, u0=[1.0], outputs=[0.5])
    assert 0.5 in run.t
    return abs(run.u[-1][0] - np.exp(-2.0)), run


def test_tighter_tolerances_give_better_solutions():
    loose, _ = error(1e-3)
    tight, run = error(1e-5)
    assert tight < 3e-3
    assert tight < 0.3 * loose
    assert run.rejects <= 5


def test_moving_boundary_value():
    # u' = 1 with u(t) = t given on one side: both dofs follow it.
    k = FakeKernel(mod)
    k.system = systems.System(
        {1: np.eye(2), 0: np.zeros((2, 2))},
        rhs=lambda t, u: [-1.0, -1.0],
        constraints={0: lambda t: t},
    )
    run = k.integrate(t_end=1.0, dt0=0.1, u0=[0.0, 0.0])
    np.testing.assert_allclose(run.u[-1], [1.0, 1.0], rtol=1e-12)
