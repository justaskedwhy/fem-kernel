import math

import numpy as np
import pytest
from newmark import mod

from fem_sdk import FemError
from fem_sdk.testing import FakeKernel, systems


def last(system, dt, u0, v0, t_end=1.0):
    return FakeKernel(mod, system=system).integrate(t_end=t_end, dt0=dt, u0=u0, v0=v0).u[-1]


def ratio(system, exact, u0, v0):
    """How much smaller the error gets with half the step: 4 for a method of order 2."""
    coarse, fine = (abs(last(system, dt, u0, v0)[0] - exact) for dt in (0.02, 0.01))
    return coarse / fine


def test_second_order():
    assert 3.8 < ratio(systems.harmonic_oscillator(omega=3.0), math.cos(3.0), [1.0], [0.0]) < 4.2


def test_damping():
    # u'' + 2 u' + 10 u = 0, whose solution is exp(-t) (cos 3t + sin(3t)/3).
    s = systems.System({2: [[1.0]], 1: [[2.0]], 0: [[10.0]]})
    exact = math.exp(-1.0) * (math.cos(3.0) + math.sin(3.0) / 3)
    assert 3.8 < ratio(s, exact, [1.0], [0.0]) < 4.2


def test_nonlinear_force():
    # u'' = 6 u^2 has the solution 1 / (1 + t)^2. `rhs` stands on the left of = 0. No K.
    s = systems.System(
        {2: [[1.0]]}, rhs=lambda t, u: -6 * u**2, jacobian=lambda t, u: np.diag(-12 * u)
    )
    assert 3.6 < ratio(s, 0.25, [1.0], [-2.0]) < 4.4


def test_the_energy_stays():
    omega = 3.0
    run = FakeKernel(mod, system=systems.harmonic_oscillator(omega)).integrate(
        t_end=10.0, dt0=0.1, u0=[1.0], v0=[0.0]
    )
    assert max(abs(u[0]) for u in run.u) < 1 + 1e-9


def test_equations_of_first_order_are_refused():
    with pytest.raises(FemError, match="dt2"):
        last(systems.scalar_decay(), 0.1, [1.0], None)
