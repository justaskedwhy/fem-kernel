import math

from fem_sdk.testing import FakeKernel, systems

from @package@ import mod


def error(dt):
    k = FakeKernel(mod, system=systems.scalar_decay(rate=2.0))
    run = k.integrate(t_end=1.0, dt0=dt, u0=[1.0], outputs=[0.55])
    assert any(abs(t - 0.55) < 1e-12 for t in run.t)
    return abs(run.u[-1][0] - math.exp(-2.0))


def test_first_order():
    assert 1.8 < error(0.01) / error(0.005) < 2.2
