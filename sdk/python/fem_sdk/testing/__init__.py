"""Tests for modules without the kernel.

::

    from fem_sdk.testing import FakeKernel, systems

    def test_decay():
        k = FakeKernel(my_module.mod)
        k.system = systems.scalar_decay(rate=2.0)
        run = k.integrate(t_end=1.0, dt0=0.1, u0=[1.0])
        assert abs(run.u[-1][0] - np.exp(-2.0)) < 1e-3
"""

from . import fixtures, systems
from ._conformance import conformance
from ._fake import FakeKernel, Outcome, ProtocolError, Replayed, Run
from .systems import System

__all__ = [
    "FakeKernel",
    "Outcome",
    "ProtocolError",
    "Replayed",
    "Run",
    "System",
    "conformance",
    "fixtures",
    "systems",
]
