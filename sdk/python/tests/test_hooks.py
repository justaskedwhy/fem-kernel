"""Modules that answer a hook of the kernel (D-145)."""

import numpy as np
import pytest

from fem_sdk import FemError, Module
from fem_sdk.testing import FakeKernel

HOOK = """
[[provides.hook]]
name = "output.interpolate"
states = 3
"""

GIVEN = {
    "t": 0.75,
    "times": [1.0, 0.5, 0.0],
    "dt": [0.5, 0.5],
    "valid": 3,
    "values": [np.array([1.0, 4.0]), np.array([0.5, 2.0]), np.zeros(2)],
}


def between(module, type_name: str = "provider") -> Module:
    mod = module(type_name, HOOK)

    @mod.hook("output.interpolate")
    def line(ctx, call):
        new, old = call.inputs.values[:2]
        s = (call.t - call.times[1]) / call.dt[0]
        u = s * new + (1 - s) * old
        call.out.u = u + 100 if call.inputs.rates else u
        assert call.valid == len(call.inputs.values)

    return mod


def test_a_provider_answers_a_hook(module):
    k = FakeKernel(between(module))
    assert list(k.call("output.interpolate", **GIVEN).u) == pytest.approx([0.75, 3.0])


def test_rates_are_there_when_the_state_has_them(module):
    k = FakeKernel(between(module))
    rates = [np.zeros(2)] * 3
    assert k.call("output.interpolate", **GIVEN, rates=rates).u[0] == pytest.approx(100.75)


def test_the_names_of_hooks_are_checked(module):
    mod = between(module)
    with pytest.raises(ValueError, match=r"provides no hook 'output.other'"):
        mod.hook("output.other")
    # The function is missing.
    bare = module("provider", HOOK)
    with pytest.raises((FemError, ValueError, TypeError), match=r"output\.interpolate"):
        FakeKernel(bare).call("output.interpolate", **GIVEN)
