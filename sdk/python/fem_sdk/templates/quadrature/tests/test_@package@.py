from math import factorial

import pytest
from fem_sdk.testing import FakeKernel

from @package@ import mod


@pytest.mark.parametrize("degree", [1, 2, 5, 8])
def test_exact_for_the_degree(degree):
    tri = FakeKernel(mod).call("rule", cell_type="tri", degree=degree).rule
    hex_ = FakeKernel(mod).call("rule", cell_type="hex", degree=degree).rule
    for a in range(degree + 1):
        b = degree - a
        x, y = tri.points.T
        want = factorial(a) * factorial(b) / factorial(degree + 2)
        assert tri.weights @ (x**a * y**b) == pytest.approx(want)
        x, _, z = hex_.points.T
        assert hex_.weights @ (x**a * z**b) == pytest.approx(1 / (a + 1) / (b + 1))
