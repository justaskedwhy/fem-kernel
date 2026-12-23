import pytest
from fem_sdk.testing import FakeKernel

from @package@ import mod


@pytest.mark.parametrize(("cell", "size", "of_x"), [("tri", 1 / 2, 1 / 6), ("hex", 1, 1 / 2)])
def test_exact_for_degree_1(cell, size, of_x):
    rule = FakeKernel(mod).call("rule", cell_type=cell, degree=1).rule
    assert rule.weights.sum() == pytest.approx(size)
    assert rule.weights @ rule.points[:, 0] == pytest.approx(of_x)
