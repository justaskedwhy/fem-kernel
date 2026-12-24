"""The systems of `fem_sdk.testing` against the kernel's fixture pack."""

import numpy as np
import pytest

from fem_sdk.testing import systems

PACK = systems._pack()


@pytest.mark.parametrize("name", [s["name"] for s in PACK["linear"]])
def test_linear(name):
    s = systems.linear(name)
    assert s.symmetric == np.array_equal(s.matrix, s.matrix.T)
    if s.solution is None:
        assert np.linalg.matrix_rank(s.matrix) < len(s.matrix)
    else:
        np.testing.assert_allclose(np.linalg.solve(s.matrix, s.rhs), s.solution, rtol=1e-12)
    if s.positive_definite:
        np.linalg.cholesky(s.matrix)


@pytest.mark.parametrize("name", [s["name"] for s in PACK["eigen"]])
def test_eigen(name):
    s = systems.eigen(name)
    got = np.linalg.eigvals(np.linalg.solve(s.m, s.k))
    # Sorting splits a pair by rounding, so look for each value instead.
    assert len(got) == len(s.values)
    assert all(np.abs(got - v).min() < 1e-10 * np.abs(got).max() for v in s.values)


@pytest.mark.parametrize("case", PACK["time"], ids=lambda c: c["name"])
def test_time(case):
    args = [int(a) if case["name"] == "heat_1d" else a for a in case["args"]]
    s = getattr(systems, case["name"])(*args)
    assert s.orders == case["orders"]
    for order, matrix in zip(case["orders"], case["matrices"], strict=True):
        np.testing.assert_allclose(s.matrices[order], matrix, rtol=1e-13)
    for t, u in zip(case["t"], case["u"], strict=True):
        np.testing.assert_allclose(s.exact(t), u, rtol=1e-12)


def test_an_unknown_name_lists_the_others():
    with pytest.raises(ValueError, match="laplace_2d"):
        systems.linear("nope")
