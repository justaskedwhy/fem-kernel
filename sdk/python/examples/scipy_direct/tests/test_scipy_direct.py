import numpy as np
import pytest
from scipy_direct import mod

from fem_sdk import FemError, codes, pxf
from fem_sdk.testing import FakeKernel


def matrix(diagonal):
    n = len(diagonal)
    return pxf.CsrMatrix.build(range(n + 1), range(n), diagonal, (n, n))


def test_solves():
    k = FakeKernel(mod)
    k.call("setup", matrix=matrix([2.0, 4.0]))
    assert np.allclose(k.call("solve", rhs=np.ones(2)).solution, [0.5, 0.25])


def test_a_singular_matrix_has_its_own_code():
    with pytest.raises(FemError) as e:
        FakeKernel(mod).call("setup", matrix=matrix([1.0, 0.0]))
    assert e.value.code == codes.linalg.singular
