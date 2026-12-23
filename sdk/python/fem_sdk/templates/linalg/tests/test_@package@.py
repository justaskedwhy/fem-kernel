import numpy as np
from fem_sdk import pxf
from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_solves():
    # 4 1 / 1 3
    a = pxf.CsrMatrix.build([0, 2, 4], [0, 1, 0, 1], [4.0, 1.0, 1.0, 3.0], (2, 2))
    k = FakeKernel(mod)
    k.call("setup", matrix=a)
    r = k.call("solve", rhs=np.array([1.0, 2.0]))
    assert np.allclose(a @ r.solution, [1, 2])
    assert r.report.meta["converged"]
