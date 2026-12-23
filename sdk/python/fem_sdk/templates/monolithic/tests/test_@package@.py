import numpy as np
from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_exact_at_the_nodes():
    r = FakeKernel(mod).call("run", params={"cells": 10})
    x = r.mesh.points[:, 0]
    assert np.allclose(r.solution, x * (1 - x) / 2)
