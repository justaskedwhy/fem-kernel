import numpy as np
from fem_sdk import pxf
from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_one_triangle():
    # The reference triangle with one quadrature point in the middle.
    batch = pxf.CellBatch(
        {
            "cells": [0],
            "x": np.full((1, 1, 2), 1 / 3),
            "weights": np.array([0.5]),
            "detj": np.ones((1, 1)),
            "jinv": np.eye(2).reshape(1, 1, 2, 2),
            "basis/u/values": np.full((1, 3), 1 / 3),
            "basis/u/derivs": np.array([[[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]]),
        },
        {
            "cell_block": 0,
            "dim": 2,
            "gdim": 2,
            "arguments": [{"field": "u", "role": "test"}, {"field": "u", "role": "trial"}],
        },
        "1",
    )
    k = FakeKernel(mod, params={"k": 2.0}).call("local", block=batch).matrices
    assert np.allclose(k, [[[2, -1, -1], [-1, 1, 0], [-1, 0, 1]]])
