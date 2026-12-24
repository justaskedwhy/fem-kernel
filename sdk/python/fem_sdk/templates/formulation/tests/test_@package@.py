import numpy as np
from fem_sdk import pxf
from fem_sdk.testing import FakeKernel

from @package@ import mod


def batch(out):
    # The reference triangle with one quadrature point in the middle.
    return pxf.CellBatch(
        {
            "cells": [0],
            "x": np.full((1, 1, 2), 1 / 3),
            "weights": np.array([0.5]),
            "detj": np.ones((1, 1)),
            "jinv": np.eye(2).reshape(1, 1, 2, 2),
            "basis/u/values": np.full((1, 3), 1 / 3),
            "basis/u/derivs": np.array([[[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]]),
            "coefficients/u/grads": np.array([[[1.0, 3.0]]]),
        },
        {
            "cell_block": 0,
            "dim": 2,
            "gdim": 2,
            "out": out,
            "arguments": [{"field": "u", "role": "test"}, {"field": "u", "role": "trial"}],
        },
        "1",
    )


def test_one_triangle():
    kernel = FakeKernel(mod, params={"k": 2.0})
    k = kernel.call("local", block=batch("matrix")).matrices
    assert np.allclose(k, [[[2, -1, -1], [-1, 1, 0], [-1, 0, 1]]])
    # The residual at u = x + 3y, whose values at the corners are 0, 1, 3.
    r = kernel.call("local", block=batch("vector")).vectors
    assert np.allclose(r, k @ np.array([0.0, 1.0, 3.0]))
