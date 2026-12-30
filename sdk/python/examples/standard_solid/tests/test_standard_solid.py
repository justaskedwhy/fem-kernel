import numpy as np
from standard_solid import mod

from fem_sdk import pxf
from fem_sdk.testing import FakeKernel

LAM, MU, MU1, TAU = 1.0, 1.0, 2.0, 0.5


def batch(out, grad, ev, dt=None):
    """The reference triangle with one quadrature point, where grad(u) = grad."""
    meta = {
        "cell_block": 0,
        "dim": 2,
        "gdim": 2,
        "out": out,
        "arguments": [{"field": "u", "role": "test"}, {"field": "u", "role": "trial"}],
    }
    if dt is not None:
        meta |= {"dt": dt, "step": 0}
    return pxf.CellBatch(
        {
            "cells": [0],
            "x": np.full((1, 1, 2), 1 / 3),
            "weights": np.array([0.5]),
            "detj": np.ones((1, 1)),
            "jinv": np.eye(2).reshape(1, 1, 2, 2),
            "basis/u/values": np.full((1, 3), 1 / 3),
            "basis/u/derivs": np.array([[[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]]),
            "coefficients/u/grads": np.asarray(grad, float).reshape(1, 1, 2, 2),
            "qp_state/ev": np.asarray(ev, float).reshape(1, 1, 3),
        },
        meta,
        "1",
    )


def call(out, grad, ev, dt=None):
    kernel = FakeKernel(mod, params={"lambda": LAM, "mu": MU, "mu1": MU1, "tau": TAU})
    return kernel.call("local", block=batch(out, grad, ev, dt))


def test_the_viscous_strain_follows_the_strain():
    # Held strain: many small steps come to ev = eps (1 - exp(-t/tau)).
    grad, eps = [[0.01, 0.02], [0.0, -0.005]], np.array([0.01, -0.005, 0.02])
    ev = np.zeros(3)
    for _ in range(1000):
        ev = np.ravel(call("qp_state", grad, ev, dt=0.001).qp_state[0]["values"])
    assert np.allclose(ev, eps * (1 - np.exp(-1 / TAU)), rtol=2e-3)


def test_the_matrix_is_the_derivative_of_the_vector():
    grad, ev, dt = np.array([[0.01, 0.02], [0.0, -0.005]]), [0.001, 0.0, 0.002], 0.1
    k = call("matrix", grad, ev, dt).matrices[0]
    derivs = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    r0 = call("vector", grad, ev, dt).vectors[0]
    for j in range(6):
        # Unknown j is component j % 2 of node j // 2.
        moved = grad.copy()
        moved[j % 2] += derivs[j // 2]
        assert np.allclose(call("vector", moved, ev, dt).vectors[0] - r0, k[:, j])


def test_without_a_step_nothing_relaxes():
    grad, ev = [[0.01, 0.0], [0.0, 0.0]], [0.001, 0.0, 0.002]
    assert np.allclose(np.ravel(call("qp_state", grad, ev).qp_state[0]["values"]), ev)
