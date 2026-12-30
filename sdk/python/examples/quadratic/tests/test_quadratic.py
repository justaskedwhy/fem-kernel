import numpy as np
import pytest
from quadratic import mod

from fem_sdk import FemError
from fem_sdk.testing import FakeKernel

INSIDE = np.array([[0.2, 0.3], [0.5, 0.1], [0.25, 0.7]])
CELLS = ["tri", "quad"]


def table(cell, points, nderiv=1, order=2):
    k = FakeKernel(mod)
    return k.call("tabulate", cell_type=cell, order=order, nderiv=nderiv, points=points).table


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("cell", CELLS)
def test_function_i_is_1_at_point_i_and_0_at_the_others(cell, order):
    points = FakeKernel(mod).call("describe", cell_type=cell, order=order).spec.ref_dof_points
    assert np.allclose(table(cell, points, order=order)["values"], np.eye(len(points)))


@pytest.mark.parametrize("cell", CELLS)
def test_a_quadratic_function_is_exact(cell):
    points = FakeKernel(mod).call("describe", cell_type=cell, order=2).spec.ref_dof_points

    def f(p):
        return 1 + p[:, 0] - 2 * p[:, 1] + p[:, 0] * p[:, 1] + 3 * p[:, 1] ** 2

    x, y = INSIDE.T
    t = table(cell, INSIDE)
    assert np.allclose(t["values"] @ f(points), f(INSIDE))
    slopes = np.stack([1 + y, -2 + x + 6 * y], 1)
    assert np.allclose(np.einsum("qid,i->qd", t.derivs, f(points)), slopes)


def test_the_order_of_the_dofs():
    k = FakeKernel(mod)
    # Corners, middles of the edges, centre: their places in the grid, row by row.
    quad = k.call("describe", cell_type="quad", order=2).spec
    assert quad.to_pxf1.tolist() == [0, 2, 6, 8, 1, 3, 5, 7, 4]
    # On a triangle this is the order of the kernel already.
    assert k.call("describe", cell_type="tri", order=2).spec.to_pxf1 is None


def test_other_orders_are_refused():
    with pytest.raises(FemError, match="order 3"):
        FakeKernel(mod).call("describe", cell_type="tri", order=3)
