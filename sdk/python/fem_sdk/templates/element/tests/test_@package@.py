import numpy as np
import pytest
from fem_sdk.testing import FakeKernel

from @package@ import mod

# TODO: the elements you have, as (cell type, order).
ELEMENTS = [("tri", 1), ("quad", 1)]
INSIDE = np.array([[0.2, 0.3], [0.5, 0.1], [0.25, 0.7]])


@pytest.mark.parametrize(("cell", "order"), ELEMENTS)
def test_constants_and_derivatives(cell, order):
    k = FakeKernel(mod)
    ask = {"cell_type": cell, "order": order, "nderiv": 1}
    table = k.call("tabulate", points=INSIDE, **ask).table
    # A basis whose functions add up to 1 has a constant: true for nodal elements, and
    # for others only if they are built that way.
    assert np.allclose(table["values"].sum(axis=1), 1)
    assert np.allclose(table.derivs.sum(axis=1), 0)
    # The derivatives against differences.
    for d in range(INSIDE.shape[1]):
        h = 1e-6 * np.eye(INSIDE.shape[1])[d]
        up = k.call("tabulate", points=INSIDE + h, **ask).table["values"]
        down = k.call("tabulate", points=INSIDE - h, **ask).table["values"]
        assert np.allclose(table.derivs[:, :, d], (up - down) / 2e-6, atol=1e-8)


@pytest.mark.parametrize(("cell", "order"), ELEMENTS)
def test_basis_functions_are_1_at_their_own_dof(cell, order):
    k = FakeKernel(mod)
    points = k.call("describe", cell_type=cell, order=order).spec.arrays.get("ref_dof_points")
    if points is None:
        pytest.skip("not a nodal element: its dofs are no values at points")
    table = k.call("tabulate", cell_type=cell, order=order, nderiv=0, points=points).table
    assert np.allclose(table["values"], np.eye(len(points)))
