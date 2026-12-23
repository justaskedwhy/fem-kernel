import numpy as np
from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_basis_functions_are_1_at_their_own_dof():
    k = FakeKernel(mod)
    points = k.call("describe", cell_type="tri", order=1).spec.ref_dof_points
    table = k.call("tabulate", cell_type="tri", order=1, nderiv=1, points=points).table
    assert np.allclose(table.values, np.eye(3))
    assert np.allclose(table.derivs.sum(axis=1), 0)  # because the basis sums to 1
