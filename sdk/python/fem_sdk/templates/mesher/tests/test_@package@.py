import numpy as np
from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_the_mesh():
    mesh = FakeKernel(mod, params={"cells": 3}).call("generate", geometry={}).mesh
    assert len(mesh.points) == 16
    assert mesh.blocks[0].connectivity.shape == (9, 4)
    left = mesh.facets[0].connectivity[mesh.facets[0].tags == 1]
    assert (mesh.points[left, 0] == 0).all()


def test_sizes_have_the_units_of_the_problem():
    k = FakeKernel(mod, params={"cells": [2, 1]})
    # Text with a unit, and a number in the unit of the problem.
    for size, given in [(["2 mm", "1 mm"], "mm"), ([2, 1], "mm"), ([2, 1], "1")]:
        g = {"shape": "rectangle", "size": size}
        mesh = k.call("generate", geometry=g, length_unit=given).mesh
        assert mesh.units["points"] == given
        assert np.allclose(mesh.points.max(axis=0), [2, 1, 0][: mesh.points.shape[1]])
