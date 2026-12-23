from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_the_mesh():
    mesh = FakeKernel(mod, params={"cells": 3}).call("generate", geometry={}).mesh
    assert len(mesh.points) == 16
    assert mesh.blocks[0].connectivity.shape == (9, 4)
    assert (mesh.points[mesh.facets[0].connectivity, 0] == 0).all()
