import numpy as np
from fem_sdk import pxf
from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_the_points_move():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    mesh = pxf.Mesh.build(points, "m", [("tri", [[0, 1, 2]])], cell_tags=[7])
    new = FakeKernel(mod, params={"factor": 2.0}).call("apply", mesh=mesh).mesh
    assert new.points[1].tolist() == [2.0, 0.0, 0.0]
    assert new.blocks[0].connectivity.tolist() == [[0, 1, 2]]
    assert new.blocks[0].tags.tolist() == [7]
