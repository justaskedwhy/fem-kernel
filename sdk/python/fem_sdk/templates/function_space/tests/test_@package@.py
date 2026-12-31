import numpy as np
from fem_sdk import pxf
from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_neighbours_share_their_dofs():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    mesh = pxf.Mesh.build(square, "m", [("tri", [[0, 1, 2], [3, 2, 1]])])
    linear = pxf.ElementSpec(
        {},
        {
            "family": "Lagrange",
            "order": 1,
            "cell_type": "tri",
            "value_shape": [],
            "dofs_per_entity": {"vertex": 1, "edge": 0, "face": 0, "cell": 0},
            "continuity": "H1",
        },
    )
    parts = FakeKernel(mod).call("build", components=1, mesh=mesh, elements=[linear]).parts
    assert parts.meta["num_dofs"] == 4
    assert len(set(parts.cell_nodes[0]) & set(parts.cell_nodes[1])) == 2
