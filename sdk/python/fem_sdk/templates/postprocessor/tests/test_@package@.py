import numpy as np
from fem_sdk import pxf
from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_scalars_and_fields():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    mesh = pxf.Mesh.build(points, "m", [("tri", [[0, 1, 2]])])
    r = FakeKernel(mod).call("run", solution=np.array([1.0, -2.0, 4.0]), mesh=mesh)
    assert r.scalars == {"min": -2.0, "max": 4.0}
    assert r.fields[0].meta["location"] == "cell" and len(r.fields[0]) == 1
