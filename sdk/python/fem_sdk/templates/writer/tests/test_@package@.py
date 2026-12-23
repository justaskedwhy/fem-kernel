import numpy as np
from fem_sdk import pxf
from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_the_file(tmp_path):
    field = pxf.Field(np.array([1.0, 2.5]), {"name": "u", "location": "node"}, "m")
    r = FakeKernel(mod).call("write", objects=[field], step=3, t=0.1, out_dir=str(tmp_path))
    assert r.files == ["u_000003.csv"]
    assert np.loadtxt(tmp_path / r.files[0]).tolist() == [1.0, 2.5]
