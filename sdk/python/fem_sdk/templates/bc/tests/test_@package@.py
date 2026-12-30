import numpy as np
from fem_sdk.testing import FakeKernel

from @package@ import mod


def test_the_value_grows_with_time():
    k = FakeKernel(mod, params={"rate": 2.0})
    points, tags = np.zeros((4, 2)), np.ones(4, dtype=np.int32)
    values = k.call("values", t=3.0, points=points, tags=tags)["values"]
    assert np.array_equal(values, np.full(4, 6.0))
