import numpy as np
import pytest
from fem_sdk.testing import FakeKernel

from @package@ import mod


@pytest.mark.parametrize("t", [0.7, 0.85, 1.0])
def test_exact_for_a_line(t):
    times = [1.0, 0.7]

    def solution(t):
        return np.array([2.0, 1 - 3 * t])

    u = (
        FakeKernel(mod)
        .call(
            "output.interpolate",
            t=t,
            times=times,
            dt=[times[0] - times[1]],
            valid=len(times),
            values=[solution(s) for s in times],
        )
        .u
    )
    assert np.asarray(u) == pytest.approx(solution(t))
