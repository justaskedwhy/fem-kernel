"""TODO: the boundary condition. For now: u = rate * t."""

from typing import Any

import numpy as np
from fem_sdk import Module
from fem_sdk.typing import Ctx, ValuesCall

mod = Module.from_manifest(__file__)


@mod.values
def values(ctx: Ctx, call: ValuesCall) -> dict[str, Any]:
    """The prescribed values.

    call.t: the time.
    call.inputs.points: (N, gdim), where the constrained dofs sit.
    call.inputs.tags: the tag of the boundary part of each.
    Returns values (N).
    """
    points, tags = np.asarray(call.inputs.points), np.asarray(call.inputs.tags)
    rates = np.full(len(points), call.params.rate)
    # TODO: your values. One that differs from side to side: rates[tags == 3] = 0.0
    assert len(tags) == len(points)
    return {"values": rates * call.t}


# Optional: @mod.constraints, for conditions that tie dofs to each other, such as
# periodic ones; add their kind to [capabilities].
