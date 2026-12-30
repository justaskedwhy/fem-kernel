"""TODO: what this module solves. For now: -u'' = 1 on (0, 1), u = 0 at both ends."""

from typing import Any

import numpy as np
from fem_sdk import Module, pxf
from fem_sdk.typing import Ctx, MonolithicRunCall

mod = Module.from_manifest(__file__)


@mod.run
def run(ctx: Ctx, call: MonolithicRunCall) -> dict[str, Any]:
    """Does all the stages of its span by itself.

    call.inputs.params: a dict, what the problem says about these stages.
    call.inputs.mesh: the mesh, when the span starts after it, else None.
    Returns solution (a list when there are several fields), and mesh when this module made it.
    """
    n = call.inputs.params.get("cells", 8)
    # TODO: your method. This one is linear finite elements.
    h = 1 / n
    a = (2 * np.eye(n - 1) - np.eye(n - 1, k=1) - np.eye(n - 1, k=-1)) / h
    u = np.zeros(n + 1)
    u[1:-1] = np.linalg.solve(a, np.full(n - 1, h))
    nodes = np.arange(n + 1)
    mesh = pxf.Mesh.build(
        np.linspace(0, 1, n + 1)[:, None],
        units="m",
        blocks=[("line", np.column_stack([nodes[:-1], nodes[1:]]))],
    )
    return {"solution": pxf.Solution(u, {}, "1"), "mesh": mesh}
