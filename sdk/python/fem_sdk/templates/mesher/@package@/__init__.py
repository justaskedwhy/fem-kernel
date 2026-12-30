"""TODO: what this mesher does. For now: a rectangle of equal quads.

For other cells, name them in `cell_types` of [capabilities] and in `blocks` and
`facet_tags` below: "tri" with "line" in 2D, "tet" with "tri" or "hex" with "quad" in 3D. For
curved cells of order 2, set `max_order` too and give the nodes on the edges as well (guide,
page Mesher, has the order of the nodes).
"""

from typing import Any

import numpy as np
from fem_sdk import FemError, Module, codes, helpers, pxf
from fem_sdk.typing import Ctx, GenerateCall

mod = Module.from_manifest(__file__)


def pair(value: Any) -> list[Any]:
    """One entry per axis, from one for both or a list of two."""
    return list(value) if isinstance(value, list) else [value, value]


@mod.generate
def generate(ctx: Ctx, call: GenerateCall) -> dict[str, Any]:
    """Builds the mesh.

    call.inputs.geometry: the [geometry] table of the problem, a dict. A length is a number,
        or text such as "2 m"; file paths are absolute.
    call.params: the params of the slot, as in the manifest.
    call.length_unit: the unit of length of the problem, such as "m"; "1" when it has none.
        A mesh may be in another one: the kernel scales it.
    Returns mesh, and refcells for cell types of your own.
    """
    g, unit = call.inputs.geometry, call.length_unit or "1"
    lengths = pair(g.get("size", 1.0)) + g.get("origin", [0.0, 0.0])
    lengths = [helpers.quantity(v, unit) for v in lengths]
    # The unit the problem uses here, if any; all of them must be the same.
    unit = next((q.unit for q in lengths if q.unit != unit), unit)
    if any(q.unit != unit and q.value != 0 for q in lengths):
        raise FemError(codes.schema_.invalid, "[geometry] size and origin need one unit")
    width, height, x0, y0 = [q.value for q in lengths]
    nx, ny = pair(call.params.cells)

    # TODO: your mesh. The nodes of a quad come in the order (0,0) (1,0) (0,1) (1,1).
    x, y = np.meshgrid(np.linspace(0, width, nx + 1), np.linspace(0, height, ny + 1))
    points = np.column_stack([x0 + x.ravel(), y0 + y.ravel()])
    node = np.arange(len(points)).reshape(ny + 1, nx + 1)
    quads = np.column_stack(
        [node[:-1, :-1].ravel(), node[:-1, 1:].ravel(), node[1:, :-1].ravel(), node[1:, 1:].ravel()]
    )
    # Tags are what a problem file calls the parts, as in `on = "left"`.
    sides = {"left": node[:, 0], "right": node[:, -1], "bottom": node[0], "top": node[-1]}
    lines = [np.column_stack([side[:-1], side[1:]]) for side in sides.values()]
    tags = [np.full(len(line), k + 1) for k, line in enumerate(lines)]
    mesh = pxf.Mesh.build(
        points,
        units=unit,
        blocks=[("quad", quads)],
        facet_tags=[("line", np.concatenate(lines), np.concatenate(tags))],
        tag_names={k + 1: name for k, name in enumerate(sides)},
    )
    return {"mesh": mesh}
