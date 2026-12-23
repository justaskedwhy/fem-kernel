"""TODO: what this mesher does. For now: a square of equal quads."""

import numpy as np
from fem_sdk import Module, pxf

mod = Module.from_manifest(__file__)


@mod.generate
def generate(ctx, call):
    """Builds the mesh.

    call.inputs.geometry: the [geometry] table of the problem, a dict. Its values
        are numbers with units as text, such as "2 m"; file paths are absolute.
    call.params: the params of the slot, as in the manifest.
    Returns mesh, and refcells for cell types of your own.
    """
    n = call.params.cells
    # TODO: your mesh. The nodes of a quad come in the order (0,0) (1,0) (0,1) (1,1).
    x, y = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
    points = np.column_stack([x.ravel(), y.ravel()])
    node = np.arange(len(points)).reshape(n + 1, n + 1)
    quads = np.column_stack(
        [node[:-1, :-1].ravel(), node[:-1, 1:].ravel(), node[1:, :-1].ravel(), node[1:, 1:].ravel()]
    )
    left = np.column_stack([node[:-1, 0], node[1:, 0]])
    # Tags are what a problem file calls the parts: here `left`.
    mesh = pxf.Mesh.build(
        points,
        units="m",
        blocks=[("quad", quads)],
        facet_tags=[("line", left, np.full(n, 1))],
        tag_names={1: "left"},
    )
    return {"mesh": mesh}
