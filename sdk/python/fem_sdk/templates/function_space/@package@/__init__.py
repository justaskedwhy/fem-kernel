"""TODO: what this space does. For now: one dof per mesh node, as for linear elements.

It takes cells of any shape. For more than one dof per vertex, or dofs on edges, faces and
in cells, number them by the `dofs_per_entity` of the elements and take [capabilities] and
the check at the top of `build` along.
"""

from typing import Any

from fem_sdk import FemError, Module, codes, pxf
from fem_sdk.typing import BuildCall, Ctx

mod = Module.from_manifest(__file__)


@mod.build
def build(ctx: Ctx, call: BuildCall) -> dict[str, Any]:
    """Numbers the global dofs.

    call.inputs.mesh: the mesh.
    call.inputs.elements: an ElementSpec per block of cells.
    call.components: how many numbers the field has in each node (block_size).
    Returns parts: cell_nodes (cells, nodes of one) and, where the space has them,
    extraction matrices, NURBS weights and constraints.
    """
    mesh, elements = call.inputs.mesh, call.inputs.elements
    per_vertex = {"vertex": 1, "edge": 0, "face": 0, "cell": 0}
    linear = elements[0].meta["dofs_per_entity"] == per_vertex
    straight = mesh.meta["cell_blocks"][0].get("order", 1) == 1  # nodes at the vertices only
    if len(mesh.blocks) != 1 or not linear or not straight or mesh.meta.get("hanging_faces"):
        raise FemError(
            codes.module.not_implemented,
            "only linear elements on one block of straight cells that meet face to face",
        )
    # TODO: your numbering. Cells that share a dof give it the same number.
    parts = pxf.SpaceParts(
        {"cell_nodes": mesh.blocks[0].connectivity, "node_coords": mesh.points},
        {
            "num_nodes": len(mesh.points),
            "num_dofs": len(mesh.points) * call.components,
            "block_size": call.components,
        },
        mesh.units["points"],
    )
    return {"parts": parts}


# Optional: @mod.interpolate, @mod.transfer, @mod.geometry and @mod.extract, for spaces
# that do these better than the kernel; say so in [capabilities].
