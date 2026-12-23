"""TODO: what this space does. For now: one dof per mesh node, as for linear elements."""

from fem_sdk import FemError, Module, codes, pxf

mod = Module.from_manifest(__file__)


@mod.build
def build(ctx, call):
    """Numbers the global dofs.

    call.inputs.mesh: the mesh.
    call.inputs.elements: an ElementSpec per block of cells.
    Returns parts: cell_dofs (cells, local dofs) and, where the space has them,
    extraction matrices, NURBS weights and constraints.
    """
    mesh, elements = call.inputs.mesh, call.inputs.elements
    per_vertex = {"vertex": 1, "edge": 0, "face": 0, "cell": 0}
    if len(mesh.blocks) != 1 or elements[0].meta["dofs_per_entity"] != per_vertex:
        raise FemError(codes.module.not_implemented, "only linear elements, one block of cells")
    # TODO: your numbering. Cells that share a dof give it the same number.
    parts = pxf.SpaceParts(
        {"cell_dofs": mesh.blocks[0].connectivity, "dof_coords": mesh.points},
        {"num_dofs": len(mesh.points), "block_size": 1},
        mesh.units["points"],
    )
    return {"parts": parts}


# Optional: @mod.interpolate, @mod.transfer, @mod.geometry and @mod.extract, for spaces
# that do these better than the kernel; say so in [capabilities].
