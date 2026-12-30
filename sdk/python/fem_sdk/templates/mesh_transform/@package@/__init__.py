"""TODO: what this mesh transform does. For now: it stretches the mesh along x."""

from typing import Any

from fem_sdk import Module, pxf
from fem_sdk.typing import ApplyCall, Ctx

mod = Module.from_manifest(__file__)


@mod.apply
def apply(ctx: Ctx, call: ApplyCall) -> dict[str, Any]:
    """Makes a new mesh from the one it gets.

    call.inputs.mesh: the mesh, read-only.
    call.inputs.indicator: an error per cell, or None.
    Returns mesh; parent, a CellMap, is required when cells were split or merged;
    constraints for hanging nodes.
    """
    mesh = call.inputs.mesh
    # TODO: your transform. This one keeps cells and tags and moves the points.
    points = mesh.points.copy()
    points[:, 0] *= call.params.factor
    return {"mesh": pxf.Mesh({**mesh.arrays, "points": points}, mesh.meta, mesh.units)}
