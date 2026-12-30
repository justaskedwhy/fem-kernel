"""TODO: what is computed from the solution. For now: its extremes, and cell numbers."""

from typing import Any

import numpy as np
from fem_sdk import Module, pxf
from fem_sdk.typing import Ctx, PostprocessorRunCall

mod = Module.from_manifest(__file__)


@mod.run
def run(ctx: Ctx, call: PostprocessorRunCall) -> dict[str, Any]:
    """Called for every field at every output time.

    call.inputs.solution: the dofs. call.inputs.mesh: the mesh.
    call.inputs.space: the DofMap, when [capabilities] has needs_space = true.
    Returns fields, a list; scalars, a dict of numbers for the report; and indicator,
    an error per cell, for modules that drive refinement.
    """
    u = np.asarray(call.inputs.solution)
    # Polygons have no table of this kind, but arrays of their own in the mesh.
    tables = [b.connectivity for b in call.inputs.mesh.blocks]
    cells = sum(len(t) for t in tables if t is not None)
    # TODO: your quantities.
    number = pxf.Field(np.arange(cells, dtype=float), {"name": "number", "location": "cell"}, "1")
    return {"fields": [number], "scalars": {"min": float(u.min()), "max": float(u.max())}}
