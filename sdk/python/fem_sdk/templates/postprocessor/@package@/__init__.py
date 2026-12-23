"""TODO: what is computed from the solution. For now: its extremes, and cell numbers."""

import numpy as np
from fem_sdk import Module, pxf

mod = Module.from_manifest(__file__)


@mod.run
def run(ctx, call):
    """Called for every field at every output time.

    call.inputs.solution: the dofs. call.inputs.mesh: the mesh.
    call.inputs.space: the DofMap, when [capabilities] has needs_space = true.
    Returns fields, a list; scalars, a dict of numbers for the report; and indicator,
    an error per cell, for modules that drive refinement.
    """
    u = np.asarray(call.inputs.solution)
    cells = sum(len(b.connectivity) for b in call.inputs.mesh.blocks)
    # TODO: your quantities.
    number = pxf.Field(np.arange(cells, dtype=float), {"name": "number", "location": "cell"}, "1")
    return {"fields": [number], "scalars": {"min": float(u.min()), "max": float(u.max())}}
