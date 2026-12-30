"""TODO: what this solver does. For now: a dense LU, for small problems only."""

from typing import Any

import numpy as np
from fem_sdk import FemError, Module, codes
from fem_sdk.typing import Ctx, SetupCall, SolveCall

mod = Module.from_manifest(__file__)


@mod.setup
def setup(ctx: Ctx, call: SetupCall) -> None:
    """Called for every new matrix.

    call.inputs.matrix: a CsrMatrix, with indptr, indices, data and to_scipy().
    Keep in ctx.state what `solve` needs. Copy arrays: inputs end with the call.
    """
    # TODO: factorize, or set up a preconditioner. A dense matrix is for small systems only.
    n = len(call.inputs.matrix.indptr) - 1
    if n > 5000:
        raise FemError(codes.module.not_implemented, f"{n} unknowns are too many for this solver")
    ctx.state["a"] = call.inputs.matrix.to_dense()


@mod.solve
def solve(ctx: Ctx, call: SolveCall) -> dict[str, Any]:
    """Solves for one right-hand side.

    call.inputs.rhs: the right-hand side. call.inputs.x0: a first guess, or None.
    Fill call.out.solution, and return a report. Its `converged` must be honest.
    """
    # TODO: your solver.
    try:
        call.out.solution[:] = np.linalg.solve(ctx.state["a"], call.inputs.rhs)
    except np.linalg.LinAlgError as e:
        raise FemError(codes.linalg.singular, str(e)) from e
    return {"report": {"converged": True, "iterations": 1}}


# Optional: @mod.eigen for eigenvalue problems; add "eigen" to `ops` in [capabilities].
