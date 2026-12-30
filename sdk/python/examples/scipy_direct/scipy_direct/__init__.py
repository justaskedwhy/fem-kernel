"""A linear solver module: scipy's sparse LU behind the linalg interface."""

import time
from typing import Any

import numpy as np
from scipy.sparse.linalg import splu

from fem_sdk import FemError, Module, codes
from fem_sdk.typing import Ctx, SetupCall, SolveCall

mod = Module.from_manifest(__file__)


@mod.setup
def setup(ctx: Ctx, call: SetupCall) -> None:
    """Factorizes the matrix. The kernel calls this once per matrix and may then
    solve many times (``reuses_setup``)."""
    a = call.inputs.matrix
    try:
        ctx.state["lu"] = splu(a.to_scipy().tocsc(), permc_spec=ctx.params.ordering)
    except RuntimeError as e:  # "Factor is exactly singular"
        raise FemError(codes.linalg.singular, f"{a.shape[0]} equations: {e}") from None


@mod.solve
def solve(ctx: Ctx, call: SolveCall) -> dict[str, Any]:
    start = time.perf_counter()
    b = np.asarray(call.inputs.rhs)
    call.out.solution[...] = ctx.state["lu"].solve(b)
    return {
        "report": {
            "converged": True,
            "iterations": 1,
            "method": "scipy SuperLU",
            "wall_time_s": time.perf_counter() - start,
        }
    }
