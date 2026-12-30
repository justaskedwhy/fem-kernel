"""TODO: the equation. For now: -div(k grad u) = 0 for one unknown.

It takes the place of the weak form in a problem file:

    [equations]
    use = "<module id>@^0.1"
    params = { k = 2.0 }
"""

from typing import Any

import numpy as np
from fem_sdk import Module
from fem_sdk.typing import Ctx, LocalCall

mod = Module.from_manifest(__file__)


@mod.local
def local(ctx: Ctx, call: LocalCall) -> dict[str, Any]:
    """The element matrices or vectors of a batch of cells, for one test and one trial field.

    b.meta["out"] says which of them the kernel wants: "vector" is the residual at the
    state u, everything on the left side of ... = 0; "matrix" is its derivative.
    b.meta["term"] is "rest" for the equation without its time derivatives. In a problem
    with [time], b.meta["time"] is the time t, b.meta["dt"] the time since the last accepted
    solution (the step size), and b.meta["step"] the number of the step, from 0.

    call.inputs.block: everything at the quadrature points, as arrays with the axes
    c = cell, q = point, i = local dof, r = reference direction, g = x, y, z:
        x (c, q, g), weights (q), detj (c, q), jinv (c, q, r, g),
        block["basis/<field>/values"] (q, i) and block["basis/<field>/derivs"] (q, i, r),
        block["coefficients/<name>/values"] (c, q) and /grads (c, q, g), the unknowns among
        them; a vector has its components after q: (c, q, k) and (c, q, k, g).
    Nothing here depends on the shape of the cells or the order of the elements.
    Returns matrices (c, i, j) and/or vectors (c, i).
    """
    b = call.inputs.block
    field = b.meta["arguments"][0]["field"]
    grad = np.einsum("qir,cqrg->cqig", b[f"basis/{field}/derivs"], b.jinv)
    w = b.weights * b.detj
    # TODO: your integrals.
    if b.meta.get("out") == "vector":
        flux = call.params.k * b[f"coefficients/{field}/grads"]
        return {"vectors": np.einsum("cq,cqig,cqg->ci", w, grad, flux)}
    return {"matrices": call.params.k * np.einsum("cq,cqig,cqjg->cij", w, grad, grad)}


# Optional: @mod.local_facets for integrals over facets, and @mod.action, which applies
# the element matrices to a vector without making them. The capabilities `facets` and
# `action` in the manifest switch them on; `terms = ["dt", "rest"]` adds a time derivative.
#
# Optional: values the module keeps at the quadrature points, such as a plastic strain.
# Declare each in the manifest:
#     [[storage]]
#     name = "alpha"
#     kind = "qp_state"
#     units = "1"
# b["qp_state/alpha"] (c, q) then has the values of the last accepted solution. Once a new
# solution is accepted, local is called with b.meta["out"] == "qp_state" and returns the new
# ones: {"qp_state": {"alpha": new}}. Compute them only then, never in between. A rate is
# (new - old) / b.meta["dt"].
