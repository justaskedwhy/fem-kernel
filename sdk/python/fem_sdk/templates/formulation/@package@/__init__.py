"""TODO: the equation. For now: element matrices of -div(k grad u)."""

import numpy as np
from fem_sdk import Module

mod = Module.from_manifest(__file__)


@mod.local
def local(ctx, call):
    """Element matrices and vectors of a batch of cells.

    call.inputs.block: everything at the quadrature points, as arrays with the axes
    c = cell, q = point, i = local dof, r = reference direction, g = x, y, z:
        x (c, q, g), weights (q), detj (c, q), jinv (c, q, r, g),
        block["basis/<field>/values"] (q, i) and block["basis/<field>/derivs"] (q, i, r),
        block["coefficients/<name>/values"].
    Returns matrices (c, i, j) and/or vectors (c, i).
    """
    b = call.inputs.block
    field = b.meta["arguments"][0]["field"]
    grad = np.einsum("qir,cqrg->cqig", b[f"basis/{field}/derivs"], b.jinv)
    w = b.weights * b.detj
    # TODO: your integrals.
    return {"matrices": call.params.k * np.einsum("cq,cqig,cqjg->cij", w, grad, grad)}


# Optional: @mod.local_facets for integrals over facets, and @mod.action, which applies
# the element matrices to a vector without making them.
