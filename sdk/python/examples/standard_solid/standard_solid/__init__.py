"""Standard linear solid in 2D (plane strain): a spring, with a spring and a damper beside it.

- div(sigma) = 0
sigma = lambda tr(eps) I + 2 mu eps + 2 mu1 (eps - ev),   ev' = (eps - ev) / tau

ev, the viscous strain, is the memory of the material. The kernel keeps it at the quadrature
points and passes the values of the last accepted solution. Backward Euler in time gives
ev_new = (ev + r eps) / (1 + r) with r = dt / tau.

Strains are written as three numbers, (xx, yy, 2 xy).
"""

from typing import Any

import numpy as np

from fem_sdk import Module, pxf
from fem_sdk.typing import Ctx, LocalCall

mod = Module.from_manifest(__file__)

TRACE = np.array([[1.0, 1, 0], [1, 1, 0], [0, 0, 0]])
SHEAR = np.diag([2.0, 2, 1])  # 2 mu eps from (xx, yy, 2 xy) is mu * SHEAR


@mod.local
def local(ctx: Ctx, call: LocalCall) -> dict[str, Any]:
    b, p = call.inputs.block, call.params
    w = b.weights * b.detj  # (cells, points)
    # The time since the last accepted solution. A problem without [time] has none: then nothing
    # relaxes, and this is the answer to a load put on at once.
    r = b.meta.get("dt", 0.0) / p.tau
    lam, mu, mu1 = p["lambda"], p.mu, p.mu1

    if b.meta["out"] == "matrix":
        B = strain_matrix(b, w.shape)
        # The derivative of sigma with respect to eps, with the ev_new that depends on eps.
        D = lam * TRACE + (mu + mu1 / (1 + r)) * SHEAR
        return {"matrices": np.einsum("cq,cqsi,st,cqtj->cij", w, B, D, B, optimize=True)}

    g = b["coefficients/u/grads"]  # (cells, points, component, direction): du_i/dx_j
    eps = np.stack([g[..., 0, 0], g[..., 1, 1], g[..., 0, 1] + g[..., 1, 0]], axis=-1)
    ev = (b["qp_state/ev"] + r * eps) / (1 + r)
    if b.meta["out"] == "qp_state":
        # Asked once, when the solution is accepted.
        return {"qp_state": {"ev": ev}}

    sigma = lam * eps @ TRACE + mu * eps @ SHEAR + mu1 * (eps - ev) @ SHEAR
    B = strain_matrix(b, w.shape)
    return {"vectors": np.einsum("cq,cqsi,cqs->ci", w, B, sigma)}


def strain_matrix(b: pxf.CellBatch, shape: tuple[int, ...]) -> np.ndarray:
    """The strain of every basis function, (cells, points, 3, functions). The functions go node
    by node: x of node 0, y of node 0, x of node 1, ..."""
    grads = np.einsum("qir,cqrg->cqig", b["basis/u/derivs"], b.jinv)
    B = np.zeros((*shape, 3, 2 * grads.shape[2]))
    B[:, :, 0, 0::2] = B[:, :, 2, 1::2] = grads[..., 0]
    B[:, :, 1, 1::2] = B[:, :, 2, 0::2] = grads[..., 1]
    return B
