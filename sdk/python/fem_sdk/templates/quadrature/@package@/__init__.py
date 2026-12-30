"""TODO: what these rules are. For now: Gauss points, squeezed for triangles and tets."""

from typing import Any

import numpy as np
from fem_sdk import FemError, Module, codes, pxf
from fem_sdk.typing import Ctx, RuleCall

mod = Module.from_manifest(__file__)

# Cell type = its dimension, and whether it is a simplex.
CELLS = {
    "line": (1, False),
    "tri": (2, True),
    "quad": (2, False),
    "tet": (3, True),
    "hex": (3, False),
}


def gauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """n points and weights on [0, 1], exact up to degree 2n - 1."""
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


@mod.rule
def rule(ctx: Ctx, call: RuleCall) -> dict[str, Any]:
    """A quadrature rule on the reference cell.

    call.cell_type: such as "tri", with the corners (0,0) (1,0) (0,1).
    call.degree: polynomials up to this degree must be integrated exactly.
    Returns rule: points (Q, dim) and weights (Q), which add up to the cell's size.
    """
    if call.cell_type not in CELLS:
        why = f"no rule of degree {call.degree} on {call.cell_type!r}"
        raise FemError(codes.element.unsupported_degree, why)
    # TODO: your rules. These start as a grid of points on the unit line, square or cube.
    dim, simplex = CELLS[call.cell_type]
    n = call.degree // 2 + 1
    axes = [gauss(n + k if simplex else n) for k in range(dim)]
    points = np.stack(np.meshgrid(*[x for x, _ in axes], indexing="ij"), axis=-1).reshape(-1, dim)
    weights = np.stack(np.meshgrid(*[w for _, w in axes], indexing="ij")).prod(axis=0).ravel()
    if simplex:
        # Direction k squeezes the ones before it into a corner.
        for k in range(1, dim):
            left = 1 - points[:, k]
            points[:, :k] *= left[:, None]
            weights *= left**k
    r = pxf.QuadratureRule(
        {"points": points, "weights": weights},
        {"cell_type": call.cell_type, "degree": call.degree},
    )
    return {"rule": r}
