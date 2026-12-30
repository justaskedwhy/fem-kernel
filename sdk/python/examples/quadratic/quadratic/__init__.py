"""Lagrange elements of order 1 and 2 on triangles and quadrilaterals.

The dofs are values at points: the corners and, with order 2, the middles of the edges and the
centre of a quadrilateral. They are counted in that order, which on a quadrilateral is not the
order of the kernel (pxf-1), so `describe` gives `to_pxf1` there.
"""

from typing import Any

import numpy as np

from fem_sdk import Call, FemError, Module, codes, pxf
from fem_sdk.typing import Ctx, DescribeCall, TabulateCall

mod = Module.from_manifest(__file__)

# The corners of the reference cells, and their edges as pairs of corners (guide, page Reference
# cells).
CORNERS = {
    "tri": [(0, 0), (1, 0), (0, 1)],
    "quad": [(0, 0), (1, 0), (0, 1), (1, 1)],
}
EDGES = {
    "tri": [(0, 1), (0, 2), (1, 2)],
    "quad": [(0, 1), (0, 2), (1, 3), (2, 3)],
}


def powers(cell: str, order: int) -> list[tuple[int, int]]:
    """The powers (i, j) of the terms x^i y^j that the functions are made of."""
    n = range(order + 1)
    return [(i, j) for i in n for j in n if cell == "quad" or i + j <= order]


def dof_points(cell: str, order: int) -> np.ndarray:
    """Where the dofs sit: corners, middles of the edges, inside."""
    corners = np.array(CORNERS[cell], dtype=float)
    if order == 1:
        return corners
    middles = [(corners[a] + corners[b]) / 2 for a, b in EDGES[cell]]
    inside = [np.array([0.5, 0.5])] if cell == "quad" else []
    return np.array([*corners, *middles, *inside])


def monomials(cell: str, order: int, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The terms x^i y^j at the points, and their derivatives."""
    x, y = points.T
    values = [x**i * y**j for i, j in powers(cell, order)]
    dx = [i * x ** max(i - 1, 0) * y**j for i, j in powers(cell, order)]
    dy = [j * x**i * y ** max(j - 1, 0) for i, j in powers(cell, order)]
    return np.stack(values, 1), np.stack([np.stack(dx, 1), np.stack(dy, 1)], 2)


def coefficients(cell: str, order: int) -> np.ndarray:
    """Column i has the factors of the terms in basis function i.

    Function i must be 1 at dof point i and 0 at the others, so the matrix of the terms at the
    dof points times the coefficients is the identity.
    """
    return np.linalg.inv(monomials(cell, order, dof_points(cell, order))[0])


def check(call: Call) -> None:
    if call.cell_type not in CORNERS or call.order not in (1, 2):
        why = f"no order {call.order} on {call.cell_type!r}; there are 1 and 2 on tri and quad"
        raise FemError(codes.element.unsupported_degree, why)


@mod.describe
def describe(ctx: Ctx, call: DescribeCall) -> dict[str, Any]:
    check(call)
    points = dof_points(call.cell_type, call.order)
    arrays = {"ref_dof_points": points}
    if call.cell_type == "quad":
        # pxf-1 counts the points of a quadrilateral row by row, x fastest. With order 2, the
        # point (x, y) has the number 2 x + 3 (2 y).
        arrays["to_pxf1"] = np.rint(call.order * points @ [1, call.order + 1]).astype(np.int32)
    spec = pxf.ElementSpec(
        arrays,
        {
            "family": "Lagrange",
            "order": call.order,
            "cell_type": call.cell_type,
            "value_shape": [],
            "dofs_per_entity": {
                "vertex": 1,
                "edge": call.order - 1,
                "face": 0,
                "cell": call.order - 1 if call.cell_type == "quad" else 0,
            },
            "continuity": "H1",
        },
    )
    return {"spec": spec}


@mod.tabulate
def tabulate(ctx: Ctx, call: TabulateCall) -> dict[str, Any]:
    check(call)
    values, derivs = monomials(call.cell_type, call.order, np.asarray(call.inputs.points))
    c = coefficients(call.cell_type, call.order)
    arrays = {"values": values @ c}
    if call.nderiv:
        arrays["derivs"] = np.einsum("qtd,ti->qid", derivs, c)
    return {
        "table": pxf.BasisTable(
            arrays, {"element_id": f"example.quadratic.{call.cell_type}{call.order}"}
        )
    }
