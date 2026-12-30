"""TODO: what this element is. For now: linear Lagrange on triangles and quads.

For another order or shape, name it in `max_order` and `cell_types` of [capabilities], and
give its dofs and basis below. Dofs need not be values at points (a modal basis, say): then
leave ref_dof_points out. [[bc]] needs them, though.
"""

from typing import Any

import numpy as np
from fem_sdk import Call, FemError, Module, codes, pxf
from fem_sdk.typing import Ctx, DescribeCall, TabulateCall

mod = Module.from_manifest(__file__)

# Cell type = the corners of its reference cell. The basis function of each is 1 there.
CORNERS = {
    "tri": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    "quad": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
}


def check(call: Call) -> None:
    if call.cell_type not in CORNERS or call.order != 1:
        why = f"no order {call.order} on {call.cell_type!r}"
        raise FemError(codes.element.unsupported_degree, why)


@mod.describe
def describe(ctx: Ctx, call: DescribeCall) -> dict[str, Any]:
    """Says how many dofs sit where.

    call.cell_type, call.order: the element that is asked for.
    Returns spec. The dofs are in the order pxf-1 (guide, page Element), or give to_pxf1.
    """
    check(call)
    # TODO: your element. Nodal elements give the point of each dof.
    spec = pxf.ElementSpec(
        {"ref_dof_points": np.array(CORNERS[call.cell_type])},
        {
            "family": "Lagrange",
            "order": call.order,
            "cell_type": call.cell_type,
            "value_shape": [],  # a scalar
            "dofs_per_entity": {"vertex": 1, "edge": 0, "face": 0, "cell": 0},
            "continuity": "H1",
        },
    )
    return {"spec": spec}


@mod.tabulate
def tabulate(ctx: Ctx, call: TabulateCall) -> dict[str, Any]:
    """Evaluates the basis at points of the reference cell.

    call.inputs.points: (Q, dim).
    call.nderiv: 1 when the derivatives are wanted too, else 0.
    Returns table: values (Q, dofs) and derivs (Q, dofs, dim).
    """
    check(call)
    x, y = np.asarray(call.inputs.points).T
    one, zero = np.ones_like(x), np.zeros_like(x)
    # TODO: your basis: its values, and its derivatives in x and in y.
    if call.cell_type == "tri":
        values = [1 - x - y, x, y]
        dx, dy = [-one, one, zero], [-one, zero, one]
    else:
        values = [(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y]
        dx, dy = [y - 1, 1 - y, -y, y], [x - 1, -x, 1 - x, x]
    arrays = {"values": np.column_stack(values)}
    if call.nderiv:
        arrays["derivs"] = np.stack([np.column_stack(dx), np.column_stack(dy)], axis=-1)
    return {"table": pxf.BasisTable(arrays, {"element_id": f"@id@.{call.cell_type}.1"})}


# Optional: @mod.evaluate gives the values of a function from its dofs.
