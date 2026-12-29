"""TODO: what this element is. For now: linear Lagrange on triangles."""

import numpy as np
from fem_sdk import FemError, Module, codes, pxf

mod = Module.from_manifest(__file__)


def check(call):
    if (call.cell_type, call.order) != ("tri", 1):
        why = f"no order {call.order} on {call.cell_type!r}"
        raise FemError(codes.element.unsupported_degree, why)


@mod.describe
def describe(ctx, call):
    """Says how many dofs sit where.

    call.cell_type, call.order: the element that is asked for.
    Returns spec. The dofs are in the order pxf-1 (guide, page Element), or give to_pxf1.
    """
    check(call)
    # TODO: your element. Nodal elements give the point of each dof.
    spec = pxf.ElementSpec(
        {"ref_dof_points": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])},
        {
            "family": "Lagrange",
            "order": 1,
            "cell_type": "tri",
            "value_shape": [],  # a scalar
            "dofs_per_entity": {"vertex": 1, "edge": 0, "face": 0, "cell": 0},
            "continuity": "H1",
        },
    )
    return {"spec": spec}


@mod.tabulate
def tabulate(ctx, call):
    """Evaluates the basis at points of the reference cell.

    call.inputs.points: (Q, dim).
    call.nderiv: 1 when the derivatives are wanted too, else 0.
    Returns table: values (Q, dofs) and derivs (Q, dofs, dim).
    """
    check(call)
    x, y = np.asarray(call.inputs.points).T
    # TODO: your basis.
    arrays = {"values": np.column_stack([1 - x - y, x, y])}
    if call.nderiv:
        arrays["derivs"] = np.tile([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]], (len(x), 1, 1))
    return {"table": pxf.BasisTable(arrays, {"element_id": "@id@.tri.1"})}


# Optional: @mod.evaluate gives the values of a function from its dofs.
