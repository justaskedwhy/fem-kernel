"""TODO: what these rules are. For now: one point in the middle of the cell."""

from fem_sdk import FemError, Module, codes, pxf

mod = Module.from_manifest(__file__)

# Cell type = its middle and its size.
CELLS = {
    "line": ([1 / 2], 1.0),
    "tri": ([1 / 3] * 2, 1 / 2),
    "quad": ([1 / 2] * 2, 1.0),
    "tet": ([1 / 4] * 3, 1 / 6),
    "hex": ([1 / 2] * 3, 1.0),
}


@mod.rule
def rule(ctx, call):
    """A quadrature rule on the reference cell.

    call.cell_type: such as "tri", with the corners (0,0) (1,0) (0,1).
    call.degree: polynomials up to this degree must be integrated exactly.
    Returns rule: points (Q, dim) and weights (Q), which add up to the cell's size.
    """
    if call.cell_type not in CELLS or call.degree > 1:
        why = f"no rule of degree {call.degree} on {call.cell_type!r}"
        raise FemError(codes.element.unsupported_degree, why)
    # TODO: your rules.
    middle, size = CELLS[call.cell_type]
    r = pxf.QuadratureRule(
        {"points": [middle], "weights": [size]},
        {"cell_type": call.cell_type, "degree": call.degree},
    )
    return {"rule": r}
