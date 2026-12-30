"""The meshes of the kernel's fixture pack, which the conformance suites use too,
and batches of their cells for formulation modules."""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from .. import pxf
from ..shm import DTYPES


@cache
def _pack() -> Any:
    return json.loads(Path(__file__).with_name("_meshes.json").read_text(encoding="utf-8"))


def names() -> list[str]:
    """The names of the meshes."""
    return list(_pack()["meshes"])


def _find(name: str) -> Any:
    if name not in _pack()["meshes"]:
        raise ValueError(f"no mesh {name!r}; there are {', '.join(names())}")
    return _pack()["meshes"][name]


def mesh(name: str) -> pxf.Mesh:
    """A mesh by name, such as ``square_tri``, ``cube_hex`` or ``annulus_p2``; see
    :func:`names`."""
    m = _find(name)
    arrays = {
        path: np.array(a["values"], dtype=DTYPES[a["dtype"]]).reshape(a["shape"])
        for path, a in m["arrays"].items()
    }
    units = {path: a["unit"] for path, a in m["arrays"].items() if "unit" in a}
    return pxf.Mesh(arrays, json.loads(json.dumps(m["meta"])), units)


def cell_batch(
    name: str,
    order: int = 1,
    *,
    block: int = 0,
    block_size: int = 1,
    field: str = "u",
    coefficients: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    out: str = "matrix",
    term: str = "rest",
    time: float = 0.0,
    dt: float | None = None,
    step: int | None = None,
) -> pxf.CellBatch:
    """The cells of one block of a mesh, as the kernel gives them to a formulation
    module, with a Lagrange basis of order 1 or 2 and a rule for polynomials of
    degree 4::

        k.call("local", block=fixtures.cell_batch("square_tri", order=2)).matrices

    coefficients: name = the values at the nodes of the mesh, or a function of the
        points ``(n, gdim)``. In the cells they are interpolated, with gradients.
    state: name = values at the quadrature points, for ``[[storage]]`` fields. One
        number stands for all points.
    out, term, time, dt, step: what a module finds in ``block.meta``. The kernel gives
        dt and step only in a problem with ``[time]``.

    As in the kernel, a value of one number has no axis of its own: ``(cells, points)``,
    and ``(cells, points, 3)`` for a vector of three.
    """
    m = mesh(name)
    path = f"blocks/{block}/connectivity"
    if path not in m.arrays:
        raise ValueError(f"block {block} of {name} has no cells with a reference shape")
    conn = m.arrays[path]
    info = m.meta["cell_blocks"][block]
    cell = str(info["cell_type"]).rstrip("0123456789")
    table = _pack()["cells"][cell]
    if str(order) not in table["basis"]:
        raise ValueError(f"order must be 1 or 2, not {order}")
    dim, gdim = int(table["dim"]), int(m.meta["gdim"])
    weights = np.array(table["weights"])
    values, derivs = _basis(table, order)
    shape, slopes = _basis(table, info.get("order") or 1)
    points = m.arrays["points"][:, :gdim]
    corners = points[conn]
    x = np.einsum("qa,cag->cqg", shape, corners)
    jac = np.einsum("qar,cag->cqgr", slopes, corners)
    # The left inverse; for cells of the dimension of space it is the inverse.
    gram = np.einsum("cqgr,cqgs->cqrs", jac, jac)
    jinv = np.linalg.solve(gram, np.swapaxes(jac, 2, 3))
    n_cells, n_points = len(conn), len(weights)
    arrays: dict[str, Any] = {
        "cells": np.arange(n_cells, dtype=np.int32),
        "weights": weights,
        "x": x,
        "detj": np.sqrt(np.linalg.det(gram)),
        "jinv": jinv,
        f"basis/{field}/values": values,
        f"basis/{field}/derivs": derivs,
    }
    given = dict(coefficients or {})
    for key, v in given.items():
        nodal = np.asarray(v(points) if callable(v) else v, dtype=float)
        nodal = np.broadcast_to(nodal, (len(points),)) if nodal.ndim == 0 else nodal
        nodal = nodal.reshape(len(points), -1)[conn]
        at_points = np.einsum("qa,cak->cqk", shape, nodal)
        grads = np.einsum("qar,cak,cqrg->cqkg", slopes, nodal, jinv, optimize=True)
        arrays[f"coefficients/{key}/values"] = _scalar(at_points)
        arrays[f"coefficients/{key}/grads"] = _scalar(grads)
    for key, v in (state or {}).items():
        s = np.asarray(v, dtype=float)
        s = np.broadcast_to(s, (n_cells, n_points, 1)) if s.ndim == 0 else s
        arrays[f"qp_state/{key}"] = _scalar(np.array(s.reshape(n_cells, n_points, -1)))
    meta: dict[str, Any] = {
        "cell_block": block,
        "cell_type": cell,
        "dim": dim,
        "gdim": gdim,
        "time": time,
        "term": term,
        "out": out,
        "coefficients": list(given),
        "arguments": [
            {"field": field, "role": role, "block_size": block_size}
            for role in (["test", "trial"] if out == "matrix" else ["test"])
        ],
    }
    if dt is not None:
        meta["dt"] = float(dt)
    if step is not None:
        meta["step"] = int(step)
    units = {k: "1" for k in arrays if k != "cells"}
    return pxf.CellBatch(arrays, meta, units)


def _scalar(v: np.ndarray) -> np.ndarray:
    """Without the axis of the components where there is only one."""
    return v[:, :, 0] if v.shape[2] == 1 else v


def _basis(table: Any, order: int) -> tuple[np.ndarray, np.ndarray]:
    b = table["basis"][str(order)]
    values = np.array(b["values"]).reshape(-1, b["ndofs"])
    return values, np.array(b["derivs"]).reshape(len(values), b["ndofs"], -1)


__all__ = ["cell_batch", "mesh", "names"]
