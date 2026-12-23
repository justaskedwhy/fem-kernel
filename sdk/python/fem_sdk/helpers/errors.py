"""Error estimates of a step, relative to a tolerance."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..pxf import plain


def wrms(e: Any, ref: Any, rtol: float, atol: float = 0.0) -> float:
    """The weighted root mean square of ``e``: 1 when the entries are as large as
    ``atol + rtol |ref|``. The numpy version of ``core.vector.norm`` with
    ``kind="wrms"``; the service also leaves out constrained dofs."""
    e = np.asarray(plain(e))
    w = atol + rtol * np.abs(np.asarray(plain(ref)))
    if np.any((w == 0) & (e != 0)):
        return float("inf")
    q = np.divide(e, w, out=np.zeros_like(e, dtype=float), where=w > 0)
    return float(np.sqrt(np.mean(q * q))) if q.size else 0.0


def embedded_error(
    stages: Sequence[Any], b: Sequence[float], b_hat: Sequence[float], dt: float
) -> np.ndarray:
    """The error estimate of an embedded Runge-Kutta pair,
    ``dt * sum_i (b_i - b_hat_i) k_i``, from the stage rates ``k_i`` and the weights
    of the two methods."""
    if not len(stages) == len(b) == len(b_hat):
        raise ValueError(f"{len(stages)} stages, {len(b)} and {len(b_hat)} weights")
    out = np.zeros_like(np.asarray(plain(stages[0]), dtype=float))
    for k, x, y in zip(stages, b, b_hat):
        if x != y:
            out += dt * (x - y) * np.asarray(plain(k))
    return out
