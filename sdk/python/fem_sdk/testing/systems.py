"""Small systems with known solutions.

`linear` and `eigen` give the linear systems and eigenproblems of the kernel's
fixture pack, which the conformance suites use too. The other functions give
time-dependent systems. Such a system is ``M u'' + C u' + K u + rhs(t, u) = 0``, or with a first derivative
only ``M u' + K u + rhs(t, u) = 0``: ``M`` always belongs to the highest order
(D-033), and ``rhs`` stands on the same side as the matrices. ``core.assemble.force`` gives it with the
opposite sign, as the kernel does: ``M u'' + C u' + K u = F``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class System:
    """The equations a FakeKernel assembles, as dense matrices."""

    #: order of the time derivative = matrix; order 0 is the stiffness
    matrices: Mapping[float, Any]
    #: ``rhs(t, u)``: the nonlinear and source terms
    rhs: Callable[[float, np.ndarray], Any] | None = None
    #: ``jacobian(t, u)``: d rhs / d u; None when rhs does not depend on u
    jacobian: Callable[[float, np.ndarray], Any] | None = None
    #: constrained dof = value, or a function of time
    constraints: Mapping[int, float | Callable[[float], float]] = field(default_factory=dict)
    #: ``exact(t)``: the solution, when it is known
    exact: Callable[[float], np.ndarray] | None = None
    #: the unit of the unknown
    units: str = "1"
    #: the unit of time, as modules see it in ``call.time_unit``
    time_units: str = "1"
    #: a term of the weak form = its matrix or vector, or a function that makes it from
    #: the coefficients the module gives, for ``core.assemble.term``. Spaces do not
    #: matter: ``{"k*u*v*dx": lambda k: np.diag(k)}``
    terms: Mapping[str, Any] = field(default_factory=dict)
    #: coefficients of the problem that ``core.form.eval`` knows: name = number, or an
    #: expression of x, y, z and t
    coefficients: Mapping[str, float | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.matrices = {
            float(k): np.atleast_2d(np.asarray(v, dtype=float)) for k, v in self.matrices.items()
        }
        sizes = {m.shape for m in self.matrices.values()}
        if len(sizes) != 1 or len({*next(iter(sizes))}) != 1:
            raise ValueError(f"the matrices must be square and of one size, found {sizes}")

    @property
    def size(self) -> int:
        """Number of dofs."""
        return len(next(iter(self.matrices.values())))

    @property
    def orders(self) -> list[float]:
        """The orders of the time derivatives, highest first."""
        return sorted(self.matrices, reverse=True)

    @property
    def classical(self) -> bool:
        """Only whole orders up to 2."""
        return all(o in (0.0, 1.0, 2.0) for o in self.matrices)

    @property
    def states(self) -> int:
        """How many state vectors a step carries: u, u', ..."""
        return max(1, math.ceil(self.orders[0]))

    @property
    def operators(self) -> dict[str, np.ndarray]:
        """The matrices by the name the kernel gives them: M, C and K, or atom0,
        atom1, ... when an order is not whole."""
        top = self.orders[0]
        out = {}
        for i, o in enumerate(self.orders):
            name = "K" if o == 0 else "M" if o == top else "C"
            out[name if self.classical else f"atom{i}"] = self.matrices[o]
        return out


@dataclass
class LinearSystem:
    """``matrix x = rhs``; ``solution`` is None when no x solves it."""

    matrix: np.ndarray
    rhs: np.ndarray
    solution: np.ndarray | None
    symmetric: bool
    positive_definite: bool


@dataclass
class EigenProblem:
    """``k x = l m x``; ``values`` are all l, smallest first, as real numbers when
    the problem is symmetric and complex ones otherwise."""

    k: np.ndarray
    m: np.ndarray
    values: np.ndarray
    symmetric: bool


@cache
def _pack() -> Any:
    return json.loads(Path(__file__).with_name("_systems.json").read_text(encoding="utf-8"))


def _find(kind: str, name: str) -> Any:
    every = {s["name"]: s for s in _pack()[kind]}
    if name not in every:
        raise ValueError(f"no system {name!r}; there are {', '.join(every)}")
    return every[name]


def linear(name: str) -> LinearSystem:
    """A linear system by name: ``laplace_2d``, ``convection_diffusion``,
    ``saddle_point`` or ``pure_neumann``, which has no solution."""
    s = _find("linear", name)
    x = s["solution"]
    return LinearSystem(
        np.array(s["matrix"], dtype=float),
        np.array(s["rhs"], dtype=float),
        None if x is None else np.array(x, dtype=float),
        s["symmetric"],
        s["positive_definite"],
    )


def eigen(name: str) -> EigenProblem:
    """An eigenproblem by name: ``diagonal``, ``laplace_1d``, ``laplace_2d``,
    ``string`` or ``ring``, which is not symmetric."""
    s = _find("eigen", name)
    k = np.array(s["k"], dtype=float)
    m = np.eye(len(k)) if s["m"] is None else np.array(s["m"], dtype=float)
    pairs = np.array(s["values"], dtype=float)
    values = pairs[:, 0] if s["symmetric"] else pairs[:, 0] + 1j * pairs[:, 1]
    return EigenProblem(k, m, values, s["symmetric"])


def scalar_decay(rate: float = 1.0) -> System:
    """``u' + rate u = 0``; from ``u(0) = 1`` the solution is ``exp(-rate t)``."""
    return System(
        {1: [[1.0]], 0: [[rate]]},
        exact=lambda t: np.array([math.exp(-rate * t)]),
    )


def harmonic_oscillator(omega: float = 1.0) -> System:
    """``u'' + omega^2 u = 0``; from ``u = 1, u' = 0`` it is ``cos(omega t)``."""
    return System(
        {2: [[1.0]], 0: [[omega**2]]},
        exact=lambda t: np.array([math.cos(omega * t)]),
    )


def heat_1d(n: int = 10) -> System:
    """The heat equation on (0, 1) with ``n`` linear elements' inner nodes as dofs
    and u = 0 at both ends.

    From the slowest mode, ``sin(pi x)`` at the nodes ``x = (i + 1) / (n + 1)``,
    the semi-discrete solution keeps its shape and decays; ``exact`` gives it.
    """
    h = 1.0 / (n + 1)

    def tridiagonal(d: float, e: float) -> np.ndarray:
        return np.diag([d] * n) + np.diag([e] * (n - 1), 1) + np.diag([e] * (n - 1), -1)

    mass = tridiagonal(4 * h / 6, h / 6)
    stiffness = tridiagonal(2 / h, -1 / h)
    mode = np.sin(np.pi * h * np.arange(1, n + 1))
    c = math.cos(math.pi * h)
    rate = (6 / h**2) * (1 - c) / (2 + c)
    return System({1: mass, 0: stiffness}, exact=lambda t: mode * math.exp(-rate * t))


def fractional_relaxation(alpha: float = 0.5, rate: float = 1.0) -> System:
    """``D^alpha u + rate u = 0`` with the Caputo derivative, ``0 < alpha < 1``.

    From ``u(0) = 1`` the solution is the Mittag-Leffler function
    ``E_alpha(-rate t^alpha)``. ``exact`` sums its series, so it takes
    ``rate t^alpha <= 5``.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between 0 and 1")

    def exact(t: float) -> np.ndarray:
        z = rate * t**alpha
        if alpha == 0.5:
            return np.array([math.exp(z * z) * math.erfc(z)])
        if z > 5:
            raise ValueError(f"rate t^alpha = {z:.3g} is too large for the series")
        terms, k = [], 0
        while k * alpha + 1 < 170:
            term = z**k / math.gamma(k * alpha + 1)
            terms.append(-term if k % 2 else term)
            if term < 1e-18 and k > z:
                break
            k += 1
        return np.array([math.fsum(terms)])

    return System({alpha: [[1.0]], 0: [[rate]]}, exact=exact)


__all__ = [
    "EigenProblem",
    "LinearSystem",
    "System",
    "eigen",
    "fractional_relaxation",
    "harmonic_oscillator",
    "heat_1d",
    "linear",
    "scalar_decay",
]
