"""Step-size controllers.

``err`` is the estimated error of a step divided by the tolerance, so a step is
good when ``err <= 1`` (``core.vector.norm(..., kind="wrms")`` gives such a
number). ``order`` is the order of the error estimate: ``err`` behaves like
``dt ** order``. For backward Euler with an estimate of its local error it is 2.

::

    control = helpers.PI(order=2)           # once, in configure

    step = control(dt, err)                 # in every step
    return accept(dt_taken=call.dt, dt_next=step.dt) if step.accepted else reject(dt_next=step.dt)

The exponents follow G. Söderlind, "Digital filters in adaptive time-stepping",
ACM Trans. Math. Softw. 29 (2003) 1-26.
"""

from __future__ import annotations

import math
from typing import NamedTuple


class StepSize(NamedTuple):
    """The controller's answer."""

    #: the step is good enough
    accepted: bool
    #: the size of the next step, or of the next attempt
    dt: float


class Controller:
    """``dt_new = dt * safety * err_n^-b1 * err_(n-1)^-b2 * err_(n-2)^-b3``, with
    the ``b`` divided by the order.

    shrink, grow: limits of ``dt_new / dt``.
    dt_min, dt_max: limits of the size itself.
    """

    def __init__(
        self,
        order: float,
        beta: tuple[float, float, float],
        *,
        safety: float = 0.9,
        shrink: float = 0.2,
        grow: float = 2.0,
        dt_min: float = 0.0,
        dt_max: float = math.inf,
    ) -> None:
        if order <= 0:
            raise ValueError("order must be positive")
        if not 0 < shrink < 1 < grow:
            raise ValueError("need 0 < shrink < 1 < grow")
        self.order = order
        self.beta = beta
        self.safety = safety
        self.shrink = shrink
        self.grow = grow
        self.dt_min = dt_min
        self.dt_max = dt_max
        #: errors of the last accepted steps, newest first
        self.past: list[float] = []

    def __call__(self, dt: float, err: float) -> StepSize:
        """Judges a step of size ``dt`` with error ``err``."""
        if not math.isfinite(err):
            return StepSize(False, self._limit(dt * self.shrink))
        err = max(err, 1e-10)
        accepted = err <= 1.0
        # After a rejection only the present error counts: the past ones belong
        # to a step that did not happen.
        errors = [err, *self.past] if accepted else [err]
        beta = self.beta if accepted else (1.0, 0.0, 0.0)
        factor = self.safety
        for i, b in enumerate(beta):
            e = errors[i] if i < len(errors) else errors[-1]
            factor *= e ** (-b / self.order)
        factor = min(max(factor, self.shrink), self.grow)
        if accepted:
            self.past = [err, *self.past][:2]
        else:
            factor = min(factor, self.safety)
        return StepSize(accepted, self._limit(dt * factor))

    def reset(self) -> None:
        """Forgets the past, for example after a jump in the data."""
        self.past.clear()

    def _limit(self, dt: float) -> float:
        return min(max(dt, self.dt_min), self.dt_max)


class I(Controller):
    """The elementary controller: looks at the last error only."""

    def __init__(self, order: float, **limits: float) -> None:
        super().__init__(order, (1.0, 0.0, 0.0), **limits)


class PI(Controller):
    """Also looks at the error before, which makes the sizes smoother (PI.4.2)."""

    def __init__(self, order: float, **limits: float) -> None:
        super().__init__(order, (3 / 5, -1 / 5, 0.0), **limits)


class PID(Controller):
    """Looks at three errors, for very smooth sizes (H312)."""

    def __init__(self, order: float, **limits: float) -> None:
        super().__init__(order, (1 / 4, 1 / 2, 1 / 4), **limits)
