"""Newmark's method for ``M u'' + C u' + K u = F(t, u)``."""

from typing import Any

import numpy as np

from fem_sdk import FemError, Module, accept, codes
from fem_sdk.typing import Ctx, InitCall, StepCall, StepResult

mod = Module.from_manifest(__file__)


@mod.init
def init(ctx: Ctx, call: InitCall) -> None:
    meta = call.inputs.system.meta
    if meta["max_order"] != 2:
        raise FemError(codes.plan.time_system, "Newmark's method needs an equation with dt2(u)")
    # Only the matrices that the equation has: without damping there is no C, and a body whose
    # whole stiffness is nonlinear has no K.
    ctx.state["matrices"] = [atom["matrix"] for atom in meta["atoms"]]
    ctx.state["nonlinear"] = meta.get("force", {}).get("nonlinear", False)
    # The state of the kernel has u and v = u' only, so the acceleration is kept here.
    ctx.state["a"] = None


@mod.checkpoint
def checkpoint(ctx: Ctx) -> dict[str, Any]:
    """What a run needs that goes on later (`--resume`). `init` has run before `restore`."""
    return {"a": ctx.state["a"]}


@mod.restore
def restore(ctx: Ctx, data: dict[str, Any]) -> None:
    ctx.state["a"] = data["a"]


def there(ctx: Ctx, **factors: float) -> list[tuple[float, str]]:
    """The factors of the matrices that the equation has: ``[(factor, "M"), ...]``."""
    return [(f, name) for name, f in factors.items() if name in ctx.state["matrices"]]


def first_acceleration(ctx: Ctx, t: float, u: Any, v: Any) -> np.ndarray:
    """From the equation itself: M a = F(t, u) - C v - K u."""
    with ctx.batch() as b:
        parts = [(1.0, b.core.assemble.force(t, u))]
        for name, x in (("C", v), ("K", u)):
            for term in there(ctx, **{name: -1.0}):
                parts.append((1.0, b.core.assemble.combination([term], mode="action", x=x)))
        a = b.core.linalg.solve(
            b.core.assemble.combination([(1.0, "M")]), b.core.vector.combine(parts)
        )
    return a.copy()


@mod.step
def step(ctx: Ctx, call: StepCall) -> StepResult:
    t, u, v = call.t, call.state.u, call.state.v
    beta, gamma = call.params.beta, call.params.gamma
    dt = min(call.dt, call.t_next_output - t)  # land on output times
    t1 = t + dt
    if ctx.state["a"] is None:
        ctx.state["a"] = first_acceleration(ctx, t, u, v)
    a = ctx.state["a"]

    # What the step knows without the new acceleration a1. With it,
    #   u1 = up + beta dt^2 a1   and   v1 = vp + gamma dt a1.
    up = u + dt * v + dt**2 * (0.5 - beta) * a
    vp = v + dt * (1 - gamma) * a

    # Put a1 = m (u1 - up) into the equation at t1, and sort by u1:
    #   (m M + c C + K) u1 = F(t1, u1) + known,   known = (m M + c C) up - C vp
    m, c = 1 / (beta * dt**2), gamma / (beta * dt)
    left = there(ctx, M=m, C=c, K=1.0)
    x = ctx.core.constraints.apply(u, t1)  # u with the prescribed values of t1
    with ctx.batch() as b:
        combination = b.core.assemble.combination
        parts = [(1.0, combination(there(ctx, M=m, C=c), mode="action", x=up))]
        for term in there(ctx, C=-1.0):
            parts.append((1.0, combination([term], mode="action", x=vp)))
        if ctx.state["nonlinear"]:
            # Newton's method in the kernel, for: sum of left * u1 + b = F(t1, u1).
            minus = b.core.vector.combine([(-f, y) for f, y in parts])
            new = b.core.nonlinear.solve(x, t1, terms=left, b=minus, out=call.out.u_new)
        else:
            # Solve for the change d = u1 - x, which is 0 where values are prescribed.
            parts.append((1.0, b.core.assemble.force(t1)))
            parts.append((-1.0, combination(left, mode="action", x=x)))
            d = b.core.linalg.solve(combination(left), b.core.vector.combine(parts))
            new = b.core.vector.combine([(1.0, x), (1.0, d)], out=call.out.u_new)
    if not new.info.get("converged", True):
        raise FemError(codes.nonlinear.not_converged, f"Newton's method did not converge at {t1:g}")

    a1 = m * (call.out.u_new - up)
    call.out.v_new[:] = vp + gamma * dt * a1
    ctx.state["a"] = a1
    return accept(dt_next=call.dt, dt_taken=dt)
