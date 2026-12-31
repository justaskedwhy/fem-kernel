"""Backward Euler for ``M u' + K u = F(t)`` with an adaptive step size."""

from typing import Any

import numpy as np

from fem_sdk import Module, accept, helpers, reject
from fem_sdk.typing import Ctx, InitCall, Params, StepCall, StepResult

mod = Module.from_manifest(__file__)


@mod.configure
def configure(ctx: Ctx, params: Params) -> None:
    # The error estimate below is of second order in dt.
    ctx.state["control"] = helpers.PI(order=2)


@mod.init
def init(ctx: Ctx, call: InitCall) -> None:
    ctx.state["control"].reset()
    ctx.state["rate"] = None  # (u_n - u_(n-1)) / dt of the step before


@mod.checkpoint
def checkpoint(ctx: Ctx) -> dict[str, Any]:
    """What `step` needs of the steps before, for a run that goes on later (`--resume`)."""
    return {"rate": ctx.state["rate"], "past": ctx.state["control"].past}


@mod.restore
def restore(ctx: Ctx, data: dict[str, Any]) -> None:
    ctx.state["rate"] = data["rate"]
    ctx.state["control"].past = data["past"]


def first_rate(ctx: Ctx, t: float, u: np.ndarray) -> np.ndarray:
    """u' at the start, from the equation itself: M u' = F(t) - K u."""
    with ctx.batch() as b:
        stiff = b.core.assemble.combination([(-1.0, "K")], mode="action", x=u)
        force = b.core.assemble.force(t)
        rhs = b.core.vector.combine([(1.0, stiff), (1.0, force)])
        rate = b.core.linalg.solve(b.core.assemble.combination([(1.0, "M")]), rhs)
    return rate.copy()


@mod.step
def step(ctx: Ctx, call: StepCall) -> StepResult:
    t, u, new = call.t, call.state.u, call.out.u_new
    dt = min(call.dt, call.t_next_output - t)  # land on output times
    t1 = t + dt

    # Solve for the change d = u_new - u, so that constrained values need no care:
    # (M / dt + K) d = F(t1) - K x - M (x - u) / dt, with x = u plus the
    # constrained values at t1.
    x = ctx.core.constraints.apply(u, t1)
    with ctx.batch() as b:
        lhs = b.core.assemble.combination([(1 / dt, "M"), (1.0, "K")])
        stiff = b.core.assemble.combination([(1 / dt, "M"), (1.0, "K")], mode="action", x=x)
        mass = b.core.assemble.combination([(1 / dt, "M")], mode="action", x=u)
        force = b.core.assemble.force(t1)
        rhs = b.core.vector.combine([(-1.0, stiff), (1.0, mass), (1.0, force)])
        d = b.core.linalg.solve(lhs, rhs)
        b.core.vector.combine([(1.0, x), (1.0, d)], out=new)

    # The local error is dt^2 u'' / 2, and u'' shows in how the rate changes.
    rate = (new - u) / dt
    if ctx.state["rate"] is None:
        ctx.state["rate"] = first_rate(ctx, t, u)
    error = 0.5 * dt * (rate - ctx.state["rate"])
    p = call.params
    size = ctx.core.vector.norm(error, kind="wrms", ref=new, rtol=p.rtol, atol=p.atol)
    ok, dt_next = ctx.state["control"](dt, size)
    if not ok:
        return reject(dt_next, reason=f"the error is {size:.2g} times the tolerance")
    ctx.state["rate"] = rate
    if dt < call.dt:
        dt_next = max(dt_next, call.dt)  # shortened for an output time only
    return accept(dt_taken=dt, dt_next=dt_next)
