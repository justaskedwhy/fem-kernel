"""TODO: the scheme. For now: backward Euler for M u' + K u = F(t)."""

from fem_sdk import Module, accept
from fem_sdk.typing import Ctx, InitCall, StepCall, StepResult

mod = Module.from_manifest(__file__)


@mod.init
def init(ctx: Ctx, call: InitCall) -> None:
    """Called once, before the first step.

    call.t0, call.t_end; call.inputs.system.meta says what the equation has: the orders
    of its time derivatives, the fields, the constraints.
    Forget here what `step` kept in ctx.state from an earlier run.
    """


@mod.step
def step(ctx: Ctx, call: StepCall) -> StepResult:
    """One step from call.t, of size call.dt or less.

    call.state.u is the solution, and call.state.v its rate for equations of second
    order. Fill call.out.u_new (and v_new). Never go past call.t_next_output.
    Returns accept(dt_taken=, dt_next=) with the size the step had and the next one,
    reject(dt_next) to try again with another size, or stop().
    """
    t, u = call.t, call.state.u
    dt = min(call.dt, call.t_next_output - t)
    # TODO: your scheme. This one solves for the change d, so that constrained values
    # need no care: (M / dt + K) d = F - K x - M (x - u) / dt.
    x = ctx.core.constraints.apply(u, t + dt)
    with ctx.batch() as b:  # one message for all of these
        lhs = [(1 / dt, "M"), (1.0, "K")]
        stiff = b.core.assemble.combination(lhs, mode="action", x=x)
        mass = b.core.assemble.combination([(1 / dt, "M")], mode="action", x=u)
        force = b.core.assemble.force(t + dt)
        rhs = b.core.vector.combine([(-1.0, stiff), (1.0, mass), (1.0, force)])
        d = b.core.linalg.solve(b.core.assemble.combination(lhs), rhs)
        b.core.vector.combine([(1.0, x), (1.0, d)], out=call.out.u_new)
    return accept(dt_taken=dt, dt_next=call.dt)
