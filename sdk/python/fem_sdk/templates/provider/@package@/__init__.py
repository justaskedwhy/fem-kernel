"""TODO: what this module answers. For now: the solution between two steps, on a line."""

from fem_sdk import Module

mod = Module.from_manifest(__file__)


@mod.hook("output.interpolate")
def interpolate(ctx, call):
    """The unknowns at an output time between two steps.

    call.t: the output time. call.times: the time of every state, the newest first, with
    call.t between the first two. call.dt: the steps between them. call.valid: how many
    states there are, at least 2 and at most the `states` of fem-module.toml.
    call.inputs.values: the unknowns at each of the times. call.inputs.rates and
    call.inputs.d2: their time derivatives; empty when the problem's state has none.
    Returns u: the unknowns at call.t.
    """
    new, old = call.inputs.values[:2]
    s = (call.t - call.times[1]) / call.dt[0]
    # TODO: your formula. It must give the states themselves at both ends of the step.
    return {"u": s * new + (1 - s) * old}
