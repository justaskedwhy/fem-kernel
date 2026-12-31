"""Modules under FakeKernel: ports, services, batches and mistakes."""

import numpy as np
import pytest

from fem_sdk import Cancelled, FemError, NumericalError, accept, codes, pxf, reject, stop
from fem_sdk.interfaces import BY_TYPE
from fem_sdk.testing import FakeKernel, ProtocolError, systems

A = np.array([[4.0, 1.0], [1.0, 3.0]])


def dense_solver(module, more=""):
    mod = module("linalg", more)

    @mod.setup
    def setup(ctx, call):
        ctx.state["a"] = call.inputs.matrix.to_dense()

    @mod.solve
    def solve(ctx, call):
        call.out.solution[...] = np.linalg.solve(ctx.state["a"], call.inputs.rhs)
        return {"report": {"converged": True, "iterations": 1}}

    return mod


def csr(a):
    from scipy.sparse import csr_matrix

    return pxf.CsrMatrix.from_scipy(csr_matrix(a))


def test_a_solver(module):
    k = FakeKernel(dense_solver(module))
    k.call("setup", matrix=csr(A))
    r = k.call("solve", rhs=np.array([1.0, 2.0]))
    assert A @ r.solution == pytest.approx([1, 2])
    assert r.report.meta["converged"] is True
    k.shutdown()
    assert k.calls == []  # a solver without services


def test_inputs_are_read_only(module):
    mod = module("linalg")

    @mod.setup
    def setup(ctx, call):
        call.inputs.matrix.data[0] = 0.0

    with pytest.raises(ValueError, match="read-only"):
        FakeKernel(mod).call("setup", matrix=csr(A))


PARAMS = """
[parameters]
type = "object"
additionalProperties = false
[parameters.properties.tol]
type = "number"
default = 1e-8
exclusiveMinimum = 0
"""


def test_params(module):
    mod = dense_solver(module, PARAMS)
    seen = []

    @mod.configure
    def configure(ctx, params):
        seen.append(params.tol)

    FakeKernel(mod).call("setup", matrix=csr(A))
    FakeKernel(mod, params={"tol": 1e-3}).call("setup", matrix=csr(A))
    assert seen == [1e-8, 1e-3]
    for bad in ({"tol": -1.0}, {"tool": 1.0}, {"tol": "small"}):
        with pytest.raises(FemError) as e:
            FakeKernel(mod, params=bad).call("setup", matrix=csr(A))
        assert e.value.category == "invalid_params"


def test_missing_operations_are_named(module):
    mod = module("linalg")
    assert mod.missing() == ["@mod.setup"]
    with pytest.raises(FemError, match="setup"):
        FakeKernel(mod)
    with pytest.raises(AttributeError, match="no 'step'"):
        mod.step  # noqa: B018 - the access is the test


def test_missing_outputs_are_named(module):
    mod = dense_solver(module)
    mod.interface.handlers["solve"] = lambda ctx, call: {"report": {"converged": True}}
    k = FakeKernel(mod)
    k.call("setup", matrix=csr(A))
    with pytest.raises(FemError, match="solution"):
        k.call("solve", rhs=np.ones(2))


SERVICES = """
[requires.services]
"core.assemble.combination" = ">=1.0"
"core.assemble.matrix" = ">=1.0"
"core.linalg.solve" = ">=1.0"
"core.vector.combine" = ">=1.0"
"core.vector.norm" = ">=1.0"
"core.history.open" = ">=1.0"
"core.history.append" = ">=1.0"
"core.history.combine" = ">=1.0"
"core.history.info" = ">=1.0"
"core.history.read" = ">=1.0"
"core.history.times" = ">=1.0"
"""


def integrator(module, step, more=SERVICES):
    mod = module("time_integrator", more)

    @mod.init
    def init(ctx, call):
        pass

    mod.step(step)
    return mod


def explicit_euler(ctx, call):
    """u' = -M^-1 (K u) with a batch: every call in it uses the one before."""
    u = call.inputs.state[0]
    with ctx.batch() as b:
        r = b.core.assemble.combination([(-1.0, "K")], mode="action", x=u)
        k = b.core.linalg.solve(a=b.core.assemble.matrix("M"), b=r)
        new = b.core.vector.combine([(1.0, u), (call.dt, k)])
    return {"result": accept(dt_taken=call.dt, dt_next=call.dt), "state_new": [new]}


def test_batches(module):
    s = systems.heat_1d(5)
    k = FakeKernel(integrator(module, explicit_euler), system=s)
    run = k.integrate(t_end=0.1, dt0=1e-3, u0=s.exact(0.0))
    assert run.steps == 100
    assert run.u[-1] == pytest.approx(s.exact(0.1), rel=2e-2)
    assert {name for name, _ in k.calls} >= {"core.assemble.combination", "core.linalg.solve"}


def test_services_must_be_in_the_manifest(module):
    k = FakeKernel(integrator(module, explicit_euler, ""), system=systems.scalar_decay())
    with pytest.raises(FemError) as e:
        k.integrate(t_end=1.0, dt0=0.1, u0=[1.0])
    assert e.value.code == codes.host.service_missing


def test_a_failed_batch_raises_the_reason(module):
    def step(ctx, call):
        with ctx.batch() as b:
            a = b.core.assemble.combination([(0.0, "M")])
            b.core.linalg.solve(a=a, b=call.inputs.state[0])
        return reject(dt_next=call.dt)

    k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
    with pytest.raises(FemError) as e:
        k.integrate(t_end=1.0, dt0=0.1, u0=[1.0])
    assert e.value.code == codes.linalg.singular


def test_results_of_an_open_batch_are_refused(module):
    def step(ctx, call):
        with ctx.batch() as b:
            float(b.core.vector.norm(call.inputs.state[0]))
        return reject(dt_next=call.dt)

    k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
    with pytest.raises(Exception, match="batch"):
        k.integrate(t_end=1.0, dt0=0.1, u0=[1.0])


def test_rejects_and_stops(module):
    def step(ctx, call):
        if call.dt > 0.05:
            return reject(dt_next=0.05, reason="too large")
        if call.t > 0.12:
            return stop("steady")
        return {
            "result": accept(dt_taken=call.dt, dt_next=call.dt),
            "state_new": [call.inputs.state[0] * 0.5],
        }

    k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
    run = k.integrate(t_end=1.0, dt0=0.1, u0=[8.0])
    assert run.rejects == 1 and run.stopped == "steady"
    assert run.u[-1].tolist() == [1.0]


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_sizes_of_a_step(bad):
    for f in (
        lambda: accept(dt_taken=bad, dt_next=1.0),
        lambda: accept(dt_taken=1.0, dt_next=bad),
        lambda: reject(bad),
    ):
        with pytest.raises(FemError, match="give a size above zero") as e:
            f()
        assert e.value.code == codes.step.bad_status
    with pytest.raises(TypeError):
        accept(1.0)  # which of the two?
    with pytest.raises(TypeError):
        accept(dt_next=1.0)


def test_the_kernel_checks_the_sizes_too(module):
    for sizes, what in [
        ({"dt_next": 0.1}, "dt_taken = None"),
        ({"dt_taken": 0.1}, "dt_next = None"),
        ({"dt_taken": 0.2, "dt_next": 0.1}, "at most dt = 0.1"),
    ]:

        def step(ctx, call, sizes=sizes):
            return {"result": {"status": "accepted", **sizes}, "state_new": [np.ones(1)]}

        k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
        with pytest.raises(FemError, match=what) as e:
            k.integrate(t_end=1.0, dt0=0.1, u0=[1.0])
        assert e.value.code == codes.step.bad_status


def test_a_stop_with_a_state_of_a_shorter_step(module):
    def step(ctx, call):
        call.out.u_new[:] = 7.0
        return stop("done", keep_step=True, dt_taken=0.25)

    k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
    run = k.integrate(t_end=1.0, dt0=1.0, u0=[1.0])
    assert (run.t, run.u[-1].tolist(), run.stopped) == ([0.0, 0.25], [7.0], "done")


def test_a_stop_keeps_the_present_state(module):
    def step(ctx, call):
        new = call.out.u_new  # looked at, and maybe begun
        if call.t > 0.15:
            return stop("steady")
        new[:] = call.state.u * 0.5
        return accept(dt_taken=call.dt, dt_next=call.dt)

    k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
    run = k.integrate(t_end=1.0, dt0=0.1, u0=[8.0])
    assert run.u[-1].tolist() == [2.0] and run.t[-1] == pytest.approx(0.2)


def test_a_stop_that_says_two_things(module):
    def both(ctx, call):
        return {"result": stop(), "u_new": np.ones(1)}

    def neither(ctx, call):
        return stop(keep_step=True)

    for step, words in ((both, "keep_step=True"), (neither, "none was given")):
        k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
        with pytest.raises(FemError, match=words) as e:
            k.integrate(t_end=1.0, dt0=0.1, u0=[1.0])
        assert e.value.code == codes.step.bad_status
    with pytest.raises(FemError, match="keep_step=True"):
        stop(dt_taken=0.1)


def test_an_output_that_was_never_written(module):
    def step(ctx, call):
        assert np.isnan(call.out.u_new).all()
        return accept(dt_taken=call.dt, dt_next=call.dt)

    k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
    with pytest.raises(FemError, match="never written") as e:
        k.integrate(t_end=1.0, dt0=0.1, u0=[1.0])
    assert e.value.code == codes.step.nonfinite


def test_constraints_leave_their_input_alone(module):
    def step(ctx, call):
        x = np.zeros(1)
        y = ctx.core.constraints.apply(x, call.t)
        seen.append((x[0], y[0]))
        ctx.core.constraints.apply(x, call.t, out=x)
        seen.append((x[0], y[0]))
        return stop()

    seen: list = []
    system = systems.scalar_decay()
    system.constraints[0] = 4.0
    more = SERVICES + '"core.constraints.apply" = "^1"\n'
    FakeKernel(integrator(module, step, more), system=system).integrate(1.0, 0.1, [1.0])
    assert seen == [(0.0, 4.0), (4.0, 4.0)]


def in_a_batch(module, f):
    """Runs ``f(ctx, b)`` inside a batch; gives what it returns, by its values then."""
    got = []

    def step(ctx, call):
        with ctx.batch() as b:
            r = f(ctx, b)
        got.append(np.array(r))
        ctx.core.vector.norm(np.ones(1))  # allowed again
        return stop()

    FakeKernel(integrator(module, step), system=systems.scalar_decay()).integrate(1.0, 0.1, [1.0])
    return got[0]


def test_a_service_beside_an_open_batch(module):
    with pytest.raises(RuntimeError, match=r"use b\.core\.vector\.norm"):
        in_a_batch(module, lambda ctx, b: ctx.core.vector.norm(np.ones(1)))
    with pytest.raises(RuntimeError, match="open already"):
        in_a_batch(module, lambda ctx, b: ctx.batch().__enter__())


def test_an_object_over_an_earlier_output(module):
    def chain(wrap):
        def f(ctx, b):
            a, r = np.zeros(4), np.zeros(4)
            b.core.vector.combine([(2.0, np.ones(4))], out=a)
            b.core.vector.combine([(1.0, wrap(a))], out=r)
            return r

        return f

    assert in_a_batch(module, chain(lambda a: a)).tolist() == [2.0] * 4
    assert in_a_batch(module, chain(lambda a: pxf.Vector(a, units="1"))).tolist() == [2.0] * 4
    for part in (lambda a: a[1:], lambda a: a[::2], lambda a: pxf.Vector(a[:2], units="1")):
        with pytest.raises(ValueError, match="part of an array"):
            in_a_batch(module, chain(part))


def test_whole_numbers_act_as_an_array(module):
    mod = module("bc")

    @mod.values
    def values(ctx, call):
        tags = call.inputs.tags
        assert np.asarray(tags).dtype.kind == "i" and len(tags) == 2 and tags[1] == 4
        return {"values": np.where(tags == 3, 1.0, 0.0)}

    r = FakeKernel(mod).call("values", points=np.zeros((2, 2)), tags=np.array([3, 4]), t=0.0)
    assert r["values"].values.tolist() == [1.0, 0.0]


def test_a_matrix_of_the_caller_stays(module):
    from scipy.sparse import csr_matrix

    a = csr_matrix((np.array([1.0, 2.0]), np.array([1, 0]), np.array([0, 2, 2])), shape=(2, 2))
    b = pxf.CsrMatrix.from_scipy(a)
    assert a.indices.tolist() == [1, 0] and b.indices.tolist() == [0, 1]
    assert b.data.tolist() == [2.0, 1.0]


def test_the_cache_says_whether_it_stored(module):
    def step(ctx, call):
        put = [ctx.core.cache.put("k", np.full(2, x)) for x in (1.0, 2.0)]
        seen.append((put, ctx.core.cache.get("k").values.tolist()))
        return stop()

    seen: list = []
    more = SERVICES + '"core.cache.put" = "^1"\n"core.cache.get" = "^1"\n'
    k = FakeKernel(integrator(module, step, more), system=systems.scalar_decay())
    k.integrate(1.0, 0.1, [1.0])
    assert seen == [([True, False], [1.0, 1.0])]


def test_a_t0_module_that_keeps_state(module, tmp_path, monkeypatch):
    from fem_sdk import t0

    pytest.importorskip("h5py")
    monkeypatch.setenv("FEM_STATE_DIR", str(tmp_path))
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "request.json").write_text('{"operation": "setup", "inputs": {}}')
    t0.write_object(tmp_path / "in" / "matrix.h5", "matrix", csr(A))
    mod = dense_solver(module)
    with pytest.raises(
        FemError, match=r'setup left ctx\.state\["a"\].*starts the program anew'
    ) as e:
        t0.answer(mod, tmp_path)
    assert "@mod.checkpoint" in e.value.hint
    mod.checkpoint(lambda ctx: {"a": ctx.state["a"]})
    t0.answer(mod, tmp_path)
    assert (tmp_path / "state.json").exists()


def test_history_rolls_back_with_a_rejected_step(module):
    def step(ctx, call):
        h = ctx.state.setdefault("h", None) or ctx.core.history.open("u")
        ctx.state["h"] = h
        ctx.core.history.append(h, call.inputs.state[0], t=call.t)
        if call.dt > 0.3:
            return reject(dt_next=0.25)
        s = ctx.core.history.combine(h, [1.0] * ctx.core.history.info(h).entries)
        return {"result": accept(dt_taken=call.dt, dt_next=call.dt), "state_new": [np.array(s)]}

    k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
    run = k.integrate(t_end=1.0, dt0=0.5, u0=[1.0])
    assert [u[0] for u in run.u] == [1, 1, 2, 4, 8]


def test_history_entries_with_names_count_from_the_newest(module):
    def step(ctx, call):
        h = ctx.core.history.open("s")
        u = call.inputs.state[0]
        ctx.core.history.append(
            h, values={"u": u, "v": 10 * u}, step=ctx.state.get("n", 0), t=call.t
        )
        ctx.state["n"] = ctx.state.get("n", 0) + 1
        if ctx.state["n"] == 3:
            r = ctx.core.history.read(h, 0, count=2, names=["v"])
            assert np.asarray(r).tolist() == [30.0]
            assert [(e["k"], e["step"], e["t"]) for e in r.entries] == [(0, 2, 2.0), (1, 1, 1.0)]
            assert np.asarray(r.entries[1]["values"]["v"]).tolist() == [20.0]
            assert ctx.core.history.combine(h, [1.0, 0.0, 5.0], name="u")[0] == 8.0
            assert ctx.core.history.times(h).times == [2.0, 1.0, 0.0]
            with pytest.raises(FemError):
                ctx.core.history.append(h, u)
        return {"result": accept(dt_taken=call.dt, dt_next=call.dt), "state_new": [np.array(u) + 1]}

    k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
    assert k.integrate(t_end=3.0, dt0=1.0, u0=[1.0]).u[-1].tolist() == [4.0]


def test_cancel(module):
    def step(ctx, call):
        k.cancel = True
        ctx.core.vector.norm(call.inputs.state[0])
        raise AssertionError("the call went on")

    k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
    with pytest.raises(Cancelled):
        k.integrate(t_end=1.0, dt0=0.5, u0=[1.0])


def test_a_retry_does_not_swallow_a_cancel_or_a_mistake(module):
    def step(ctx, call):
        try:
            ctx.core.vector.combine([(1.0, np.ones(3)), (1.0, call.state.u)])
        except NumericalError:
            return reject(call.dt / 2)

    k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
    with pytest.raises(FemError, match="different lengths"):
        k.integrate(1.0, 0.1, [1.0])

    def careless(ctx, call):
        try:
            ctx.core.vector.norm(call.state.u)
        except Exception:  # noqa: BLE001
            return reject(call.dt / 2)

    k = FakeKernel(integrator(module, careless), system=systems.scalar_decay())
    k.cancel = True
    with pytest.raises(Cancelled):
        k.call("step", state=[np.ones(1)], t=0.0, dt=0.1, t_end=1.0, t_next_output=1.0)


def test_wrong_messages_are_found(module):
    def step(ctx, call):
        return {"result": {"status": "fine"}, "state_new": [call.inputs.state[0]]}

    k = FakeKernel(integrator(module, step), system=systems.scalar_decay())
    with pytest.raises(ProtocolError, match="status"):
        k.integrate(t_end=1.0, dt0=0.5, u0=[1.0])


def test_checkpoint(module):
    mod = dense_solver(module)
    mod.checkpoint(lambda ctx: b"\x00\x01")
    got = []
    mod.restore(lambda ctx, data: got.append(data))
    session = FakeKernel(mod)._start()
    session.handle("restore", session.handle("checkpoint", {}))
    assert got == [b"\x00\x01"]


def test_a_formulation_writes_what_it_keeps_at_the_points(module):
    mod = module("formulation")

    @mod.local
    def local(ctx, call):
        b = call.inputs.block
        assert b.meta["out"] == "qp_state"
        return {"qp_state": {"n": b["qp_state/n"] + 1, "last": b["qp_state/last"] * 2}}

    units = {"x": "1", "detj": "1", "jinv": "1", "qp_state/n": "1", "qp_state/last": "Pa"}
    batch = pxf.CellBatch(
        {
            "cells": [4, 5],
            "x": np.zeros((2, 1, 2)),
            "weights": [0.5],
            "detj": np.ones((2, 1)),
            "jinv": np.ones((2, 1, 2, 2)),
            "qp_state/n": np.array([[3.0], [4.0]]),
            "qp_state/last": np.ones((2, 1, 3)),
        },
        {"cell_block": 1, "dim": 2, "gdim": 2, "out": "qp_state"},
        units,
    )
    n, last = FakeKernel(mod).call("local", block=batch).qp_state
    assert n.meta["name"] == "n" and n.meta["location"] == "qp"
    assert np.array_equal(n, [[4.0], [5.0]]) and n.units["values"] == "1"
    assert last.meta["name"] == "last" and last.units["values"] == "Pa"
    assert last.shape == (2, 1, 3) and np.all(np.asarray(last) == 2)


def test_local_matrices_and_vectors_can_be_bare_arrays(module):
    mod = module("formulation")

    @mod.local
    def local(ctx, call):
        return {"matrices": np.ones((2, 3, 3)), "vectors": np.zeros((2, 3))}

    batch = pxf.CellBatch(
        {
            "cells": [4, 5],
            "x": np.zeros((2, 1, 2)),
            "weights": [0.5],
            "detj": np.ones((2, 1)),
            "jinv": np.ones((2, 1, 2, 2)),
        },
        {"cell_block": 1, "dim": 2, "gdim": 2},
        "1",
    )
    out = FakeKernel(mod).call("local", block=batch)
    assert out.matrices.shape == (2, 3, 3) and out.vectors.shape == (2, 3)


@pytest.mark.parametrize("type_name", BY_TYPE)
def test_every_operation_can_be_registered(module, type_name):
    # B5: Module.check hid the operation check of a mesher.
    mod = module(type_name)
    for name in mod.interface.OPERATIONS:

        def fn(ctx, call):
            return {}

        assert getattr(mod, name)(fn) is fn
        assert mod.interface.handlers[name] is fn
