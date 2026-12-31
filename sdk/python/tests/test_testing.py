"""What `fem_sdk.testing` gives the author of a module: meshes, modules by folder,
the services that assemble, and the replay of kept calls."""

import json
from pathlib import Path

import numpy as np
import pytest

from fem_sdk import FemError, accept, codes, pxf
from fem_sdk.testing import FakeKernel, System, fixtures, systems

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.mark.parametrize("name", fixtures.names())
def test_meshes(name):
    m = fixtures.mesh(name)
    pxf.check(m)
    if name == "square_polygon":
        with pytest.raises(ValueError, match="no cells with a reference shape"):
            fixtures.cell_batch(name)
        return
    size = 0.0
    for block in range(len(m.meta["cell_blocks"])):
        for order in (1, 2):
            c = lambda x: 1 + 2 * x[:, 0]
            b = fixtures.cell_batch(name, order, block=block, coefficients={"c": c})
            pxf.check(b)
            basis = b["basis/u/values"]
            np.testing.assert_allclose(basis.sum(axis=1), 1.0)
        size += float((b["detj"] @ b["weights"]).sum())
        if m.meta["cell_blocks"][block].get("order") == 1:
            np.testing.assert_allclose(b["coefficients/c/values"], 1 + 2 * b["x"][..., 0])
        if m.meta["dim"] == m.meta["gdim"]:
            slope = np.zeros(m.meta["gdim"])
            slope[0] = 2.0
            np.testing.assert_allclose(b["coefficients/c/grads"][..., 0, :] - slope, 0, atol=1e-10)
    expected = {"annulus_p2": 0.75 * np.pi, "shell_quad": np.pi / 2, "wire_line": 6.3622651}
    assert size == pytest.approx(expected.get(name, 1.0), rel=2e-2)


def test_a_batch_has_the_shapes_of_the_kernel():
    # B12: one number has no axis of its own, and the kernel says which term it wants.
    n = fixtures.cell_batch("square_quad")["x"].shape[:2]
    b = fixtures.cell_batch(
        "square_quad",
        coefficients={"k": 2.0, "f": lambda x: np.stack([x[:, 0]] * 3, axis=1)},
        state={"a": 1.0, "s": np.ones((*n, 1)), "m": np.ones((*n, 6))},
        out="vector",
        term="dt",
        time=0.4,
        dt=0.1,
        step=3,
    )
    assert b["coefficients/k/values"].shape == n
    assert b["coefficients/k/grads"].shape == (*n, 2)
    assert b["coefficients/f/values"].shape == (*n, 3)
    assert b["coefficients/f/grads"].shape[:3] == (*n, 3)
    assert b["qp_state/a"].shape == b["qp_state/s"].shape == n
    assert b["qp_state/m"].shape == (*n, 6)
    assert [b.meta[k] for k in ("out", "term", "time", "dt", "step")] == [
        "vector",
        "dt",
        0.4,
        0.1,
        3,
    ]
    alone = fixtures.cell_batch("square_quad").meta
    assert alone["term"] == "rest" and "dt" not in alone and "step" not in alone


def test_a_formulation_on_a_mesh(module):
    mod = module("formulation")

    @mod.local
    def local(ctx, call):
        b = call.inputs.block
        g = np.einsum("qlr,cqrg->cqlg", b["basis/u/derivs"], b["jinv"])
        w = b["weights"] * b["detj"] * b["coefficients/k/values"]
        return {"matrices": np.einsum("cq,cqig,cqjg->cij", w, g, g)}

    k = FakeKernel(mod)
    block = fixtures.cell_batch("square_quad", 2, coefficients={"k": 3.0})
    a = k.call("local", block=block).matrices.arrays["values"]
    assert a.shape == (9, 9, 9)
    np.testing.assert_allclose(a.sum(axis=2), 0, atol=1e-12)
    # x solves the equation: its energy is the area times k.
    b = fixtures.cell_batch("square_quad", 1, coefficients={"k": 3.0})
    a = k.call("local", block=b).matrices.arrays["values"]
    m = fixtures.mesh("square_quad")
    x = m.arrays["points"][m.arrays["blocks/0/connectivity"], 0]
    assert np.einsum("ci,cij,cj->", x, a, x) == pytest.approx(3.0)


SERVICES = """
[requires.services]
"core.assemble.force" = "^1"
"core.assemble.jacobian" = "^1"
"core.assemble.term" = "^1"
"core.constraints.apply" = "^1"
"core.constraints.values" = "^1"
"core.form.eval" = "^1"
"core.nonlinear.solve" = "^1"
"core.output.emit" = "^1"
"""


def stepper(module, step):
    mod = module("time_integrator", SERVICES)
    mod.step(step)
    mod.init(lambda ctx, call: None)
    return mod


def ask(module, f, system):
    """What ``f(ctx)`` gives inside a call."""
    got = []

    def step(ctx, call):
        got.append(f(ctx))
        return {
            "state_new": [np.array(call.state.u)],
            "result": accept(dt_taken=call.dt, dt_next=call.dt),
        }

    k = FakeKernel(stepper(module, step), system=system)
    k.call("step", state=[np.zeros(system.size)], t=0.0, dt=1.0, t_next_output=1.0, t_end=1.0)
    return got[0]


def test_terms(module):
    s = System({0: np.eye(2)}, constraints={0: 1.0})
    s.terms = {"k*u*v*dx": lambda k: np.diag(k), "f*v*dx": [5.0, 6.0]}

    def f(ctx):
        k = np.array([2.0, 3.0])
        a = ctx.core.assemble.term("k * u*v * dx", coefficients={"k": k})
        return np.array(a.to_dense()), np.array(ctx.core.assemble.term("f*v*dx", out="vector"))

    a, b = ask(module, f, s)
    np.testing.assert_array_equal(a, [[1, 0], [0, 3]])
    np.testing.assert_array_equal(b, [0, 6])
    for term, out in [("u*dx", None), ("f*v*dx", None)]:
        with pytest.raises(FemError):
            ask(module, lambda ctx, t=term, o=out: ctx.core.assemble.term(t, out=o), s)


@pytest.mark.parametrize(
    ("expr", "value"),
    [
        ("-2^2", -4),
        ("2^3^2", 512),
        ("2^-1", 0.5),
        ("1 - 2 - 3*4/2", -7),
        ("max(1, 2) + ifelse(-1, 5, 7)", 9),
        ("atan2(1, 1)*4 - pi", 0),
        (".5e1 + sqrt(4)", 7),
        ("c*a", 12),
        ("d", 2.0),
    ],
)
def test_expressions(module, expr, value):
    s = System({0: [[1.0]]}, coefficients={"c": 4.0, "d": "2*t"})
    v = ask(module, lambda ctx: ctx.core.form.eval(expr, [3.0], of="a", t=1.0), s)
    assert v == pytest.approx([value])


@pytest.mark.parametrize("expr", ["x", "t", "d", "sin(1", "q", "min(1)", "1 1", ""])
def test_wrong_expressions(module, expr):
    s = System({0: [[1.0]]}, coefficients={"d": "2*t"})
    with pytest.raises(FemError):
        ask(module, lambda ctx: ctx.core.form.eval(expr), s)


def test_newton(module):
    # 2 u + u^3 = 3 and a fixed value.
    s = System(
        {0: np.diag([2.0, 1.0])},
        rhs=lambda t, u: np.array([u[0] ** 3 - 3, 0.0]),
        jacobian=lambda t, u: np.diag([3 * u[0] ** 2, 0.0]),
        constraints={1: 7.0},
    )
    for given in ({}, {"line_search": True}, {"jacobian_every": 3}):
        g = {"max_iterations": 60, **given}
        u = ask(module, lambda ctx, g=g: ctx.core.nonlinear.solve(np.array([4.0, 0.0]), **g), s)
        assert u.info["converged"], given
        assert np.array(u) == pytest.approx([1, 7])
    start = np.array([4.0, 0.0])
    with pytest.raises(FemError, match="did not converge in 2 iterations") as e:
        ask(module, lambda ctx: ctx.core.nonlinear.solve(start, max_iterations=2), s)
    assert e.value.code == codes.nonlinear.not_converged
    more = {"max_iterations": 2, "allow_failure": True}
    u = ask(module, lambda ctx: ctx.core.nonlinear.solve(start, **more), s)
    assert (u.info["converged"], u.info["iterations"]) == (False, 2)


def test_an_implicit_step_with_the_kernels_newton(module):
    def step(ctx, call):
        assert str(call.quantity("dt")).endswith(" s") and call.time_unit == "s"
        with pytest.raises(AttributeError, match="has no time 'u'"):
            call.quantity("u")
        old = np.array(call.state.u)
        u = ctx.core.nonlinear.solve(
            old, call.t + call.dt, terms=[(1 / call.dt, "M"), (1.0, "K")], b=-old / call.dt
        )
        return {"state_new": [np.array(u)], "result": accept(dt_taken=call.dt, dt_next=call.dt)}

    k = FakeKernel(stepper(module, step), system=systems.scalar_decay(1.0))
    k.system.time_units = "s"
    assert k.integrate(1.0, 0.1, [1.0]).u[-1] == pytest.approx([1.1**-10])
    with pytest.raises(FemError, match="needs terms and b"):
        ask(module, lambda ctx: ctx.core.nonlinear.solve(np.ones(1)), k.system)


def test_a_module_by_its_folder():
    pytest.importorskip("scipy")
    k = FakeKernel(EXAMPLES / "scipy_direct")
    k.call("setup", matrix=pxf.CsrMatrix.build([0, 1], [0], [2.0], (1, 1)))
    assert k.call("solve", rhs=np.array([4.0])).solution == pytest.approx([2])
    with pytest.raises(FemError, match="no fem-module.toml"):
        FakeKernel(EXAMPLES)


def test_two_folders_with_the_same_package(tmp_path, module):
    for name in ("one", "two"):
        module("linalg")  # writes the manifest
        root = tmp_path / name
        (root / "pkg_twin").mkdir(parents=True)
        text = (tmp_path / "fem-module.toml").read_text().replace("nothing", "pkg_twin")
        (root / "fem-module.toml").write_text(text.replace("test.linalg", f"test.{name}"))
        (root / "pkg_twin/__init__.py").write_text(
            "from fem_sdk import Module\nmod = Module.from_manifest(__file__)\n"
            "@mod.setup\ndef setup(ctx, call): pass\n@mod.solve\ndef solve(ctx, call): pass\n"
        )
        assert FakeKernel(str(root)).module.id == f"test.{name}"


def test_replay(module, tmp_path):
    pytest.importorskip("h5py")
    from fem_sdk.t0 import write_object

    def keep(name, call, inputs=(), outputs=()):
        folder = tmp_path / "kept" / name
        for side, objects in (("inputs", inputs), ("outputs", outputs)):
            (folder / side).mkdir(parents=True)
            for port, o in objects:
                write_object(folder / side / f"{port}.h5", port, o)
        (folder / "call.json").write_text(json.dumps({"seconds": 0.0, "outputs": {}, **call}))
        return folder

    def one(*x):
        return pxf.Vector(np.array(x), units="1")

    keep("000_initialize", {"method": "initialize", "params": {}, "result": {}})
    keep("001_configure", {"method": "configure", "params": {"tol": 0.5}, "result": {}})
    params = {"t": 0.0, "dt": 1.0, "t_next_output": 1.0, "t_end": 1.0}
    step = {"method": "run", "operation": "step", "params": params}
    two = [("state", one(1.0)), ("state_1_", one(2.0))]
    result = {"result": {"status": "accepted"}}
    keep("002_step", {**step, "result": result}, two, [("state_new", one(9.0))])
    last = keep("003_step", {**step, "result": {"error": {"code": "x.y"}}}, two)

    def step_(ctx, call):
        ctx.state["n"] = ctx.state.get("n", 0) + 1
        if ctx.state["n"] == 2:
            raise ValueError("as before")
        new = [np.array(v) for v in call.inputs.state]
        return {"state_new": new, "result": accept(dt_taken=call.dt, dt_next=call.dt)}

    mod = stepper(module, step_)
    k = FakeKernel(mod, system=systems.harmonic_oscillator())
    start, conf, good, bad = k.replay(last.parent)
    assert (start.name, conf.name, k.params) == ("initialize", "configure", {"tol": 0.5})
    assert [list(x) for x in good.result.state_new] == [[1.0], [2.0]]
    assert list(good.kept.state_new[0]) == [9.0]
    assert good.kept.result == {"status": "accepted"}
    assert good.result.result == {"status": "accepted", "dt_taken": 1.0, "dt_next": 1.0}
    assert isinstance(bad.error, ValueError)
    assert (bad.result, bad.kept, bad.kept_error) == (None, None, {"code": "x.y"})
    (only,) = FakeKernel(mod).replay(last)
    assert isinstance(only.error, ValueError)
    with pytest.raises(FileNotFoundError):
        k.replay(tmp_path)


def test_a_time_that_is_left_out(module):
    """It has no default when time runs: 0 would give a wrong answer without a word."""
    s, u = systems.scalar_decay(), np.ones(1)
    for name, f in {
        "assemble.force": lambda c: c.assemble.force(),
        "assemble.jacobian": lambda c: c.assemble.jacobian(u),
        "constraints.apply": lambda c: c.constraints.apply(u),
        "constraints.values": lambda c: c.constraints.values(),
        "nonlinear.solve": lambda c: c.nonlinear.solve(u, terms=[(1.0, "K")]),
    }.items():
        with pytest.raises(FemError, match=f"core.{name} needs a time .* give t"):
            ask(module, lambda ctx, f=f: f(ctx.core), s)
    ask(module, lambda ctx: ctx.core.constraints.apply(u, homogeneous=True), s)
    ask(module, lambda ctx: ctx.core.assemble.force(), System({0: [[1.0]]}))


def test_an_integrator_emits_nothing(module):
    with pytest.raises(FemError, match="replaces the solve"):
        ask(module, lambda ctx: ctx.core.output.emit(1.0, np.ones(1)), systems.scalar_decay())
