"""Modules of this SDK in runs of the real kernel: needs ``fem`` on the PATH and the
reference modules (FEM_BUILTIN_MODULES)."""

import importlib.util
import json
import os
import py_compile
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(shutil.which("fem") is None, reason="fem is not on the PATH")

HEAT = """schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "square"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 2 }
[fields.u]
space = { degree = 1 }
[equations]
weak_form = "dt(u)*v*dx + inner(grad(u), grad(v))*dx = 0"
[[bc]]
field = "u"
on = "left"
value = 0
[initial.u]
value = { expr = "x" }
[time]
end = 0.6
dt0 = 0.1
[time_integrator]
use = "lab.steps@^0.1"
[linalg.default]
use = "fem.ref.direct@^1"
[[postprocessor]]
use = "fem.ref.probe@^1"
params = { points = [[1.0, 1.0]] }
"""


class Project:
    def __init__(self, path: Path) -> None:
        self.path = path
        # One folder for all tests, or each would compile numpy again.
        self.env = {"PYTHONPYCACHEPREFIX": str(Path(tempfile.gettempdir()) / "fem-tests-pycache")}

    def fem(self, *args: str, ok: bool = True) -> str:
        command = ["fem", *args]
        env = {**os.environ, "HOME": str(self.path / "home"), **self.env}
        r = subprocess.run(
            command, cwd=self.path, env=env, capture_output=True, text=True, check=False
        )
        said = r.stdout + r.stderr
        assert (r.returncode == 0) == ok, said
        return said

    def module(self, type_name: str, name: str, at: str = "modules") -> Path:
        """The template of a type, as the package of a module; gives its source file."""
        (self.path / at).mkdir(exist_ok=True)
        self.fem("new", "--lang", "python", type_name, f"lab.{name}", "--out", f"{at}/lab.{name}")
        return self.path / at / f"lab.{name}" / f"lab_{name}" / "__init__.py"

    def run(self, problem: str, name: str, *more: str, ok: bool = True) -> str:
        (self.path / "p.toml").write_text(problem)
        return self.fem("run", "p.toml", "--dev", "--out", name, *more, ok=ok)

    def report(self, name: str) -> dict:
        return json.loads((self.path / "runs" / name / "report.json").read_text())

    def last(self, name: str) -> float:
        return self.report(name)["stats"]["scalars"][-1]["values"]["probe.u[0]"]


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project(tmp_path)


def edit(file: Path, old: str, new: str) -> None:
    text = file.read_text()
    assert old in text, f"no {old!r} in {file}"
    file.write_text(text.replace(old, new, 1))


#: The template's step, which also counts its steps in ctx.state.
STEP = "    t, u = call.t, call.state.u\n"
COUNTS = (
    STEP,
    """    ctx.state["n"] = ctx.state.get("n", 0) + 1
    ctx.state["seen"] = {"t": call.t, "u": call.state.u.copy(), "pair": (1, b"x")}
    ctx.log.info(f"step number {ctx.state['n']}")
"""
    + STEP,
)


def test_a_run_has_no_warning_about_the_sdk(project):
    # B11: "schema.newer_minor" in every run with a Python module.
    project.module("time_integrator", "steps")
    assert "schema.newer_minor" not in project.run(HEAT, "a")
    codes = {w["code"] for w in project.report("a")["warnings"]}
    assert "schema.newer_minor" not in codes


def test_the_force_has_the_sign_of_the_right_side(project):
    # B1: core.assemble.rhs gave -f, whatever its name said.
    source = project.module("time_integrator", "steps")
    edit(
        source,
        STEP,
        STEP + '    ctx.log.info(f"force {ctx.core.assemble.force(t=t, u=u).values.sum():.6f}")\n',
    )
    problem = HEAT.replace("*dx = 0", "*dx = 3*v*dx")
    problem = re.sub(r"\[\[bc\]\]\n(.*\n){3}", "", problem)
    edit(
        source,
        'the constraints.\n    Forget here what `step` kept in ctx.state from an earlier run.\n    """\n',
        'the constraints.\n    """\n    ctx.log.info("form " + call.inputs.system.meta["force"]["form"])\n',
    )
    said = project.run(problem, "a", "-v")
    assert "force 3.000000" in said and "form 3*v*dx" in said
    # A Neo-Hookean material, say, has its nonlinear part in it, with a minus.
    nonlinear = problem.replace("*dx = 3", "*dx + u^2*v*dx = 3")
    edit(
        source.parent.parent / "fem-module.toml",
        "nonlinear_force = false",
        "nonlinear_force = true",
    )
    x = 3 - 1 / 3  # u = x at the start
    # The step of the template itself is for linear problems: it asks for F without u.
    assert f"force {x:.6f}" in project.run(nonlinear, "n", "-v", ok=False)
    # The old name is gone, not an alias.
    manifest = source.parent.parent / "fem-module.toml"
    edit(manifest, '"core.assemble.force"', '"core.assemble.rhs"')
    assert "core.assemble.rhs" in project.run(problem, "b", ok=False)


def test_resume_names_the_state_that_is_lost(project):
    # B2: without checkpoint and restore the state is gone, and nobody said so.
    source = project.module("time_integrator", "steps")
    edit(source, *COUNTS)
    heat = HEAT + "[checkpoint]\nevery = 0.2\n"
    project.run(heat, "whole")
    said = project.run(heat, "again", "--resume", "whole")
    assert "warning[store.state_not_saved]" in said
    assert 'ctx.state["n"]' in said
    assert 'ctx.state["seen"]' in said

    # With them it is there again, arrays, tuples and bytes too.
    source.write_text(
        source.read_text()
        + """

@mod.checkpoint
def checkpoint(ctx):
    return dict(ctx.state)


@mod.restore
def restore(ctx, data):
    ctx.state.update(data)
    ctx.log.info(f"restored {ctx.state['n']} {type(data['seen']['u']).__name__} "
                 f"{data['seen']['pair']}")
"""
    )
    project.run(heat, "whole2")
    said = project.run(heat, "again2", "--resume", "whole2", "-v")
    assert "state_not_saved" not in said
    assert re.search(r"restored \d ndarray \(1, b'x'\)", said), said


def test_a_value_that_cannot_be_saved_is_named(project):
    source = project.module("time_integrator", "steps")
    source.write_text(
        source.read_text()
        + '\n\n@mod.checkpoint\ndef checkpoint(ctx):\n    return {"f": {"g": lambda: 0}}\n'
    )
    said = project.run(HEAT + "[checkpoint]\nevery = 0.2\n", "a")
    assert "warning[store.checkpoint]" in said
    assert "['f']['g']" in said and "of type function" in said


#: The step edits the file of the module, as somebody does who watches a run.
EDITS = (
    COUNTS[0],
    COUNTS[1]
    + """    if ctx.state["n"] == 3:
        file = __import__("pathlib").Path(__file__)
        text = file.read_text()
        file.write_text(CHANGE(text))
        __import__("time").sleep(1.0)
""",
)


def test_a_reload_keeps_the_state_and_is_silent(project):
    # B7: the state was lost, the params too, and a warning came every time.
    source = project.module("time_integrator", "steps")
    edit(source, *EDITS)
    edit(source, "mod = ", 'CHANGE = lambda text: text + "\\n# edited\\n"\nmod = ')
    said = project.run(HEAT, "a", "-v")
    assert project.report("a")["reloaded"], said
    assert set(re.findall(r"warning\[([\w.]+)\]", said)) == {"registry.unpinned"}, said
    assert re.findall(r"step number (\d)", said) == list("123456"), said


def test_a_reload_names_what_is_gone(project):
    source = project.module("time_integrator", "steps")
    edit(source, *EDITS)
    edit(
        source,
        '    if ctx.state["n"] == 3',
        '    ctx.state["f"] = lambda: 0\n    if ctx.state["n"] == 3',
    )
    edit(source, "mod = ", 'CHANGE = lambda text: text + "\\n# edited\\n"\nmod = ')
    said = project.run(HEAT, "a", "-v")
    assert "warning[host.reload_lost]" in said, said
    lost = next(line for line in said.splitlines() if "[host.reload_lost]" in line)
    assert 'ctx.state["f"]' in lost
    # Only that: the rest is there.
    assert 'ctx.state["n"]' not in lost
    assert re.findall(r"step number (\d)", said) == list("123456"), said


def test_files_that_tools_leave_are_no_change(project):
    source = project.module("time_integrator", "steps")
    edit(source, *COUNTS)
    edit(
        source,
        '    ctx.state["n"]',
        """    for folder in (".pytest_cache", ".mypy_cache", ".ruff_cache", "build", "x.egg-info"):
        at = __import__("pathlib").Path(__file__).parents[1] / folder
        at.mkdir(exist_ok=True)
        (at / f"f{call.t:.1f}.py").write_text("")
    __import__("time").sleep(0.3)
    ctx.state["n"]""",
    )
    project.run(HEAT, "a")
    assert not project.report("a")["reloaded"]


def material(project: Project, source: Path, line: str) -> str:
    """A problem in load steps with the template of a formulation, which also runs ``line``."""
    edit(source, "    b = call.inputs.block\n", f"    b = call.inputs.block\n{line}")
    problem = HEAT.replace(
        'weak_form = "dt(u)*v*dx + inner(grad(u), grad(v))*dx = 0"', 'use = "lab.rate@^0.1"'
    )
    # Load steps, without an integrator: they have a step length too.
    problem = re.sub(r"\[time_integrator\]\n.*\n", "", problem)
    problem = re.sub(r"\[initial.u\]\n.*\n", "", problem)
    return problem.replace("dt0 = 0.1", "dt0 = 0.2")


def test_a_reload_names_an_operation_that_is_gone(project):
    source = project.module("formulation", "rate")
    source.write_text(
        source.read_text()
        + "\n\n@mod.action\ndef action(ctx, call):\n    raise NotImplementedError\n"
    )
    problem = material(
        project,
        source,
        """    file = __import__("pathlib").Path(__file__)
    text = file.read_text()
    if b.meta["step"] == 1 and "@mod.act" + "ion" in text:
        file.write_text(text.replace("@mod.act" + "ion\\n", ""))
        __import__("time").sleep(1.0)
""",
    )
    said = project.run(problem, "a")
    assert "warning[host.reload_lost]" in said, said
    assert "without the operation action" in said


def test_a_material_sees_time_step_and_number(project):
    # B13: a rate needs dt, which a formulation was not told.
    source = project.module("formulation", "rate")
    problem = material(
        project,
        source,
        """    now = [b.meta[k] for k in ("time", "dt", "step")]
    if ctx.state.get("now") != now:
        ctx.state["now"] = now
        ctx.log.info("sees " + " ".join(f"{x:.3g}" for x in now))
""",
    )
    said = project.run(problem, "a", "-v")
    seen = [tuple(map(float, x)) for x in re.findall(r"sees (\S+) (\S+) (\S+)", said)]
    for want in ((0.2, 0.2, 0), (0.4, 0.2, 1), (0.6, 0.2, 2)):
        assert want in seen, said
    assert all(dt == 0.2 for _, dt, _ in seen), seen


def test_the_check_of_a_mesher_is_asked(project):
    # B5: @mod.check was the SDK's own method of that name, so it could not be used.
    source = project.module("mesher", "mesh")
    source.write_text(
        source.read_text()
        + """

@mod.check
def check(ctx, call):
    if call.params.cells == 3:
        return {"problems": [{"at": "params.cells", "message": "three is not possible"}]}
    return {"problems": []}
"""
    )
    edit(
        source.parents[1] / "fem-module.toml", "[capabilities]\n", "[capabilities]\nchecks = true\n"
    )
    problem = HEAT.replace("fem.ref.box_mesher@^1", "lab.mesh@^0.1")
    problem = problem.replace("lab.steps@^0.1", "fem.ref.bdf@^1")
    (project.path / "p.toml").write_text(problem)
    project.fem("check", "p.toml", "--dev")
    (project.path / "p.toml").write_text(problem.replace("cells = 2", "cells = 3"))
    assert "three is not possible" in project.fem("check", "p.toml", "--dev", ok=False)


def test_a_module_folder_goes_before_modules(project):
    # B15: --module-dir is "searched first", but modules/ won.
    project.module("time_integrator", "steps")
    other = project.module("time_integrator", "steps", at="work")
    edit(other, "    t, u =", '    ctx.log.info("the one in work")\n    t, u =')
    assert "the one in work" not in project.run(HEAT, "a", "-v")
    said = project.run(HEAT, "b", "--module-dir", "work", "-v")
    assert "the one in work" in said
    assert "registry.id_hidden" in said
    assert "modules/lab.steps" in said


def test_a_module_that_is_not_pinned_says_what_to_do(project):
    # B4: it named `fem conform`, which does not pin it.
    project.module("time_integrator", "steps")
    (project.path / "p.toml").write_text(HEAT)
    said = project.fem("run", "p.toml", ok=False)
    found = re.search(r"fem modules add (\S+?)`", said)
    assert found, said
    project.fem("modules", "add", found[1])
    project.fem("run", "p.toml", "--out", "a")
    assert np.isfinite(project.last("a"))


COUPLED = """schema = "fem.problem/1.0"
[units]
system = "nondimensional"
[geometry]
shape = "square"
[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 2, cell = "tri" }
[fields.a]
space = { degree = 1 }
[fields.b]
space = { degree = 1, quadrature = "lab.fine@^0.1" }
[coefficients]
g = { expr = "exp(3*x)/20" }
[equations.weak_form]
a = "a*v*dx + g*b*v*dx = v*dx"
b = "g*a*v*dx + 3*b*v*dx = v*dx"
[linalg.default]
use = "fem.ref.direct@^1"
"""

FINE = """import numpy as np
from fem_sdk import Module, pxf

mod = Module.from_manifest(__file__)


@mod.rule
def rule(ctx, call):
    x, w = np.polynomial.legendre.leggauss(call.degree // 2 + 8)
    x, w = (x + 1) / 2, w / 2
    if call.cell_type == "line":
        p = x[:, None]
    else:
        p = np.array([(a * (1 - b), b) for a in x for b in x])
        w = np.array([a * b * (1 - y) for a in w for b, y in zip(w, x)])
    meta = {"cell_type": call.cell_type, "degree": call.degree}
    return {"rule": pxf.QuadratureRule({"points": p, "weights": w}, meta)}
"""


def fine_rule(project: Project) -> Path:
    """A quadrature module with more points than the kernel asks for."""
    source = project.module("quadrature", "fine")
    source.write_text(FINE)
    manifest = source.parents[1] / "fem-module.toml"
    text = re.sub(r"cell_types = .*", 'cell_types = ["tri", "line"]', manifest.read_text())
    manifest.write_text(re.sub(r"max_degree = .*", "max_degree = 20", text))
    return source


def test_coupled_fields_share_the_finer_rule(project: Project) -> None:
    """A symmetric problem keeps a symmetric matrix when one field has its own rule."""
    fine_rule(project)
    said = project.run(COUPLED, "both")
    assert "sparse Cholesky" in said, said


def test_a_bubble_raises_the_quadrature_degree(project: Project) -> None:
    """An element says the degree of its highest polynomial when that is above its order."""
    source = project.module("element", "bubble")
    seen = project.path / "degrees"
    note = f"    open({str(seen)!r}, 'a').write(f'{{call.degree}} ')\n"
    edit(fine_rule(project), "def rule(ctx, call):\n", f"def rule(ctx, call):\n{note}")
    problem = COUPLED[: COUPLED.index("[fields.b]")] + COUPLED[COUPLED.index("[linalg") :]
    own = 'degree = 1, element = "lab.bubble@^0.1", quadrature = "lab.fine@^0.1"'
    problem = problem.replace("degree = 1", own)
    problem += "[equations]\nweak_form = 'u*v*dx = v*dx'\n"
    problem = problem.replace("fields.a", "fields.u")
    project.run(problem, "plain")
    assert max(map(int, seen.read_text().split())) == 2
    seen.unlink()
    edit(source, '"order": call.order,', '"order": call.order,\n            "highest_degree": 3,')
    project.run(problem, "bubble")
    assert max(map(int, seen.read_text().split())) == 6


#: The answer of the template's step.
ANSWER = "    return accept(dt_taken=dt, dt_next=call.dt)\n"


def answers(project: Project, line: str) -> Path:
    source = project.module("time_integrator", "steps")
    edit(source, ANSWER, line)
    return source


@pytest.mark.parametrize(
    ("line", "words"),
    [
        # Without dt_taken the run counted the whole of call.dt.
        ('Raw(status="accepted", dt_next=dt)', "dt_taken is missing"),
        ('Raw(status="accepted", dt_taken=dt)', "dt_next is missing"),
        ('Raw(status="accepted", dt_taken=-dt, dt_next=dt)', "dt_taken = -0.1"),
        ('Raw(status="accepted", dt_taken=2 * dt, dt_next=dt)', "at most dt = 0.1"),
        ("accept(dt_taken=0.0, dt_next=dt)", "dt_taken = 0.0: give a size above zero"),
        ('accept(dt_taken=dt, dt_next=float("nan"))', "dt_next = nan: give a size above zero"),
        ("accept(dt)", "accept() takes 0 positional arguments"),
    ],
)
def test_the_sizes_of_a_step_are_checked(project, line, words):
    source = answers(project, f"    return {line}\n")
    source.write_text("from fem_sdk.msg._base import StepResult as Raw\n" + source.read_text())
    assert words in project.run(HEAT, "a", ok=False)


def test_a_stop_leaves_the_state_there(project):
    # The run ended without an output of the state it had stopped at.
    answers(project, "    if t > 0.25:\n        return stop('steady', keep_step=True)\n" + ANSWER)
    source = project.path / "modules/lab.steps/lab_steps/__init__.py"
    edit(source, "import Module, accept", "import Module, accept, stop")
    said = project.run(HEAT + "[output]\ntimes = { every = 0.2 }\n", "a")
    assert "stopped by lab.steps at t = 0.4 of 0.6: steady" in said
    assert "stopped by lab.steps at t = 0.4 of 0.6" in project.fem("report", "runs/a")
    outputs = json.loads((project.path / "runs/a/run.json").read_text())["outputs"]
    assert [o["step"] for o in outputs] == [0, 2, 4]
    assert [o["t"] for o in outputs] == pytest.approx([0, 0.2, 0.4])
    # Without keep_step the run ends at the state that the step began with.
    edit(source, ", keep_step=True", "")
    assert "stopped by lab.steps at t = 0.3 of 0.6: steady" in project.run(HEAT, "b")


def test_an_output_that_was_never_filled_ends_the_run(project):
    # The zeros of new memory went into the solution (review 03-2).
    source = project.module("time_integrator", "steps")
    edit(source, ", out=call.out.u_new)", ")\n        assert np.isnan(call.out.u_new).all()")
    source.write_text("import numpy as np\n" + source.read_text())
    said = project.run(HEAT, "a", ok=False)
    assert "every entry of state_new" in said and "was it never filled?" in said, said


def test_a_vector_with_its_constraints_is_a_new_one(project):
    # Review 03-3: it changed its argument as well, here an input of the step.
    source = project.module("time_integrator", "steps")
    edit(
        source,
        "    x = ctx.core.constraints.apply(u, t + dt)\n",
        "    w = ctx.alloc(len(u))\n    w[:] = 2 * u\n"
        "    before = w.copy()\n    x = ctx.core.constraints.apply(w, t + dt)\n"
        "    assert (w == before).all() and (x.values != before).any()\n"
        "    ctx.core.constraints.apply(w, t + dt, out=w)\n"
        "    assert (w == x.values).all()\n    x = ctx.core.constraints.apply(u, t + dt)\n",
    )
    problem = HEAT.replace("value = 0\n", "value = 1\n", 1)
    project.run(problem.replace('expr = "x"', 'expr = "1 - x"'), "a")


def test_the_cache_of_a_module_follows_its_code(project):
    # Review 05-9: an entry of the old code came back after a change.
    source = project.module("time_integrator", "steps")
    manifest = source.parent.parent / "fem-module.toml"
    edit(
        manifest,
        "[requires.services]\n",
        '[requires.services]\n"core.cache.get" = "^1"\n"core.cache.put" = "^1"\n',
    )
    look = """    if t == 0:
        found = ctx.core.cache.get("k") is not None
        stored = [ctx.core.cache.put("k", u) for _ in range(2)]
        ctx.log.info(f"found {found}, stored {stored}")
"""
    edit(source, STEP, STEP + look)
    assert "found False, stored [True, False]" in project.run(HEAT, "a", "-v")
    assert "found True, stored [False, False]" in project.run(HEAT, "b", "-v")
    source.write_text(source.read_text() + "\n# changed\n")
    assert "found False, stored [True, False]" in project.run(HEAT, "c", "-v")


NEWTON = """    dt = min(call.dt, call.t_next_output - t)
    core = ctx.core
    b = core.assemble.combination([(-1 / dt, "M")], mode="action", x=u)
    new = core.nonlinear.solve(
        core.constraints.apply(u, t + dt), t + dt, terms=[(1 / dt, "M"), (1.0, "K")], b=b,
        out=call.out.u_new, MORE
    )
    if not new.info["converged"]:
        return reject(0.5 * dt, reason="no solution")
    return accept(dt_taken=dt, dt_next=call.dt)
"""


def test_a_solve_that_does_not_converge(project):
    # It returned the last iterate, and a module that did not look went on with it.
    source = project.module("time_integrator", "steps")
    manifest = source.parent.parent / "fem-module.toml"
    edit(manifest, "nonlinear_force = false", "nonlinear_force = true")
    edit(manifest, "[requires.services]\n", '[requires.services]\n"core.nonlinear.solve" = "^1"\n')
    text = source.read_text()
    text = text[: text.index("    dt = min(call.dt")].replace("accept\n", "accept, reject\n", 1)
    problem = HEAT.replace("*dx = 0", "*dx + 50*u^3*v*dx = 0")
    source.write_text(text + NEWTON.replace("MORE", "max_iterations=1"))
    said = project.run(problem, "a", ok=False)
    assert "nonlinear.not_converged" in said and "allow_failure = true" in said
    source.write_text(text + NEWTON.replace("MORE", "max_iterations=1, allow_failure=True"))
    assert "step.rejected_too_often" in project.run(problem, "b", ok=False)
    source.write_text(text + NEWTON.replace("MORE", ""))
    project.run(problem, "c")


def test_a_service_without_its_time(project):
    # The force of t = 0 was the answer.
    source = project.module("time_integrator", "steps")
    edit(source, "assemble.force(t + dt)", "assemble.force()")
    said = project.run(HEAT, "a", ok=False)
    assert "core.assemble.force needs a time" in said and "give t" in said


def test_states_of_an_integrator_are_the_kernels(project):
    source = project.module("time_integrator", "steps")
    manifest = source.parent.parent / "fem-module.toml"
    edit(manifest, "[requires.services]\n", '[requires.services]\n"core.output.emit" = "^1"\n')
    edit(source, STEP, STEP + "    ctx.core.output.emit(t + 7.0, u)\n")
    assert "replaces the solve" in project.run(HEAT, "a", ok=False)


EXAMPLES = Path(__file__).parents[1] / "examples"


def conform(project: Project, example: str, only: str, *edits: tuple[str, str]) -> str:
    """What one strict test says of an example of this SDK, which fails it after ``edits``."""
    folder = project.path / example
    shutil.copytree(EXAMPLES / example, folder)
    args = ("conform", str(folder), "--level", "strict", "--only", only)
    project.fem(*args)
    for old, new in edits:
        edit(folder / example / "__init__.py", old, new)
    return project.fem(*args, ok=False)


FORCE = "parts.append((1.0, b.core.assemble.force(t1)))"


@pytest.mark.parametrize(
    ("only", "old", "new"),
    [
        ("010", FORCE, FORCE.replace("1.0", "-1.0", 1)),
        ("010", FORCE, FORCE.replace("1.0", "0.0", 1)),
        ("010", 'for atom in meta["atoms"]]', 'for atom in meta["atoms"] if atom["order"] != 1]'),
        ("011", "constraints.apply(u, t1)", "constraints.apply(u, t)"),
    ],
    ids=["flipped force", "no force", "no damping", "old boundary"],
)
def test_an_integrator_that_is_wrong_fails(project, only, old, new):
    said = conform(project, "newmark", f"conform.time_integrator.{only}", (old, new))
    assert "conformance." in said


def test_a_load_that_grows_in_time_fails(project):
    # At t = 0 it is not there (review 09, item 8).
    line = 'return {"vectors": np.einsum("cq,cqsi,cqs->ci", w, B, sigma)}'
    wrong = line.replace("sigma)}", 'sigma) + 1e6 * b.meta["time"]}')
    said = conform(project, "standard_solid", "conform.formulation.003", (line, wrong))
    assert "t = 0.37" in said


MODES = """

@mod.eigen
def eigen(ctx, call):
    from scipy.linalg import eigh

    n = call.nev
    values, x = eigh(call.inputs.a.to_scipy().toarray(), call.inputs.b.to_scipy().toarray())
    values, x = values[:n].astype(complex), x[:, :n].astype(complex)
    done = n
    HERE
    result = pxf.EigenResult(
        {"values": values, "vectors": x}, {"nev": n, "converged": done}, "1"
    )
    return {"result": result, "report": {"converged": done == n, "iterations": 1}}
"""


@pytest.mark.parametrize(
    ("line", "strict", "words"),
    [
        ("pass", True, None),
        ("done = 1", False, "linalg.eigen_not_converged"),
        ("x[3, 1] = np.nan", False, "not a finite number"),
        ("values[2] *= 1.01", False, None),
        ("values[2] *= 1.01", True, "mode 3 of linalg.eigen"),
    ],
)
def test_the_modes_of_a_solver_are_checked(project, line, strict, words):
    # The kernel never looked (review 09, item 3).
    pytest.importorskip("scipy")
    source = project.module("linalg", "modes")
    source.write_text(
        source.read_text() + "\nfrom fem_sdk import pxf\n" + MODES.replace("HERE", line)
    )
    manifest = source.parents[1] / "fem-module.toml"
    edit(manifest, 'ops = ["solve"]', 'eigen_which = ["smallest"]\nops = ["solve", "eigen"]')
    head = HEAT[: HEAT.index("[equations]")]
    problem = (
        head
        + """[eigen]
a = "inner(grad(u), grad(v))*dx"
b = "u*v*dx"
nev = 3
[[bc]]
field = "u"
on = "left"
value = 0
[linalg.default]
use = "fem.ref.direct@^1"
[linalg.eigen]
use = "lab.modes@^0.1"
"""
    )
    more = ("--validate", "strict") if strict else ()
    said = project.run(problem, "modes", *more, ok=words is None)
    assert words is None or words in said, said


def test_a_changed_cache_does_not_run(project):
    # Review 12-8: a compiled file in __pycache__, which the hash leaves out, ran in
    # place of the pinned source.
    source = project.module("time_integrator", "steps")
    edit(source, STEP, STEP + '    ctx.log.info("from the source")\n')
    text = source.read_text()
    source.write_text(text.replace("from the source", "from the cache!"))
    py_compile.compile(
        str(source),
        cfile=importlib.util.cache_from_source(str(source)),
        invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
    )
    source.write_text(text)
    del project.env["PYTHONPYCACHEPREFIX"]
    said = project.run(HEAT, "a", "-v")
    assert "from the source" in said and "from the cache" not in said
    assert (project.path / "home/.fem/pycache").is_dir()


#: The step keeps something of the call without a copy.
KEEPS = "    return accept(dt_taken=dt, dt_next=call.dt)"


def test_an_array_kept_after_the_call_does_not_crash(project):
    # Review 03-1: signal 11, because the memory was unmapped under the array.
    source = project.module("time_integrator", "steps")
    edit(source, STEP, "    seen = float(sum(a.sum() for a in ctx.state.values()))\n" + STEP)
    edit(
        source,
        KEEPS,
        '    ctx.state["u"] = u\n    ctx.state["f"] = ctx.core.assemble.force(t).values\n'
        '    ctx.log.info(f"seen {seen}")\n' + KEEPS,
    )
    said = project.run(HEAT, "a", "-v")
    assert said.count("seen ") == 6, said
    for kept in ("input state/values", "the result of core.assemble.force"):
        assert f"{kept} is still used after the call" in said, said


def test_an_output_cannot_be_written_later(project):
    # Review 12-1: the module went on writing, and the results changed with "run ok".
    source = project.module("time_integrator", "steps")
    edit(source, STEP, '    if "old" in ctx.state:\n        ctx.state["old"][-1] = 7.0\n' + STEP)
    edit(source, KEEPS, '    ctx.state["old"] = call.out.u_new\n' + KEEPS)
    assert "assignment destination is read-only" in project.run(HEAT, "a", ok=False)


def test_a_late_write_through_an_old_view_names_its_line(project):
    # numpy takes a view made before the return for writable; the memory is not.
    source = project.module("time_integrator", "steps")
    edit(source, STEP, '    if "old" in ctx.state:\n        ctx.state["old"][-1] = 7.0\n' + STEP)
    edit(source, KEEPS, '    ctx.state["old"] = call.out.u_new[1:]\n' + KEEPS)
    line = 1 + source.read_text().splitlines().index('        ctx.state["old"][-1] = 7.0')
    said = project.run(HEAT, "a", ok=False)
    assert "transport.closed" in said and "signal" in said, said
    assert f'__init__.py", line {line} in step' in said, said


def test_an_output_that_changes_later_ends_the_run(project):
    # Memory that nothing protects, as in a module without an SDK. The mesher has no next
    # call, so the end of the run finds it. The mesh stays 2D and valid, so that the
    # run takes its full course and the thread has time to write.
    source = project.module("mesher", "grid")
    edit(
        source,
        "    points = np.column_stack([x0 + x.ravel(), y0 + y.ravel()])\n",
        """    points = ctx.alloc((len(x.ravel()), 3), units=unit)
    points[:, 0], points[:, 1] = x0 + x.ravel(), y0 + y.ravel()
    x = points[:, 0]

    def late():
        while True:
            __import__("time").sleep(0.001)
            x[0] += 1e-12

    __import__("threading").Thread(target=late, daemon=True).start()
""",
    )
    text = "from fem_sdk.shm import Segment\n\nSegment.protect = lambda self: None\n"
    source.write_text(source.read_text() + text)
    edit(source, 'return {"mesh": mesh}', 'mesh.meta["gdim"] = 2\n    return {"mesh": mesh}')
    problem = HEAT.replace("fem.ref.box_mesher@^1", "lab.grid@^0.1")
    problem = problem.replace("lab.steps@^0.1", "fem.ref.bdf@^1")
    said = project.run(problem, "a", ok=False)
    assert "host.output_modified" in said, said
    assert "changed the output mesh of generate after it had returned it" in said, said
    assert "plan_failed" not in said, said
