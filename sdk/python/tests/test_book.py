"""The Python in the guide (docs/book) does what the pages say: every block of a page runs, one
after the other in one namespace, with the asserts in them."""

import re
from pathlib import Path

import numpy as np
import pytest
from conftest import MANIFEST

from fem_sdk import Module, accept
from fem_sdk.testing import FakeKernel, systems

BOOK = Path(__file__).parents[3] / "docs/book/src"

#: The other pages with Python show parts of a module, or the templates, which have their own test.
PAGES = [
    "types/element.md",
    "types/formulation.md",
    "types/mesher.md",
    "types/time_integrator.md",
    "writing/objects.md",
    "writing/reference-cells.md",
]


def blocks(page: str, *, templates: bool = False) -> list[tuple[int, str]]:
    """The line and the text of every Python block, without the template of a module."""
    text = (BOOK / page).read_text(encoding="utf-8")
    found = [
        (text.count("\n", 0, m.start(1)) + 1, m[1])
        for m in re.finditer(r"^```python\n(.*?)^```", text, re.MULTILINE | re.DOTALL)
    ]
    return [(line, code) for line, code in found if templates or "from_manifest" not in code]


@pytest.mark.skipif(not BOOK.is_dir(), reason="the guide is not here")
@pytest.mark.parametrize("page", PAGES)
def test_the_blocks_run(page: str) -> None:
    space: dict[str, object] = {}
    found = blocks(page)
    assert found
    for line, code in found:
        # Empty lines before it, so that an error names the line of the page.
        exec(compile("\n" * (line - 1) + code, str(BOOK / page), "exec"), space)  # noqa: S102


def _steps() -> list[tuple[str, int, str]]:
    """Every block of the guide with a whole step."""
    pages = sorted(p.relative_to(BOOK).as_posix() for p in BOOK.rglob("*.md"))
    of = [(p, *b) for p in pages for b in blocks(p, templates=True)]
    return [b for b in of if "def step(ctx" in b[2]]


def test_the_steps_are_found() -> None:
    pages = [p for p, _, _ in _steps()]
    # Two parts of modules and the template on the page of the type.
    assert pages == ["types/time_integrator.md"] * 3 + ["writing/python.md"] * 2


@pytest.mark.parametrize(("page", "line", "code"), _steps())
def test_every_step_goes_to_the_right_answer(page: str, line: int, code: str, tmp_path) -> None:
    """With a boundary value that is not 0: copied steps solved for u itself, and lost it."""
    services = "".join(
        f'"core.{s}" = "^1"\n'
        for s in (
            "assemble.combination",
            "assemble.force",
            "constraints.apply",
            "linalg.solve",
            "nonlinear.solve",
            "vector.combine",
        )
    )
    manifest = tmp_path / "fem-module.toml"
    manifest.write_text(
        MANIFEST.format(type="time_integrator", more="[requires.services]\n" + services)
    )
    mod = Module.from_manifest(manifest)
    space: dict[str, object] = {"mod": mod, "accept": accept, "__file__": str(manifest)}
    exec(compile("\n" * (line - 1) + code, page, "exec"), space)  # noqa: S102
    mod = space["mod"]
    if "step" not in mod.interface.handlers:
        mod.step(space["step"])
    if "init" not in mod.interface.handlers:
        mod.init(lambda ctx, call: None)
    s = systems.heat_1d(5)
    n = s.size
    s.constraints = {0: 1.0, n - 1: lambda t: min(3.0, 30.0 * t)}
    run = FakeKernel(mod, system=s).integrate(4.0, 0.05, np.zeros(n))
    np.testing.assert_allclose(run.u[-1], np.linspace(1.0, 3.0, n), atol=1e-9)


def test_the_step_in_the_readme_of_cpp_is_the_tested_one() -> None:
    sdk = BOOK.parents[2] / "sdk/cpp"
    text = (sdk / "README.md").read_text(encoding="utf-8")
    [step] = [
        m
        for m in re.findall(r"^```cpp\n(.*?)^```", text, re.MULTILINE | re.DOTALL)
        if "ctx.batch(" in m
    ]
    tested = (sdk / "tests/modules/services/src/services.cpp").read_text(encoding="utf-8")
    assert "".join(step.split()) in "".join(tested.split())
