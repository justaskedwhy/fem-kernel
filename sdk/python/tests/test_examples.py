"""The problem files of the examples of this SDK, and what the guide reads from a run, with the
real kernel: needs ``fem`` on the PATH and the reference modules (FEM_BUILTIN_MODULES)."""

import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(shutil.which("fem") is None, reason="fem is not on the PATH")

ROOT = Path(__file__).parents[3]
EXAMPLES = ROOT / "sdk/python/examples"
PROBLEMS = sorted(p.relative_to(EXAMPLES).as_posix() for p in EXAMPLES.glob("*/*.toml"))
PROBLEMS = [p for p in PROBLEMS if not p.endswith(("/fem-module.toml", "/pyproject.toml"))]


def fem_run(problem: Path, project: Path, *more: str) -> str:
    command = ["fem", "run", str(problem), "--project", str(project), "--out", "first", *more]
    r = subprocess.run(command, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout + r.stderr


@pytest.mark.parametrize("problem", PROBLEMS)
def test_the_known_answer(problem: str, tmp_path: Path) -> None:
    said = fem_run(EXAMPLES / problem, tmp_path, "--dev", "--module-dir", str(EXAMPLES))
    assert "expect pass" in said, said


def test_another_integrator_in_the_heat_example(tmp_path: Path) -> None:
    """The command in examples/backward_euler/README.md."""
    more = [
        "--dev",
        "--module-dir",
        str(EXAMPLES),
        "--set",
        "time_integrator.use=example.backward_euler@^0.1",
        "--set",
        "time_integrator.params={}",
        "--set",
        "expect={}",
    ]
    said = fem_run(ROOT / "examples/E06_heat/problem.toml", tmp_path, *more)
    value = re.search(r"probe\.u\[0\] = (\S+)", said)
    assert value, said
    # Exact: exp(-2 pi^2 0.1) = 0.13891.
    assert float(value[1]) == pytest.approx(0.13891, rel=0.02)


def test_what_the_page_on_the_run_folder_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fem_run(ROOT / "examples/E19_vibrating_cantilever/problem.toml", tmp_path)
    page = (ROOT / "docs/book/src/reference/run-folder.md").read_text(encoding="utf-8")
    space: dict[str, Any] = {}
    # In the order of the page; the last block reads results.h5.
    monkeypatch.chdir(tmp_path)
    for code in re.findall(r"^```python\n(.*?)^```", page, re.MULTILINE | re.DOTALL):
        exec(code, space)  # noqa: S102
    rows, unit = space["history"]("runs/first", "probe.u[0][1]")
    assert unit == "m" and len(rows) == 61 and rows[0] == (0.0, 0.0)
    assert rows[-1][0] == pytest.approx(0.06)
    assert space["printed"]("runs/first", "example.none") == []
    assert "m" in capsys.readouterr().out


def test_the_commands_that_try_a_module(tmp_path: Path) -> None:
    """The table "Try it with" on the page Five rungs, with the module of ``fem new``."""
    page = (ROOT / "docs/book/src/writing/ladder.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `(\w+)` \| (`fem run |the same with )`?(.*)` \|$", page, re.MULTILINE)
    assert len(rows) == 8, rows
    first = "examples/E01_poisson/problem.toml --dev --module-dir . "
    (tmp_path / "examples").symlink_to(ROOT / "examples")
    (tmp_path / "p").mkdir()
    for type_name, start, rest in rows:
        words = shlex.split(rest if "fem run" in start else first + rest)
        module = re.search(r"mylab\.\w+", rest)
        assert module, rest
        new = ["fem", "new", "--lang", "python", type_name, module[0]]
        subprocess.run(new, cwd=tmp_path, check=True, capture_output=True)
        command = ["fem", "run", *words, "--project", "p", "--out", type_name]
        r = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
        assert r.returncode == 0, f"{command}: {r.stdout}{r.stderr}"
