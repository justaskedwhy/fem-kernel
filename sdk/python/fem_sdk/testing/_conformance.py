"""The real kernel's test commands, from pytest."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def conformance(
    folder: str | os.PathLike[str], *, level: str = "basic", examples: bool = False
) -> None:
    """Tests the module in ``folder`` with the real kernel: ``fem test --conformance``
    at ``level`` ``"basic"`` or ``"strict"`` (D-050, D-116). ``examples=True`` also
    runs every standard example the module can take part in (D-104), which takes
    minutes. Raises ``AssertionError`` with the report when a test fails.

    Needs the ``fem`` program, named by ``FEM`` or found on ``PATH``.
    """
    fem = os.environ.get("FEM") or shutil.which("fem")
    if fem is None:
        raise RuntimeError("conformance() needs the fem program: put it on PATH or set FEM")
    where = str(Path(folder).resolve())
    runs = [["--conformance", where, "--level", level]]
    if examples:
        runs.append(["--examples", where])
    for args in runs:
        r = subprocess.run([fem, "test", *args], capture_output=True, text=True, check=False)
        assert r.returncode == 0, f"fem test {args[0]} failed:\n{r.stdout}{r.stderr}"
