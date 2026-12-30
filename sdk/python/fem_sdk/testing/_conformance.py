"""The real kernel's test commands, from pytest."""

from __future__ import annotations

import os
import shutil
import subprocess
import unittest
from pathlib import Path

from ..module import read_manifest

#: The types that no standard example has a place for.
NOT_IN_EXAMPLES = ("bc", "formulation", "monolithic")


def conformance(
    folder: str | os.PathLike[str], *, level: str = "basic", examples: bool = False
) -> None:
    """Tests the module in ``folder`` with the real kernel: ``fem test --conformance``
    at ``level`` ``"basic"`` or ``"strict"`` (D-050, D-116). ``examples=True`` also
    runs every standard example the module can take part in (D-104), which takes
    minutes; for a type that no example has a place for, the test counts as skipped.
    Raises ``AssertionError`` with the report when a test fails.

    Needs the ``fem`` program, named by ``FEM`` or found on ``PATH``.
    """
    fem = os.environ.get("FEM") or shutil.which("fem")
    if fem is None:
        raise RuntimeError("conformance() needs the fem program: put it on PATH or set FEM")
    where = str(Path(folder).resolve())
    runs = [["--conformance", where, "--level", level]]
    ty = read_manifest(Path(where) / "fem-module.toml").module.type if examples else None
    if examples and ty not in NOT_IN_EXAMPLES:
        runs.append(["--examples", where])
    for args in runs:
        r = subprocess.run([fem, "test", *args], capture_output=True, text=True, check=False)
        assert r.returncode == 0, f"fem test {args[0]} failed:\n{r.stdout}{r.stderr}"
    if ty in NOT_IN_EXAMPLES:
        raise unittest.SkipTest(f"it conforms; no standard example has a {ty} module")
