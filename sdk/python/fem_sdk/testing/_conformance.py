"""The real kernel's test commands, from pytest."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def conformance(folder: str | os.PathLike[str], *, examples: bool = False) -> None:
    """Runs ``fem test --conformance <folder>`` and raises ``AssertionError`` with
    its report when a check fails (D-050); ``examples=True`` also runs every
    standard example the module can take part in (D-104).

    Needs the ``fem`` program, named by ``FEM`` or found on ``PATH``. The kernel
    gets ``fem test`` in milestone M6; until then this skips the test.
    """
    fem = os.environ.get("FEM") or shutil.which("fem")
    if fem is None:
        raise RuntimeError("conformance() needs the fem program: put it on PATH or set FEM")
    known = subprocess.run([fem, "test", "--help"], capture_output=True, text=True, check=False)
    if known.returncode != 0:
        import pytest

        pytest.skip("this fem has no `fem test` yet")
    for flag in ["--conformance", *(["--examples"] if examples else [])]:
        r = subprocess.run(
            [fem, "test", flag, str(Path(folder).resolve())],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r.returncode == 0, f"fem test {flag} failed:\n{r.stdout}{r.stderr}"
