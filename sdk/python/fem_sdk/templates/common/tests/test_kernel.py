"""The module in the real kernel. These tests need the program `fem` on the PATH."""

import os
import shutil
from pathlib import Path

import pytest
from fem_sdk.testing import conformance

HERE = Path(__file__).parent.parent
FEM = os.environ.get("FEM") or shutil.which("fem")
pytestmark = pytest.mark.skipif(FEM is None, reason="fem is not on the PATH")


@pytest.mark.parametrize("level", ["basic", "strict"])
def test_conformance(level):
    conformance(HERE, level=level)


@pytest.mark.examples  # takes minutes: run it with `pytest -m examples`
def test_standard_examples():
    conformance(HERE, examples=True)
