"""The module in the README is complete and works."""

import re
import sys
from pathlib import Path

import numpy as np

from fem_sdk import pxf
from fem_sdk.testing import FakeKernel

README = Path(__file__).parents[1] / "README.md"


def test_the_readmes_module(tmp_path, monkeypatch):
    text = README.read_text()
    manifest = re.search(r"```toml\n(.*?)```", text, re.DOTALL)[1]
    code = re.search(r"```python\n(.*?)```", text, re.DOTALL)[1]
    (tmp_path / "fem-module.toml").write_text(manifest)
    (tmp_path / "dense").mkdir()
    (tmp_path / "dense/__init__.py").write_text(code)
    monkeypatch.syspath_prepend(tmp_path)
    try:
        from dense import mod
    finally:
        sys.modules.pop("dense", None)
    k = FakeKernel(mod, params={"refine": 2})
    k.call("setup", matrix=pxf.CsrMatrix.build([0, 1, 2], [0, 1], [2.0, 4.0], (2, 2)))
    assert np.allclose(k.call("solve", rhs=np.ones(2)).solution, [0.5, 0.25])
