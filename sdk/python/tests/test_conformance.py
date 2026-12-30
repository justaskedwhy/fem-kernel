"""conformance(), with a shell script in the place of the kernel."""

import unittest

import pytest
from conftest import MANIFEST

from fem_sdk.testing import conformance

NAMES = [("good", "linalg"), ("bad", "linalg"), ("bc", "bc")]


def folder(at, name, ty):
    d = at / name
    d.mkdir()
    (d / "fem-module.toml").write_text(MANIFEST.format(type=ty, more=""))
    return d


def test_conformance_runs_fem_test(tmp_path, monkeypatch):
    fem = tmp_path / "fem"
    fem.write_text('#!/bin/sh\necho "$@" >> "$0.log"\ncase "$3" in */bad) echo no; exit 3;; esac\n')
    fem.chmod(0o755)
    monkeypatch.setenv("FEM", str(fem))
    good, bad, bc = (folder(tmp_path, x, ty) for x, ty in NAMES)
    conformance(good, level="strict", examples=True)
    assert (tmp_path / "fem.log").read_text().splitlines() == [
        f"test --conformance {good} --level strict",
        f"test --examples {good}",
    ]
    with pytest.raises(AssertionError, match="fem test --conformance failed:\nno"):
        conformance(bad)
    # No standard example has a place for the type: tested all the same.
    with pytest.raises(unittest.SkipTest, match="no standard example has a bc module"):
        conformance(bc, examples=True)
    assert (tmp_path / "fem.log").read_text().splitlines()[3:] == [
        f"test --conformance {bc} --level basic"
    ]


def test_conformance_needs_the_kernel(tmp_path, monkeypatch):
    monkeypatch.delenv("FEM", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="put it on PATH"):
        conformance(tmp_path)
