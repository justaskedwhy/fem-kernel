from pathlib import Path

import pytest

from fem_sdk import Module

MANIFEST = """
manifest_version = 1

[module]
id = "test.{type}"
version = "0.1.0"
type = "{type}"
license = "Apache-2.0"

[interface]
implements = ["{type}/1"]

[[entry.driver]]
tier = "T1"
command = ["python3", "-m", "nothing"]
{more}
"""


@pytest.fixture
def module(tmp_path: Path):
    """``module("linalg")``: a module of that type without any functions."""

    def make(type_name: str, more: str = "") -> Module:
        path = tmp_path / "fem-module.toml"
        path.write_text(MANIFEST.format(type=type_name, more=more))
        return Module.from_manifest(path)

    return make
