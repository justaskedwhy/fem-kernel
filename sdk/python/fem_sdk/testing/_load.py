"""Finds the module object of a module that is given by its folder."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

from .. import codes
from ..errors import FemError
from ..module import MANIFEST, Module, read_manifest


def load(folder: str | os.PathLike[str]) -> Module:
    """Imports the Python code that the manifest in ``folder`` starts, and gives
    the :class:`Module` it defines."""
    root = Path(folder).resolve()
    root = root.parent if root.name == MANIFEST else root
    file = root / MANIFEST
    if not file.is_file():
        raise FemError(codes.host.manifest, f"no {MANIFEST} in {root}")
    given = [d.command or [] for d in read_manifest(file).entry.driver]
    commands = [c for c in given if c and Path(c[0]).name.startswith("python")]
    if not commands:
        raise FemError(
            codes.host.manifest,
            f"{file} starts no Python program",
            hint="a C++ module is tested with fem/testing.hpp, or with fem test",
        )
    _, *args = commands[0]
    if "-m" in args[:-1]:
        code = _package(args[args.index("-m") + 1], root)
    else:
        script = next((a for a in args if a.endswith(".py")), None)
        if script is None:
            raise FemError(codes.host.manifest, f"{file}: which Python file is {commands[0]}?")
        code = _script(root / script)
    found = [v for v in vars(code).values() if isinstance(v, Module)]
    if not found:
        raise FemError(
            codes.host.manifest,
            f"{code.__name__} defines no module",
            hint="its top level needs mod = Module.from_manifest(__file__)",
        )
    return found[0]


def _package(name: str, root: Path) -> ModuleType:
    # As the kernel does when it starts the module.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    old = sys.modules.get(name)
    if old is not None and root not in Path(old.__file__ or "").resolve().parents:
        # Another folder's module has the same package name.
        for k in [k for k in sys.modules if k == name or k.startswith(f"{name}.")]:
            del sys.modules[k]
        sys.path.remove(str(root))
        sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    return importlib.import_module(name)


def _script(file: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(file.stem, file)
    if spec is None or spec.loader is None or not file.is_file():
        raise FemError(codes.host.manifest, f"no {file}")
    code = importlib.util.module_from_spec(spec)
    sys.modules[file.stem] = code
    spec.loader.exec_module(code)
    return code
