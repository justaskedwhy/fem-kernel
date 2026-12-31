"""Tier T0: one process per call, with HDF5 files instead of shared memory.

The kernel starts the command in a call folder that holds ``request.json`` and
``in/<port>.h5``; the answer goes into ``out/<port>.h5`` and ``response.json``.
There is no way back to the kernel, so a T0 module cannot call services. What
``@mod.checkpoint`` returns is kept in ``FEM_STATE_DIR`` and given to
``@mod.restore`` in the next call, because each call is a new process.

Needs h5py (``pip install fem-sdk[t0]``).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _state, codes, pxf
from .errors import FemError
from .shm import NAMES, Segment, SegmentTable

if TYPE_CHECKING:
    from .module import Module


def _h5py() -> Any:
    try:
        import h5py
    except ImportError:
        raise FemError(
            codes.module.not_implemented,
            "tier T0 reads and writes HDF5 files and needs h5py",
            hint="pip install fem-sdk[t0]",
        ) from None
    return h5py


def read_object(path: Path) -> pxf.PxfObject:
    """The first object of a PXF file."""
    h5py = _h5py()
    with h5py.File(path, "r", locking=False) as f:
        group = next(iter(f["objects"].values()))
        arrays: dict[str, np.ndarray] = {}
        units: dict[str, str] = {}

        def visit(name: str, d: Any) -> None:
            if not isinstance(d, h5py.Dataset):
                return
            a = d[...]
            if d.attrs.get("pxf_dtype") is not None:  # real and imaginary parts
                a = a[..., 0] + 1j * a[..., 1]
            arrays[name] = a
            if "unit" in d.attrs:
                units[name] = d.attrs["unit"]

        group.visititems(visit)
        meta = json.loads(group.attrs.get("meta", "{}"))
        o = pxf.PxfObject._received(
            arrays, units, {"type": group.attrs["type"], "meta": meta}, None, {}
        )
    o.header = None
    return o


def write_object(path: Path, name: str, o: pxf.PxfObject) -> None:
    """Writes a file with one object."""
    h5py = _h5py()
    from ._pxf_types import TYPES

    with h5py.File(path, "w", locking=False) as f:
        f.attrs["pxf_version"] = "1.0"
        g = f.create_group(f"objects/{name}")
        g.attrs["type"] = o.TYPE
        g.attrs["schema"] = f"{o.TYPE}/{TYPES[o.TYPE].version}"
        g.attrs["meta"] = json.dumps(o.meta)
        for p, a in o.arrays.items():
            if a.dtype.kind == "c":
                d = g.create_dataset(p, data=np.stack([a.real, a.imag], axis=-1))
                d.attrs["pxf_dtype"] = NAMES[a.dtype]
            else:
                d = g.create_dataset(p, data=a)
            if p in o.units:
                d.attrs["unit"] = o.units[p]


class _Files:
    """The other end of a T0 call: memory, but no services."""

    cancelled = False

    def __init__(self) -> None:
        self.segments = SegmentTable()
        self._count = 0

    def request(self, method: str, params: Mapping[str, Any]) -> Any:
        if method != "core.memory.alloc":
            raise FemError(
                codes.host.service_missing,
                f"{method}: a T0 module cannot call services",
                hint='use a driver with tier = "T1"',
            )
        self._count += 1
        name = f"fem-{self._count:x}"
        self.segments.add(Segment.private(name, params["bytes"]))
        return {"segment": name, "offset": 0}

    def notify(self, method: str, params: Mapping[str, Any]) -> None:
        pass


def answer(module: Module, folder: Path | None = None) -> None:
    """Answers the call in ``folder`` (the current one)."""
    from . import logs
    from .ctx import Wire
    from .module import Session

    folder = folder or Path.cwd()
    logs.install(dev=False)
    link = _Files()
    session = Session(module, link, "file")
    wire = Wire(link, session.ctx.log)

    kept = Path(os.environ["FEM_STATE_DIR"])
    conf = kept / "configure.json"
    session.handle("configure", json.loads(conf.read_text()) if conf.exists() else {})
    saved = kept / "state.json"
    if saved.exists():
        session.handle("restore", json.loads(saved.read_text()))

    request = json.loads((folder / "request.json").read_text())
    request["inputs"] = {
        p.stem: wire.put(read_object(p)) for p in sorted((folder / "in").glob("*.h5"))
    }
    before = _state.prints(session.ctx.state)
    result = session.handle("run", request)
    if "checkpoint" not in module._lifecycle:
        lost = _state.changed(session.ctx.state, before)
        if lost:
            names = ", ".join(f'ctx.state["{k}"]' for k in lost)
            raise FemError(
                codes.module.not_implemented,
                f"{request.get('operation')} left {names}, and nothing stays in memory between "
                "the calls of a T0 module: every call starts the program anew",
                hint="save it with @mod.checkpoint and @mod.restore, or use a driver with "
                'tier = "T1"',
            )
    for port, r in result.pop("outputs").items():
        write_object(folder / "out" / f"{port}.h5", port, wire.object(r["header"]))
    (folder / "response.json").write_text(json.dumps(result))
    if "checkpoint" in module._lifecycle:
        saved.write_text(json.dumps(session.handle("checkpoint", {})))
