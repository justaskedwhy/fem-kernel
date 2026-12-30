"""What a module keeps between calls, on its way through a checkpoint and through a
restart of its process.

A checkpoint (``fem run --resume``) holds what ``@mod.checkpoint`` returns, as JSON:
numbers, text, lists and dicts of them, numpy arrays, bytes and tuples. In development
mode the kernel starts a module again when its files change; all of ``ctx.state`` then
goes to the new process, as far as it can be pickled.
"""

from __future__ import annotations

import base64
import hashlib
import math
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from . import codes
from .errors import FemError

#: Keys that mark a value JSON does not have.
_TAGS = ("$array", "$bytes", "$tuple", "$dict", "$float")


def encode(v: Any, at: str = "the value") -> Any:
    """``v`` as JSON that :func:`decode` turns back into the same value."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, np.generic):
        # One number of numpy: its type matters as little as that of a float.
        return encode(v.item(), at)
    if isinstance(v, float):
        return v if math.isfinite(v) else {"$float": repr(v)}
    if isinstance(v, np.ndarray) and not v.dtype.hasobject and v.dtype.names is None:
        data = base64.b64encode(np.ascontiguousarray(v).tobytes()).decode()
        return {"$array": [v.dtype.str, list(v.shape), data]}
    if isinstance(v, (bytes, bytearray)):
        return {"$bytes": base64.b64encode(v).decode()}
    if type(v) is tuple:
        return {"$tuple": [encode(x, f"{at}[{i}]") for i, x in enumerate(v)]}
    if isinstance(v, list):
        return [encode(x, f"{at}[{i}]") for i, x in enumerate(v)]
    if isinstance(v, Mapping):
        items = [(k, encode(x, f"{at}[{k!r}]")) for k, x in v.items()]
        if all(isinstance(k, str) and k not in _TAGS for k, _ in items):
            return dict(items)
        return {"$dict": [[encode(k, f"a key of {at}"), x] for k, x in items]}
    raise FemError(
        codes.store.checkpoint,
        f"@mod.checkpoint: {at} is of type {type(v).__name__}, which a checkpoint cannot hold",
        hint="return numbers, text, numpy arrays, bytes, or lists, tuples and dicts of them, "
        "and build the object again in @mod.restore",
    )


def decode(v: Any) -> Any:
    """The value :func:`encode` was given."""
    if isinstance(v, list):
        return [decode(x) for x in v]
    if not isinstance(v, dict):
        return v
    if len(v) == 1:
        ((tag, x),) = v.items()
        if tag == "$array":
            dtype, shape, data = x
            return np.frombuffer(base64.b64decode(data), dtype=dtype).reshape(shape).copy()
        if tag == "$bytes":
            return base64.b64decode(x)
        if tag == "$tuple":
            return tuple(decode(y) for y in x)
        if tag == "$dict":
            return {decode(k): decode(y) for k, y in x}
        if tag == "$float":
            return float(x)
    return {k: decode(x) for k, x in v.items()}


def _print(v: Any) -> Any:
    """Tells whether a value changed: a hash of its content, else which object it is."""
    try:
        return hashlib.blake2b(pickle.dumps(v), digest_size=16).digest()
    except Exception:  # noqa: BLE001 - a class may raise anything when it is pickled
        return id(v)


def prints(state: Mapping[str, Any]) -> dict[str, Any]:
    """What ``state`` is like now, for :func:`changed`."""
    return {str(k): _print(v) for k, v in state.items()}


def changed(state: Mapping[str, Any], before: Mapping[str, Any]) -> list[str]:
    """The entries of ``state`` that are new or not what they were ``before``."""
    now = prints(state)
    return [k for k, p in now.items() if k not in before or before[k] != p]


# Development mode. The file stays in the run folder of the kernel that started
# both processes, so it is as trustworthy as the module itself.

_FILE = "state.pickle"


def leave(state: Mapping[str, Any], before: Mapping[str, Any], folder: Path) -> list[str]:
    """Writes ``state`` for the process that comes next, with what became of it since
    ``init`` (``before``); returns its keys."""
    new = set(changed(state, before))
    entries = {}
    for k, v in state.items():
        try:
            data = pickle.dumps(v)
        except Exception:  # noqa: BLE001 - as above
            data = None
        entries[k] = (data, str(k) in new)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / _FILE).write_bytes(pickle.dumps(entries))
    return [str(k) for k in entries]


def take_over(state: dict[str, Any], folder: Path) -> list[str]:
    """Puts into ``state``, as ``init`` made it, what :func:`leave` wrote; returns the
    keys that could not be brought over. An entry that only ``init`` and ``configure``
    had set stays as their new code makes it."""
    lost = []
    for k, (data, new) in pickle.loads((folder / _FILE).read_bytes()).items():
        if not new and k in state:
            continue
        try:
            if data is None:
                raise ValueError(k)
            state[k] = pickle.loads(data)
        except Exception:  # noqa: BLE001 - a class that is no longer there, say
            lost.append(str(k))
    return lost
