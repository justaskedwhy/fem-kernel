"""Checks a module's params against the ``[parameters]`` table of its manifest
and fills in the defaults. The kernel has checked them before; this catches a
module started some other way. It knows the parts of JSON Schema that such tables
use."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from . import codes
from .errors import FemError

_TYPES: dict[str, Any] = {
    "object": Mapping,
    "array": list,
    "string": str,
    "boolean": bool,
    "integer": int,
    "number": (int, float),
    "null": type(None),
}


def check_params(schema: Mapping[str, Any] | None, params: Mapping[str, Any]) -> dict[str, Any]:
    """The params with defaults filled in, or ``schema.invalid``."""
    return dict(_check(schema or {}, dict(params), "params"))


def _fail(path: str, why: str, code: str = codes.schema_.invalid) -> FemError:
    return FemError(code, f"{path}: {why}")


def _is(v: Any, name: str) -> bool:
    if isinstance(v, bool):
        return name == "boolean"
    if name == "integer" and isinstance(v, float):
        return v.is_integer()
    return isinstance(v, _TYPES.get(name, object))


def _check(s: Mapping[str, Any], v: Any, path: str) -> Any:
    kinds = s.get("type")
    if kinds is not None:
        names = [kinds] if isinstance(kinds, str) else kinds
        if not any(_is(v, n) for n in names):
            raise _fail(path, f"must be {' or '.join(names)}, found {v!r}")
    if "enum" in s and v not in s["enum"]:
        raise _fail(path, f"must be one of {', '.join(map(repr, s['enum']))}, found {v!r}")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        for key, bad, word in (
            ("minimum", lambda b: v < b, "at least"),
            ("maximum", lambda b: v > b, "at most"),
            ("exclusiveMinimum", lambda b: v <= b, "more than"),
            ("exclusiveMaximum", lambda b: v >= b, "less than"),
        ):
            if key in s and bad(s[key]):
                raise _fail(path, f"must be {word} {s[key]}, found {v}")
    if isinstance(v, list) and isinstance(s.get("items"), Mapping):
        return [_check(s["items"], x, f"{path}[{i}]") for i, x in enumerate(v)]
    if isinstance(v, Mapping):
        return _check_table(s, dict(v), path)
    return v


def _check_table(s: Mapping[str, Any], v: dict[str, Any], path: str) -> dict[str, Any]:
    props = s.get("properties") or {}
    for name in s.get("required") or []:
        if name not in v:
            raise _fail(path, f"{name} is required")
    for name, x in v.items():
        if name in props:
            v[name] = _check(props[name], x, f"{path}.{name}")
        elif s.get("additionalProperties") is False:
            have = ", ".join(props) or "none"
            raise _fail(f"{path}.{name}", f"unknown; there are: {have}", codes.schema_.unknown_key)
    for name, p in props.items():
        if name not in v and "default" in p:
            v[name] = p["default"]
    return v
