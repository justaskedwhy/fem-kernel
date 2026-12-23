"""What the generated decorator classes share."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple, TypeVar

F = TypeVar("F")


class Port(NamedTuple):
    """One port of an operation."""

    name: str
    types: tuple[str, ...]
    #: takes any number of objects
    list: bool
    optional: bool
    #: False: a JSON value next to the ports, not a PXF object
    object: bool


class Operation(NamedTuple):
    """One operation an interface defines."""

    name: str
    required: bool
    params: list[str]
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]


class Interface:
    """Decorators for the operations of one interface."""

    INTERFACE = ""
    TYPE = ""
    STATEFUL = False
    CAPABILITIES: dict[str, Any] = {}
    OPERATIONS: dict[str, Operation] = {}

    handlers: dict[str, Callable[..., Any]]

    def _operation(self, name: str, fn: F) -> F:
        if name in self.handlers:
            raise ValueError(f"@mod.{name} is used twice")
        self.handlers[name] = fn  # type: ignore[assignment]
        return fn
