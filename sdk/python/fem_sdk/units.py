"""Units, by the kernel's own rules (D-109).

A unit is a label that must match, never a conversion (D-015): nothing in the
SDK or the kernel rescales a value.

>>> from fem_sdk.units import Unit
>>> Unit("N/m^2") == Unit("Pa")
True
"""

from __future__ import annotations

from collections.abc import Mapping

from . import _units, codes
from ._units import Unit
from .errors import FemError

__all__ = ["Unit", "UnitTable", "check", "parse"]


def _fem_error(e: _units.UnitsFailure) -> FemError:
    code, message = e.args
    return FemError(codes.ALL[code], message)


def parse(text: str | Unit) -> Unit:
    """Reads a unit; a :class:`Unit` is returned as it is."""
    if isinstance(text, Unit):
        return text
    try:
        return Unit(text)
    except _units.UnitsFailure as e:
        raise _fem_error(e) from None


def check(expected: str | Unit, found: str | Unit, what: str = "value") -> None:
    """Raises ``units.mismatch`` when the two units differ, and says by how much."""
    why = _units.mismatch(parse(expected), parse(found))
    if why is not None:
        raise FemError(codes.units.mismatch, f"{what}: {why}")


class UnitTable:
    """The built-in units plus aliases, as in ``[units.aliases]``."""

    def __init__(self, aliases: Mapping[str, str] | None = None) -> None:
        try:
            self._table = _units.UnitTable(list((aliases or {}).items()))
        except _units.UnitsFailure as e:
            raise _fem_error(e) from None

    def parse(self, text: str) -> Unit:
        try:
            return self._table.parse(text)
        except _units.UnitsFailure as e:
            raise _fem_error(e) from None
