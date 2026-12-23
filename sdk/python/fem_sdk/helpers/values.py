"""Numbers with a unit, as params and problem files write them: ``"1e-3 K"``."""

from __future__ import annotations

from typing import NamedTuple

from .. import codes, units
from ..errors import FemError


class Quantity(NamedTuple):
    """A number and its unit. Nothing converts it (D-015)."""

    value: float
    unit: str

    def __str__(self) -> str:
        return f"{self.value:g} {self.unit}"

    def in_unit(self, unit: str, what: str = "value") -> float:
        """The number, after checking that it is given in ``unit``."""
        units.check(unit, self.unit, what)
        return self.value


def quantity(text: str | float, default_unit: str = "1") -> Quantity:
    """Reads ``"200e9 Pa"``. A bare number gets ``default_unit``."""
    if isinstance(text, (int, float)):
        return Quantity(float(text), default_unit)
    number, _, unit = text.strip().partition(" ")
    unit = unit.strip() or default_unit
    try:
        value = float(number)
    except ValueError:
        raise FemError(
            codes.units.syntax, f'{text!r} is not a number with a unit, such as "1e-3 K"'
        ) from None
    units.parse(unit)
    return Quantity(value, unit)
