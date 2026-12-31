"""Numbers with a unit, as params and problem files write them: ``"1e-3 K"``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NoReturn

import numpy as np

from .. import codes, units
from ..errors import FemError


@dataclass(frozen=True)
class Quantity:
    """A number and its unit. Nothing converts it (D-015).

    It can be scaled, ``2 * q``; for any other arithmetic take the number out with
    ``q.in_unit("m")``, which checks the unit.
    """

    value: float
    unit: str

    def __str__(self) -> str:
        return f"{self.value:g} {self.unit}"

    def in_unit(self, unit: str, what: str = "value") -> float:
        """The number, after checking that it is given in ``unit``."""
        units.check(unit, self.unit, what)
        return self.value

    def __mul__(self, factor: float) -> Quantity:
        if not _is_number(factor):
            self._refuse()
        return Quantity(self.value * float(factor), self.unit)

    __rmul__ = __mul__

    def __truediv__(self, divisor: float) -> Quantity:
        if not _is_number(divisor):
            self._refuse()
        return Quantity(self.value / float(divisor), self.unit)

    def __neg__(self) -> Quantity:
        return Quantity(-self.value, self.unit)

    def _refuse(self, *_: object) -> NoReturn:
        raise TypeError(
            f"{self} is a quantity with a unit: use .in_unit({self.unit!r}) to calculate with "
            "its number, or .value and .unit for its parts"
        )

    # numpy leaves the operators to this class.
    __array_ufunc__ = None
    __add__ = __radd__ = __sub__ = __rsub__ = __rtruediv__ = __pow__ = __rpow__ = _refuse
    __floordiv__ = __rfloordiv__ = __mod__ = __rmod__ = __matmul__ = __rmatmul__ = _refuse
    __lt__ = __le__ = __gt__ = __ge__ = __float__ = __int__ = __abs__ = _refuse
    __iter__ = __getitem__ = __array__ = _refuse


def _is_number(x: object) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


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
