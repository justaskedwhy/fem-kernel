"""Trying again with other settings."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TypeVar

from ..errors import Cancelled, FemError

T = TypeVar("T")
S = TypeVar("S")


def retry(
    attempt: Callable[[S], T],
    settings: Iterable[S],
    on: str | Iterable[str] = (),
) -> T:
    """Calls ``attempt(s)`` for each ``s`` in ``settings`` until one works.

    on: the error codes that lead to another try; with none given, every error of
    category ``numerical`` does. Any other error, and the last one, is raised.

    ::

        x = retry(lambda c: solve(a, b, shift=c), [0.0, 1e-8, 1e-4],
                  on=codes.linalg.breakdown)
    """
    codes = {on} if isinstance(on, str) else set(on)
    last: FemError | None = None
    for s in settings:
        try:
            return attempt(s)
        except Cancelled:
            raise
        except FemError as e:
            if e.code not in codes if codes else e.category != "numerical":
                raise
            last = e
    if last is None:
        raise ValueError("retry needs at least one setting")
    raise last
