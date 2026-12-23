"""The type of the constants in :mod:`fem_sdk.codes`."""

from __future__ import annotations


class Code(str):
    """An error code: a plain string that knows its category (D-106).

    ``category`` is ``None`` for warnings and for the two wrapper codes, which
    take the category of the error they carry.
    """

    category: str | None

    def __new__(cls, code: str, category: str | None = None) -> Code:
        self = super().__new__(cls, code)
        self.category = category
        return self
