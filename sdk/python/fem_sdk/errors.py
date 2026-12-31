"""Errors that cross the boundary between module and kernel (D-106, D-107)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from . import codes
from ._code import Code

#: Codes that only say where an error passed through; the reason is in `cause`.
_WRAPPERS = ("host.service_failed", "host.module_error")


class FemError(Exception):
    """An error with a code, for the kernel and the user.

    >>> raise FemError(codes.linalg.not_converged, "no convergence",
    ...                details={"iterations": 500})

    A code of your own starts with your module's id and needs a category:
    ``FemError("mylab.dg.bad_penalty", "...", category="invalid_params")``.
    ``recoverable`` says whether a smaller time step may help; left out, errors
    of the category numerical may.
    """

    def __init__(
        self,
        code: str,
        message: str = "",
        *,
        category: str | None = None,
        hint: str | None = None,
        details: Mapping[str, Any] | None = None,
        recoverable: bool | None = None,
    ) -> None:
        known = code.category if isinstance(code, Code) else None
        if known is None and code in codes.ALL:
            known = codes.ALL[code].category
        category = category or known
        if category is None:
            raise ValueError(f"{code} is not a standard code, so it needs a category")
        if category not in codes.CATEGORIES:
            raise ValueError(f"unknown category {category!r}; one of {', '.join(codes.CATEGORIES)}")
        super().__init__(message or str(code))
        self.code = str(code)
        self.category = category
        self.message = message or str(code)
        self.hint = hint
        self.recoverable = recoverable
        self.details = dict(details or {})

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"

    def to_object(self) -> dict[str, Any]:
        """The error object of the wire (schema ``fem://error/1.0``)."""
        o: dict[str, Any] = {
            "code": self.code,
            "category": self.category,
            "message": self.message,
        }
        if self.hint:
            o["hint"] = self.hint
        if self.recoverable is not None:
            o["recoverable"] = self.recoverable
        if self.details:
            o["details"] = {k: _plain(v) for k, v in self.details.items()}
        cause = self.__cause__
        if isinstance(cause, FemError):
            o["cause"] = cause.to_object()
        return o


class ServiceError(FemError):
    """A service call failed. ``code`` is the reason, without the kernel's
    wrappers around it; ``error`` is the whole error object."""

    def __init__(self, error: Mapping[str, Any]) -> None:
        inner = error
        while inner.get("code") in _WRAPPERS and inner.get("cause"):
            inner = inner["cause"]
        FemError.__init__(
            self,
            inner.get("code", "host.service_failed"),
            inner.get("message", "service failed"),
            category=inner.get("category", "internal"),
            hint=inner.get("hint"),
            details=inner.get("details"),
            recoverable=inner.get("recoverable"),
        )
        self.error = dict(error)

    def to_object(self) -> dict[str, Any]:
        return self.error


class NumericalError(FemError):
    """A failure where a smaller step may help: no convergence, a singular matrix,
    numbers that are not finite. A service that fails that way raises one, so this
    retries a step without hiding mistakes::

        try:
            x = ctx.core.linalg.solve(a, b)
        except NumericalError:
            return reject(call.dt / 2)

    Your own takes a standard code or a code of your module, whose category is
    numerical without ``category``.
    """

    def __init__(self, code: str, message: str = "", **more: Any) -> None:
        if not isinstance(code, Code) and code not in codes.ALL:
            more.setdefault("category", "numerical")
        super().__init__(code, message, **more)
        if self.recoverable is None and self.category != "numerical":
            self.recoverable = True


class NumericalServiceError(ServiceError, NumericalError):
    """A service call failed, and a smaller step may help."""

    def __init__(self, error: Mapping[str, Any]) -> None:
        ServiceError.__init__(self, error)


class Cancelled(BaseException):
    """The kernel cancelled this call. Let it pass: the SDK answers for you.

    Like ``KeyboardInterrupt`` it is no ``Exception``, so ``except FemError`` and
    ``except Exception`` do not catch it."""

    def __init__(self, message: str = "the call was cancelled") -> None:
        super().__init__(message)
        self.message = message

    def to_object(self) -> dict[str, Any]:
        """The error object of the wire."""
        return FemError(codes.runtime.cancelled, self.message).to_object()


def service_error(error: Mapping[str, Any]) -> BaseException:
    """The exception for a service's error object."""
    e = ServiceError(error)
    if e.code == codes.runtime.cancelled:
        return Cancelled(e.message)
    may_help = e.category == "numerical" if e.recoverable is None else e.recoverable
    return NumericalServiceError(error) if may_help else e


class UnknownMethod(FemError):
    """A request with a method nobody answers: JSON-RPC has a number for it."""

    def __init__(self, method: str) -> None:
        super().__init__(codes.module.not_implemented, f"no method {method!r}")


def _plain(v: Any) -> Any:
    """Numpy numbers and arrays as JSON values."""
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def rpc_error(obj: Mapping[str, Any], number: int | None = None) -> dict[str, Any]:
    """An error object as the ``error`` member of a JSON-RPC response."""
    return {
        "code": number or codes.CATEGORIES.get(obj["category"], codes.CATEGORIES["internal"]),
        "message": obj["message"],
        "data": dict(obj),
    }
