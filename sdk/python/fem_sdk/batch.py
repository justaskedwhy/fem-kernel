"""Several service calls in one round trip (D-100, D-101)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin

from . import pxf
from .errors import ServiceError
from .services import Core
from .shm import address

if TYPE_CHECKING:
    from .ctx import Ctx

_UNSET = object()


class Pending(NDArrayOperatorsMixin):
    """The result of a call in a batch. Inside the ``with`` block it can only be
    given to later calls; after the block it stands for the result itself."""

    def __init__(self, batch: Batch, entry: str, method: str) -> None:
        self._batch = batch
        self._entry = entry
        self._method = method
        self._value: Any = _UNSET

    @property
    def value(self) -> Any:
        """The result: an object, a number, or None."""
        if self._value is _UNSET:
            raise RuntimeError(f"the result of {self._method} is there after the batch has run")
        v = self._value
        if v is None and self._entry in self._batch._used:
            raise RuntimeError(
                f"the result of {self._method} was used up inside the batch; "
                "call b.keep(...) on it to have it afterwards"
            )
        return v

    def _argument(self) -> Any:
        if self._batch._open:
            self._batch._used.add(self._entry)
            return {"$ref": self._entry}
        return self._batch._ctx.wire.argument(self.value)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.value, name)

    def __getitem__(self, key: Any) -> Any:
        return self.value[key]

    def __len__(self) -> int:
        return len(self.value)

    def __float__(self) -> float:
        return float(self.value)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        return np.asarray(self.value, dtype=dtype)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        args = [x.value if isinstance(x, Pending) else x for x in inputs]
        return getattr(ufunc, method)(*(pxf.plain(x) for x in args), **kwargs)

    __hash__ = object.__hash__


class Batch:
    """The calls of one ``with ctx.batch() as b:`` block. They run in order when
    the block ends and stop at the first failure."""

    def __init__(self, ctx: Ctx) -> None:
        self._ctx = ctx
        self._entries: list[dict[str, Any]] = []
        self._results: list[Pending] = []
        #: entry = array its result goes into
        self._outs: dict[str, np.ndarray] = {}
        #: array = the entry that wrote it last
        self._writers: dict[tuple[int, tuple[int, ...], tuple[int, ...]], Pending] = {}
        self._used: set[str] = set()
        self._open = True
        self.core = Core(self._add)

    def ext(self, module_id: str) -> Any:
        """As :meth:`Ctx.ext`, inside the batch."""
        from .ctx import _Ext

        return _Ext(self._add, f"ext.{module_id}")

    def keep(self, result: Pending) -> Pending:
        """Keeps a result that only later calls of the batch use, so that it can
        be read after the block too."""
        self._entries[self._results.index(result)]["keep"] = True
        return result

    def _add(self, method: str, args: dict[str, Any]) -> Pending:
        from .ctx import target

        if not self._open:
            raise RuntimeError("the batch has ended")
        out = target(method, args)
        # An array an earlier call writes is that call's result until the end.
        args = {
            k: self._latest(v) for k, v in args.items() if not (k == "out" and out is not None)
        }
        entry = f"r{len(self._entries)}"
        params = self._ctx.wire.params(method, args)
        self._entries.append({"id": entry, "method": method, "params": params})
        p = Pending(self, entry, method)
        self._results.append(p)
        if out is not None:
            old = self._writers.get(_key(out))
            if old is not None:
                self._outs.pop(old._entry, None)
            self._writers[_key(out)] = p
            self._outs[entry] = out
        return p

    def _latest(self, v: Any) -> Any:
        if isinstance(v, np.ndarray):
            return self._writers.get(_key(v), v)
        if isinstance(v, (list, tuple)):
            return [self._latest(x) for x in v]
        if isinstance(v, dict):
            return {k: self._latest(x) for k, x in v.items()}
        return v

    def __enter__(self) -> Batch:
        return self

    def __exit__(self, kind: Any, error: Any, trace: Any) -> None:
        self._open = False
        if kind is None and self._entries:
            self._run()

    def _run(self) -> None:
        from .ctx import copy_out

        self._ctx.check_cancel()
        for e in self._entries:
            if e["id"] in self._outs and e["id"] in self._used:
                e["keep"] = True
        wire = self._ctx.wire
        r = wire.link.request("batch", {"requests": self._entries})
        failed = None
        for p, x in zip(self._results, r["results"]):
            if x["status"] == "ok":
                p._value = wire.answer(p._method, x.get("result"))
            elif x["status"] == "error" and failed is None:
                failed = x["error"]
        if failed is not None:
            raise ServiceError(failed)
        for entry, out in self._outs.items():
            copy_out(self._results[int(entry[1:])].value, out)


def _key(a: np.ndarray) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    return address(a), a.shape, a.strides


__all__ = ["Batch", "Pending"]
