"""What a module's functions get: the context (`ctx`) and the call (`call`)."""

from __future__ import annotations

import logging
import re
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Protocol

import numpy as np

from . import codes, pxf
from ._pxf_types import TYPES
from .batch import Batch, Pending
from .errors import Cancelled, FemError
from .helpers.values import Quantity
from .interfaces._base import Operation, Port
from .services import SERVICES, Core
from .shm import ALIGN, DTYPES, NAMES, SegmentTable, address, parse_ref, root

#: Copies into kernel memory above this size get a hint in dev mode (D-109).
BIG_COPY = 64 * 1024 * 1024

#: params of calls that are times
TIMES = ("t", "t0", "dt", "t_end", "t_next_output")


class Link(Protocol):
    """The other end: the kernel (``transport.Connection``) or a FakeKernel."""

    segments: SegmentTable

    @property
    def cancelled(self) -> bool: ...
    def request(self, method: str, params: Mapping[str, Any]) -> Any: ...
    def notify(self, method: str, params: Mapping[str, Any]) -> None: ...


class Params(Mapping[str, Any]):
    """A dict whose keys are attributes too: ``params.rtol``."""

    def __init__(self, values: Mapping[str, Any]) -> None:
        self._values = dict(values)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._values[name]
        except KeyError:
            have = ", ".join(self._values) or "none"
            raise AttributeError(f"no {name!r}; there are: {have}") from None

    def __getitem__(self, name: str) -> Any:
        return self._values[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._values})"


class Wire:
    """Turns Python values into what the kernel reads, and back."""

    def __init__(self, link: Link, log: logging.Logger) -> None:
        self.link = link
        self.log = log
        self.dev = False
        #: with --dev, what services gave during this call: name, array
        self.given: list[tuple[str, weakref.ref[np.ndarray]]] = []
        #: the memory made during this call: segment, array
        self.made: list[tuple[str, weakref.ref[np.ndarray]]] = []

    # ------------------------------------------------ from the kernel

    def array(self, h: Mapping[str, Any]) -> np.ndarray:
        """The view a header's array entry describes; read-only."""
        name, offset = parse_ref(h["ref"])
        seg = self.link.segments.get(name)
        unit = h.get("unit", h.get("units"))
        if unit is not None:
            seg.units[offset] = unit
        return seg.view(h["dtype"], tuple(h["shape"]), offset, writeable=False)

    def object(
        self, header: Mapping[str, Any], ref: str | None = None, info: dict[str, Any] | None = None
    ) -> pxf.PxfObject:
        arrays, units = {}, {}
        for path, h in (header.get("arrays") or {}).items():
            arrays[path] = self.array(h)
            unit = h.get("unit", h.get("units"))
            if unit is not None:
                units[path] = unit
        return pxf.PxfObject._received(arrays, units, header, ref, info or {})

    def begin(self) -> None:
        """A new call: what the last one had is no longer looked at."""
        self.given.clear()
        self.made.clear()

    def hand_over(self, outputs: Mapping[str, Any]) -> None:
        """What a call returned belongs to the kernel now: writing to it later is
        an error at the line that does it, or through a view made before, a crash."""
        names = {
            parse_ref(h["ref"])[0]
            for o in outputs.values()
            for h in (o.get("header") or {}).get("arrays", {}).values()
        }
        for name, r in self.made:
            a = r()
            if a is not None and name in names:
                a.flags.writeable = False
        for s in self.link.segments:
            if s.name in names:
                s.protect()

    def answer(self, method: str, result: Any) -> Any:
        """A service's result as the module sees it."""
        value = self._answer(method, result)
        if self.dev:
            for x in value if isinstance(value, list) else [value]:
                if isinstance(x, pxf.PxfObject):
                    self.given += [
                        (f"the result of {method}", weakref.ref(root(a))) for a in x.arrays.values()
                    ]
        return value

    def _answer(self, method: str, result: Any) -> Any:
        svc = SERVICES.get(method)
        if svc is None:
            return self.free_answer(result)
        r = dict(result or {})
        if svc.answer == "nothing":
            return None
        if svc.answer in ("scalar", "flag", "handle"):
            return next(iter(r.values()))
        if svc.answer == "numbers":
            return np.asarray(next(iter(r.values())))
        if svc.answer == "struct":
            return svc.result.model_validate(r)
        return self.free_answer(r) if "header" in r else None

    def free_answer(self, r: Any) -> Any:
        """Any JSON result with the objects in it (extension services)."""
        if isinstance(r, list):
            return [self.free_answer(x) for x in r]
        if not isinstance(r, Mapping):
            return r
        if "header" in r:
            info = {
                k: self.free_answer(v) for k, v in r.items() if k not in ("ref", "type", "header")
            }
            return self.object(r["header"], r.get("ref"), info)
        return Params({k: self.free_answer(v) for k, v in r.items()})

    # -------------------------------------------------- to the kernel

    def alloc(self, shape: tuple[int, ...], dtype: str, unit: str | None) -> np.ndarray:
        """New zeroed kernel memory, writable."""
        dt = DTYPES[dtype]
        nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        seg, offset = self._segment(nbytes)
        seg.units[offset] = unit
        a = seg.view(dtype, shape, offset, writeable=True)
        self.made += [(seg.name, weakref.ref(x)) for x in {id(a): a, id(root(a)): root(a)}.values()]
        return a

    def _segment(self, nbytes: int) -> tuple[Any, int]:
        r = self.link.request("core.memory.alloc", {"bytes": max(nbytes, ALIGN)})
        return self.link.segments.get(r["segment"]), int(r.get("offset") or 0)

    def unit_at(self, a: np.ndarray) -> str | None:
        """The unit of an array in kernel memory: that of the array it is part of."""
        found = self.link.segments.locate(a)
        if found is None:
            return None
        seg, offset = found
        starts = [o for o in seg.units if o <= offset]
        return seg.units[max(starts)] if starts else None

    def put(self, o: pxf.PxfObject) -> dict[str, Any]:
        """An object as an inline header. Arrays already in kernel memory stay
        where they are; the others are copied into one new segment (D-109)."""
        if o.header is not None:
            return {"type": o.TYPE, "header": o.header}
        places: dict[str, tuple[str, int]] = {}
        copies: list[tuple[str, int]] = []
        total = 0
        for path, a in o.arrays.items():
            found = self.link.segments.locate(a)
            if found is not None and found[1] % ALIGN == 0:
                places[path] = (found[0].name, found[1])
            else:
                copies.append((path, total))
                total += -(-a.nbytes // ALIGN) * ALIGN
        if copies:
            if self.dev and total > BIG_COPY:
                self.log.warning(
                    "copied %d MiB into kernel memory for a %s; compute into ctx.alloc(...) "
                    "to avoid the copy",
                    total >> 20,
                    o.TYPE,
                )
            seg, base = self._segment(total)
            for path, at in copies:
                a = o.arrays[path]
                if a.size:
                    seg.view(NAMES[a.dtype], a.shape, base + at, writeable=True)[...] = a
                    places[path] = (seg.name, base + at)
                else:
                    places[path] = (seg.name, base)
        arrays = {}
        for path, a in o.arrays.items():
            name, at = places[path]
            arrays[path] = {
                "dtype": NAMES[a.dtype],
                "shape": list(a.shape),
                "nbytes": a.nbytes,
                "ref": f"shm://{name}/{at}",
            }
            if path in o.units:
                arrays[path]["unit"] = o.units[path]
        version = TYPES[o.TYPE].version
        header = {
            "pxf_version": "1.0",
            "type": o.TYPE,
            "schema": f"{o.TYPE}/{version}",
            "meta": o.meta,
            "arrays": arrays,
        }
        return {"type": o.TYPE, "schema": f"{o.TYPE}/{version}", "header": header}

    def argument(self, v: Any, type_name: str = "Vector") -> Any:
        """An object argument of a service: ``"obj:<n>"``, an inline header, or a
        placeholder of a batch."""
        if isinstance(v, Pending):
            return v._argument()
        if isinstance(v, pxf.PxfObject):
            return v.ref if v.ref is not None else self.put(v)
        if isinstance(v, np.ndarray) and type_name in ("Vector", "Array"):
            cls = pxf.BY_TYPE[type_name]
            path = "indices" if type_name == "Array" and v.dtype.kind in "iu" else "values"
            return self.put(cls({path: v}, units=self.unit_at(v) or "1"))  # type: ignore[call-arg]
        if hasattr(v, "tocsr"):
            return self.put(pxf.CsrMatrix.from_scipy(v))
        return v

    def params(self, method: str, args: Mapping[str, Any]) -> dict[str, Any]:
        """The params of a service request."""
        svc = SERVICES.get(method)
        out = {}
        for name, v in args.items():
            if v is None:
                continue
            if svc is not None and name in svc.objects:
                out[name] = self.argument(_as_array(v), svc.objects[name])
            elif method == "core.cache.put" and name == "x":
                out[name] = self.argument(_as_array(v), "Array")
            elif isinstance(v, np.ndarray) and svc is not None:
                out[name] = v.tolist()  # a list of numbers, such as weights
            else:
                out[name] = self._value(v)
        return out

    def _value(self, v: Any) -> Any:
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, Mapping):
            return {str(k): self._value(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [self._value(x) for x in v]
        return self.argument(v)


def _as_array(v: Any) -> Any:
    return np.asarray(v, dtype=float) if isinstance(v, (list, tuple)) else v


def copy_out(result: Any, out: Any) -> None:
    """Puts a service's result into the array the caller gave as ``out``."""
    dst, src = pxf.plain(out), np.asarray(result)
    if address(dst) != address(src) or dst.shape != src.shape:
        np.copyto(dst, src)


def target(method: str, args: Mapping[str, Any]) -> Any:
    """The array a service writes, ``out``."""
    out = args.get("out")
    if out is None or isinstance(out, str):
        return None
    if not isinstance(out, np.ndarray) or not out.flags.writeable:
        raise ValueError(f"{method}: out must be a writable numpy array")
    return out


class _Ext:
    """``ctx.ext("mylab.materials").density.eval(...)``"""

    def __init__(self, call: Callable[[str, dict[str, Any]], Any], prefix: str) -> None:
        self._call = call
        self._prefix = prefix

    def __getattr__(self, name: str) -> _Ext:
        if name.startswith("__"):
            raise AttributeError(name)
        return _Ext(self._call, f"{self._prefix}.{name}")

    def __call__(self, **params: Any) -> Any:
        return self._call(self._prefix, params)


class Ctx:
    """The kernel as a module sees it. There is one per process; what belongs to
    one call comes in the ``call`` argument."""

    #: the classes of the PXF types, as in ``ctx.pxf.Mesh.build(...)``
    pxf = pxf

    def __init__(self, link: Link, name: str = "module", threads: int = 1) -> None:
        #: what the module keeps between calls, in its own memory
        self.state: dict[str, Any] = {}
        #: numbers sent with the result: ``ctx.metrics["newton_iters"] = 3``
        self.metrics: dict[str, Any] = {}
        #: cores granted to this module (D-091)
        self.threads = threads
        self.log = logging.getLogger(name)
        #: the slot's params, checked
        self.params = Params({})
        self.wire = Wire(link, self.log)
        self.core = Core(self.service)
        #: a batch is open: a call that does not go through it would run before it
        self._batch: Batch | None = None
        self._link = link

    def service(self, method: str, args: Mapping[str, Any]) -> Any:
        """Calls a service by its full name."""
        if self._batch is not None:
            name = method.partition(".")[2] if method.startswith("core.") else method
            where = f"b.core.{name}" if method.startswith("core.") else "b.ext(...)"
            raise RuntimeError(
                f"{method} inside a batch would run before the calls of the batch: use {where}, "
                "or move this call out of the block"
            )
        self.check_cancel()
        out = target(method, args)
        args = {k: v for k, v in args.items() if not (k == "out" and out is not None)}
        result = self._link.request(method, self.wire.params(method, args))
        value = self.wire.answer(method, result)
        if out is not None:
            copy_out(value, out)
        return value

    def ext(self, module_id: str) -> Any:
        """Services of another module: ``ctx.ext("lab.mat").density.eval(t=1.0)``
        calls ``ext.lab.mat.density.eval`` (D-029). The manifest must name them in
        ``[requires.services]``."""
        return _Ext(self.service, f"ext.{module_id}")

    def batch(self) -> Batch:
        """Several service calls in one round trip (D-100)::

        with ctx.batch() as b:
            A = b.core.assemble.matrix("K")
            b.core.linalg.solve(A, rhs, out=x)

        The calls run when the block ends, so ``x`` has its values only after it."""
        return Batch(self)

    def alloc(
        self, shape: int | Sequence[int], dtype: Any = "f64", units: str | None = "1"
    ) -> np.ndarray:
        """A writable, zeroed numpy array in kernel memory. What is computed into
        it reaches the kernel without a copy."""
        dims = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(map(int, shape))
        name = dtype if dtype in DTYPES else NAMES.get(np.dtype(dtype))
        if name is None:
            raise FemError(codes.pxf.dtype, f"no PXF dtype for {dtype}")
        return self.wire.alloc(dims, name, units)

    def progress(self, fraction: float, message: str | None = None) -> None:
        """Tells the user how far the call is, from 0 to 1."""
        p: dict[str, Any] = {"fraction": min(max(float(fraction), 0.0), 1.0)}
        if message is not None:
            p["message"] = message
        self._link.notify("progress", p)

    @property
    def cancelled(self) -> bool:
        """The kernel cancelled this call."""
        return self._link.cancelled

    def check_cancel(self) -> None:
        """Raises :class:`Cancelled` when the call was cancelled. Service calls do
        this too; a long loop without any should call it now and then."""
        if self.cancelled:
            raise Cancelled()


# ----------------------------------------------------------------- calls

#: The state vectors by order in time: u, u', u''.
_STATE = ("u", "v", "a")


class State:
    """The state vectors of a time step as read-only arrays: ``u``, ``v``, ``a`` by
    order, or by number (``call.state[1]``)."""

    # Those the equation has; the others are an AttributeError.
    u: np.ndarray
    v: np.ndarray
    a: np.ndarray

    def __init__(self, vectors: Sequence[pxf.PxfObject]) -> None:
        self._vectors = [pxf.plain(v) for v in vectors]

    def __getitem__(self, i: int) -> np.ndarray:
        return self._vectors[i]

    def __len__(self) -> int:
        return len(self._vectors)

    def __getattr__(self, name: str) -> np.ndarray:
        if name in _STATE and _STATE.index(name) < len(self._vectors):
            return self._vectors[_STATE.index(name)]
        have = ", ".join(_STATE[: len(self._vectors)])
        raise AttributeError(f"the state has no {name!r}; it has {have}")


class Inputs:
    """The input objects of a call, by port. An optional port that is not
    connected is None; a list port is a list."""

    def __init__(self, wire: Wire, ports: Sequence[Port], params: Mapping[str, Any]) -> None:
        self._wire = wire
        self._ports = {p.name: p for p in ports}
        self._given: Mapping[str, Any] = params.get("inputs") or {}
        # Ports that are no PXF objects, such as a geometry table, are params.
        self._made: dict[str, Any] = {p.name: params.get(p.name) for p in ports if not p.object}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        name = name.removesuffix("_")  # `from_`, because `from` is a Python keyword
        if name not in self._made:
            port = self._ports.get(name)
            if port is None and name not in self._given:
                have = ", ".join(self._ports) or "none"
                raise AttributeError(f"no input {name!r}; the inputs are: {have}")
            if port is not None and port.list:
                names = [name, *_items(name, self._given)]
                self._made[name] = [self._object(n) for n in names if n in self._given]
            else:
                self._made[name] = self._object(name) if name in self._given else None
        return self._made[name]

    def _object(self, name: str) -> pxf.PxfObject:
        return self._wire.object(self._given[name]["header"])

    def __iter__(self) -> Iterator[str]:
        return iter(n for n in self._given if "[" not in n)


def _items(port: str, given: Mapping[str, Any]) -> list[str]:
    found = [re.fullmatch(rf"{re.escape(port)}\[(\d+)\]", k) for k in given]
    return [m[0] for m in sorted((m for m in found if m), key=lambda m: int(m[1]))]


class Outputs:
    """The outputs of a call: ``call.out.<port>``.

    A vector that has the shape of an input (``u_new`` of a time step, ``solution``
    of a solve) can be written in place: reading it allocates it in kernel memory,
    full of NaN, so that the kernel finds the entries that were never written.
    Any output can be assigned: ``call.out.mesh = Mesh.build(...)``.
    """

    def __init__(self, wire: Wire, op: Operation, inputs: Inputs) -> None:
        d = self.__dict__
        d["_wire"] = wire
        d["_ports"] = {p.name: p for p in op.outputs}
        d["_inputs"] = inputs
        d["_values"] = {}

    def _name(self, name: str) -> str:
        """``u_new``, ``v_new``, ``a_new`` are the items of ``state_new``."""
        if "state_new" in self._ports and name.endswith("_new") and name[:-4] in _STATE:
            i = _STATE.index(name[:-4])
            if i >= len(self._inputs.state):
                raise AttributeError(f"this system has no {name[:-4]!r}, so there is no {name!r}")
            return f"state_new[{i}]" if i else "state_new"
        if name not in self._ports:
            have = ", ".join(self._ports) or "none"
            raise AttributeError(f"no output {name!r}; the outputs are: {have}")
        return name

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        port = self._name(name)
        if port not in self._values:
            like = self._template(port)
            if like is None:
                raise AttributeError(f"output {name!r} is not set yet; assign it or return it")
            unit = like.units.get("values", "1")
            a = self._wire.alloc(like.values.shape, "f64", unit)
            a.fill(np.nan)
            self._values[port] = a
        return self._values[port]

    def _template(self, port: str) -> Any:
        if port.startswith("state_new"):
            i = int(port[10:-1]) if "[" in port else 0
            return self._inputs.state[i]
        if port == "solution" and "rhs" in self._inputs._ports:
            return self._inputs.rhs
        return None

    def __setattr__(self, name: str, value: Any) -> None:
        self._values[self._name(name)] = value


class Call:
    """One call of an operation: its params as attributes, ``inputs``, ``out``,
    and ``params``, the module's own parameters."""

    def __init__(self, ctx: Ctx, op: Operation, params: Mapping[str, Any]) -> None:
        self.operation = op.name
        self.inputs = Inputs(ctx.wire, op.inputs, params)
        self.out = Outputs(ctx.wire, op, self.inputs)
        self.params = ctx.params
        self._op = op
        self._args = {
            k: v for k, v in params.items() if k not in ("operation", "inputs", "outputs")
        }

    @property
    def state(self) -> State:
        """The state vectors of a time step."""
        return State(self.inputs.state)

    @property
    def time_unit(self) -> str:
        """The unit of ``t``, ``dt`` and the other times of the call, such as "s";
        "1" in a problem without units."""
        return str(self._args.get("time_unit", "1"))

    def quantity(self, name: str) -> Quantity:
        """A time of the call with its unit: ``call.quantity("dt")``."""
        if name not in TIMES or name not in self._args:
            have = ", ".join(n for n in TIMES if n in self._args) or "none"
            raise AttributeError(f"{self.operation} has no time {name!r}; it has: {have}")
        return Quantity(float(self._args[name]), self.time_unit)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._args:
            return self._args[name]
        if name in self._op.params:
            return None  # an optional param that was not given
        have = ", ".join(self._args) or "none"
        raise AttributeError(f"{self.operation} has no param {name!r}; it has: {have}")
