"""A kernel for unit tests, inside the test's own process.

It speaks the real protocol: every message is turned into JSON and back, checked
against the generated types, and every object goes through headers and segments.
Only the socket is missing, and the services are small numpy versions.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from .. import codes, pxf
from .._version import KERNEL_API
from ..ctx import Params, Wire
from ..errors import Cancelled, FemError, service_error
from ..module import Module, Session, _models
from ..msg import envelope
from ..msg.error import Document as ErrorDocument
from ..services import SERVICES
from ..shm import Segment, SegmentTable
from ..transport import error_object
from ._expr import evaluate
from ._load import load
from .systems import System

#: [runtime] batch_max_entries and [time] max_rejects of the kernel
BATCH_MAX = 256
MAX_REJECTS = 20

#: A residual this much larger than the smallest one ends the kernel's Newton loop.
DIVERGED = 1e10
#: How often its line search halves a step.
HALVINGS = 10


class ProtocolError(AssertionError):
    """A message that the kernel would not accept."""


def _checked(model: Any, data: Any, what: str) -> Any:
    try:
        return model.model_validate(data)
    except ValidationError as e:
        lines = [f"  {'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()]
        raise ProtocolError(f"{what} does not match its schema:\n" + "\n".join(lines)) from None


def _json(data: Any, what: str) -> Any:
    try:
        return json.loads(json.dumps(data, allow_nan=False))
    except (TypeError, ValueError) as e:
        raise ProtocolError(f"{what} is not JSON: {e}") from None


class Outcome(Params):
    """What an operation returned: outputs and plain results as attributes."""

    metrics: dict[str, Any]

    def __init__(self, given: Mapping[str, Any]) -> None:
        super().__init__(given)
        # An output may have the name of a method of dict, such as `values`.
        self.__dict__.update(given)


@dataclass
class Run:
    """The result of :meth:`FakeKernel.integrate`."""

    #: times of the accepted steps, starting with t0
    t: list[float]
    #: the solution at those times
    u: list[np.ndarray]
    #: all state vectors at those times: u, u', ...
    states: list[list[np.ndarray]]
    #: rejected attempts
    rejects: int = 0
    #: the reason, when the module stopped the run
    stopped: str | None = None
    #: metrics of every accepted step
    metrics: list[dict[str, Any]] = field(default_factory=list)

    @property
    def steps(self) -> int:
        """Accepted steps."""
        return len(self.t) - 1


@dataclass
class Replayed:
    """One call that :meth:`FakeKernel.replay` made again."""

    #: its folder
    folder: Path
    #: the operation, or ``configure`` and the like
    name: str
    #: what the module returns now, or None after an error
    result: Outcome | None
    error: BaseException | None
    #: what it returned then
    kept: Outcome | None
    kept_error: dict[str, Any] | None


@dataclass
class _Entry:
    values: dict[str, np.ndarray]
    step: int | None = None
    t: float | None = None


@dataclass
class _History:
    name: str
    size: int
    capacity: int | None
    #: the newest is the last
    entries: list[_Entry] = field(default_factory=list)


class FakeKernel:
    """Runs a module's functions and answers their service calls.

    module: the module object, or the folder with its manifest.
    params: the slot's params, as in the problem file.
    system: what ``core.assemble.*`` assembles; see :mod:`fem_sdk.testing.systems`.
    """

    def __init__(
        self,
        module: Module | str | os.PathLike[str],
        params: Mapping[str, Any] | None = None,
        system: System | None = None,
        *,
        dev: bool = True,
        threads: int = 1,
    ) -> None:
        if not isinstance(module, Module):
            module = load(module)
        module.self_check()
        self.module = module
        self.params = dict(params or {})
        self.system = system
        self.dev = dev
        self.threads = threads
        #: every service call so far, as (name, params)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        #: what the module told about its progress
        self.progress: list[dict[str, Any]] = []
        #: set it to cancel the running call at its next service call
        self.cancel = False
        self.segments = SegmentTable()
        #: solutions given to core.output.emit, as (t, u)
        self.emitted: list[tuple[float, np.ndarray]] = []
        self._answers: dict[str, Any] = {}
        self._cache: dict[str, pxf.PxfObject] = {}
        self._histories: dict[str, _History] = {}
        self._factors: dict[str, np.ndarray] = {}
        self._next = 0
        self._objects: dict[str, pxf.PxfObject] = {}
        self._session: Session | None = None
        self._wire: Wire | None = None

    # ------------------------------------------------------- for tests

    def answer(self, service: str, value: Any) -> None:
        """Answers a service with a value, or with ``value(**params)`` when it is a
        function. Works for core services and for ``ext.*`` services."""
        self._answers[service] = value

    @property
    def state(self) -> dict[str, Any]:
        """The module's ``ctx.state``."""
        return self._start().ctx.state

    def call(self, operation: str, **given: Any) -> Outcome:
        """Runs one operation. Input ports and params go by name::

        k.call("solve", rhs=np.ones(4)).solution
        """
        self._start()
        self._forget()
        op = self._operation(operation)
        ports = {p.name: p for p in op.inputs}
        params: dict[str, Any] = {"operation": operation, "inputs": {}}
        for name, v in given.items():
            port = ports.get(name.removesuffix("_"))
            if port is None and name not in op.params:
                known = ", ".join([*ports, *op.params]) or "none"
                raise TypeError(f"{operation} has no input or param {name!r}; it has: {known}")
            if port is None or not port.object:
                params[name] = v
            elif v is not None:
                items = v if port.list else [v]
                for i, x in enumerate(items):
                    key = f"{port.name}[{i}]" if i else port.name
                    params["inputs"][key] = self._input(port, x)
        times = ("t", "t0", "dt")
        if any(name in params for name in times):
            params["time_unit"] = "1" if self.system is None else self.system.time_units
        return self._run(op, params)

    def _run(self, op: Any, params: dict[str, Any]) -> Outcome:
        result = self._request("run", params)
        objects = {k: self._output(r) for k, r in result["outputs"].items()}
        return self._outcome(op, result, objects)

    def integrate(
        self,
        t_end: float,
        dt0: float,
        u0: Sequence[float],
        v0: Sequence[float] | None = None,
        *,
        t0: float = 0.0,
        outputs: Sequence[float] = (),
    ) -> Run:
        """Runs a time integrator from ``t0`` to ``t_end`` over ``self.system``, the
        way the kernel's time loop does."""
        s = self._system()
        state = [np.array(u0, dtype=float)]
        for i in range(1, s.states):
            state.append(np.array(v0 if i == 1 and v0 is not None else np.zeros(s.size), float))
        if any(len(x) != s.size for x in state):
            raise ValueError(f"the system has {s.size} dofs, u0 has {len(state[0])}")
        self.call(
            "init",
            t0=float(t0),
            t_end=float(t_end),
            dt0=float(dt0),
            system=self._time_system(s),
        )
        exact = (self.module.manifest.capabilities or {}).get("output") == "exact"
        # As in the kernel: times closer than this are the same time.
        tol = 1e-12 * abs(t_end - t0) + 4 * 2.0**-52 * max(abs(t0), abs(t_end))
        times = sorted(x for x in outputs if t0 < x < t_end - tol)
        run = Run([float(t0)], [state[0]], [state])
        t, dt, refused = float(t0), float(dt0), 0
        while t < t_end - tol:
            next_out = next((x for x in times if x > t + tol), t_end)
            before = {k: list(h.entries) for k, h in self._histories.items()}
            p = {"t": t, "dt": dt, "t_next_output": next_out, "t_end": t_end}
            r = self.call("step", state=state, **p)
            step = r.result
            _check_step(step, dt, tol)
            for i, x in enumerate(r.state_new if step["status"] != "rejected" else []):
                if not np.all(np.isfinite(np.asarray(x))):
                    port = f"state_new[{i}]" if i else "state_new"
                    never = " in every entry: was it never written?" if np.isnan(x).all() else ""
                    raise FemError(
                        codes.step.nonfinite,
                        f"the step from t = {t} gave a {port} that is not finite{never}",
                    )
            if step["status"] == "rejected":
                run.rejects += 1
                refused += 1
                self._roll_back(before)
                if refused > MAX_REJECTS:
                    raise FemError(
                        codes.step.rejected_too_often, f"{refused} steps in a row at t = {t}"
                    )
                dt = step["dt_next"]
            else:
                refused = 0
                taken = step.get("dt_taken")
                new = t + (dt if taken is None else taken)
                if new > t_end + tol:
                    raise FemError(codes.step.past_end, f"stepped to t = {new}, past {t_end}")
                if exact and new > next_out + tol:
                    raise FemError(
                        codes.step.output_time_missed, f"stepped from {t} over {next_out}"
                    )
                state = [x.copy() for x in r.state_new]
                if [len(x) for x in state] != [s.size] * s.states:
                    raise FemError(
                        codes.host.port_type, f"a step must return {s.states} vectors of {s.size}"
                    )
                t = new
                run.t.append(t)
                run.u.append(state[0])
                run.states.append(state)
                run.metrics.append(r.metrics)
                dt = step.get("dt_next") or dt
                if step["status"] == "stop":
                    run.stopped = step.get("reason", "")
                    break
        return run

    def replay(self, folder: str | os.PathLike[str]) -> list[Replayed]:
        """Makes the calls of a failed conformance test again, which
        ``fem conform --keep`` left in ``.fem/conformance/failures/``.

        folder: that of the test, or of one of its calls. The calls before that one are
            made too, because the module may remember something of them.

        An error of the module does not end the replay, it is in the result. The
        services answer as usual, so ``system`` and ``answer`` have to be set as the
        test needs them. Reads HDF5 files with h5py.
        """
        given = Path(folder)
        single = (given / "call.json").is_file()
        test = given.resolve().parent if single else given
        calls = sorted(f.parent for f in test.glob("*/call.json"))
        if not calls:
            raise FileNotFoundError(f"no kept calls in {given}")
        if single:
            calls = calls[: [c.name for c in calls].index(given.resolve().name) + 1]
        made = [self._again(c) for c in calls]
        return made[-1:] if single else made

    def _again(self, folder: Path) -> Replayed:
        from ..t0 import read_object

        call = json.loads((folder / "call.json").read_text(encoding="utf-8"))
        method, operation = call["method"], call.get("operation")
        objects: dict[str, dict[str, Any]] = {"inputs": {}, "outputs": {}}
        for side, of in objects.items():
            for file in sorted((folder / side).glob("*.h5")):
                # state_1_.h5 is the port state[1].
                of[re.sub(r"_(\d+)_$", r"[\1]", file.stem)] = read_object(file)
        then = dict(call.get("result") or {})
        kept_error = then.get("error") if set(then) == {"error"} else None
        r = Replayed(folder, operation or method, None, None, None, kept_error)
        try:
            if method == "configure":
                self.params = dict(call["params"])
                if self._session is None:
                    self._start()
                else:
                    self._request("configure", self.params)
                r.result = r.kept = Outcome({})
                return r
            if method == "shutdown":
                self.shutdown()
                return r
            self._start()
            self._forget()
            if operation is None:
                if method != "initialize":
                    r.result = Outcome(self._request(method, dict(call["params"])))
                    r.kept = None if kept_error else Outcome(then)
                return r
            op = self._operation(operation)
            if kept_error is None:
                r.kept = self._outcome(op, then, objects["outputs"])
            assert self._wire is not None
            inputs = {k: self._wire.put(o) for k, o in objects["inputs"].items()}
            r.result = self._run(op, {**call["params"], "operation": operation, "inputs": inputs})
        except (Exception, Cancelled) as e:  # noqa: BLE001 (the result has it)
            r.error = e
        return r

    def shutdown(self) -> None:
        """Ends the module, as the kernel does after a run."""
        if self._session is not None:
            self._request("shutdown", {})
            self._session = None

    # ------------------------------------------------- the kernel's side

    def _start(self) -> Session:
        if self._session is None:
            self._session = Session(self.module, self, "fake")
            self._wire = Wire(_Own(self), self._session.ctx.log)
            hello = {
                "kernel_api": KERNEL_API,
                "pxf": ["1.0"],
                "interfaces": {self.module.type: ["1.0"]},
                "transports": ["shm", "file"],
                "host": {"os": sys.platform, "threads": self.threads, "run_id": "fake"},
                "module": self.module.id,
                "instance": self.module.type,
                "threads": self.threads,
                "dev": self.dev,
            }
            r = self._request("initialize", hello)
            _checked(envelope.InitializeResult, r, "the answer to initialize")
            self._request("configure", self.params)
        return self._session

    def _operation(self, name: str) -> Any:
        ops = self.module.interface.OPERATIONS
        if name in ops:
            return ops[name]
        if name in self.module._hooked:
            from ..hooks import HOOKS

            return HOOKS[name]
        if name in self.module._provided:
            from ..module import _service_operation

            return _service_operation(self.module._provided[name])
        raise TypeError(f"a {self.module.type} module has no operation {name!r}")

    def _request(self, method: str, params: dict[str, Any]) -> Any:
        """One request to the module, through JSON both ways."""
        assert self._session is not None
        msg = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        msg = _json(msg, method)
        _checked(envelope.Document, msg, method)
        try:
            result = self._session.handle(method, msg["params"])
        except ProtocolError:
            raise
        except (FemError, Cancelled) as e:
            _checked(ErrorDocument, _json(e.to_object(), "the error"), "the error")
            raise
        except Exception as e:
            _checked(ErrorDocument, _json(error_object(e), "the error"), "the error")
            raise
        result = _json(result, f"the result of {method}")
        own = self.module.interface.OPERATIONS
        if method == "run" and params["operation"] in own:
            model = _models(self.module.type)[params["operation"]][1]
            _checked(model, result, f"the result of {params['operation']}")
        return result

    def _forget(self) -> None:
        """The objects and memory of the last call are gone, as in the kernel."""
        self._objects.clear()
        for s in self.segments:
            self.segments.closed(s.name)

    def _input(self, port: Any, v: Any) -> dict[str, Any]:
        assert self._wire is not None
        if not isinstance(v, pxf.PxfObject):
            v = pxf.coerce(port.types[0], v)
        if port.types[0] in pxf.BY_TYPE and v.TYPE not in port.types:
            raise TypeError(f"input {port.name} wants {' or '.join(port.types)}, got {v.TYPE}")
        return self._wire.put(v)

    def _output(self, r: Mapping[str, Any]) -> pxf.PxfObject:
        assert self._wire is not None
        if "header" in r:
            o = self._wire.object(r["header"])
        else:
            o = self._objects[r["ref"]]
        pxf.check(o)
        for path, a in o.arrays.items():  # the test may keep it
            o.arrays[path] = a.copy()
        o.header = o.ref = None
        return o

    @staticmethod
    def _outcome(op: Any, result: Mapping[str, Any], objects: Mapping[str, Any]) -> Outcome:
        """The plain results and the objects of an operation by output."""
        out: dict[str, Any] = {}
        for p in op.outputs:
            if not p.object:
                if p.name in result:
                    out[p.name] = result[p.name]
            elif p.list:
                out[p.name] = [o for k, o in objects.items() if k.partition("[")[0] == p.name]
            elif p.name in objects:
                out[p.name] = objects[p.name]
        o = Outcome(out)
        o.metrics = result.get("metrics", {})
        return o

    # What the module's side calls (`ctx.Link`).

    @property
    def cancelled(self) -> bool:
        return self.cancel

    def notify(self, method: str, params: Mapping[str, Any]) -> None:
        given: dict[str, Any] = _json(params, method)
        if method == "progress":
            _checked(envelope.ProgressParams, given, method)
            self.progress.append(given)

    def request(self, method: str, params: Mapping[str, Any]) -> Any:
        if self.cancelled:
            raise Cancelled()
        given: dict[str, Any] = _json(params, method)
        if method == "core.memory.alloc":
            size = np.dtype(given.get("dtype", "f8")).itemsize * math.prod(given.get("shape", [0]))
            return self.allocate(given["bytes"] or size)
        if method == "batch":
            return self._batch(given)
        try:
            return self._expose(self._service(method, given))
        except FemError as e:
            raise service_error(self._wrapped(method, e)) from None

    @staticmethod
    def _wrapped(method: str, e: FemError) -> dict[str, Any]:
        return {
            "code": "host.service_failed",
            "category": e.category,
            "message": f"{method} failed: {e.message}",
            "cause": e.to_object(),
        }

    def allocate(self, nbytes: int) -> dict[str, Any]:
        """New memory."""
        self._next += 1
        name = f"fem-{self._next:x}"
        self.segments.add(Segment.private(name, nbytes))
        return {"segment": name, "offset": 0, "len": nbytes}

    def _batch(self, params: dict[str, Any]) -> dict[str, Any]:
        _checked(envelope.BatchParams, params, "the batch")
        entries = params["requests"]
        if len(entries) > BATCH_MAX:
            e = FemError(codes.batch.too_many, f"{len(entries)} entries, at most {BATCH_MAX}")
            raise service_error(e.to_object())
        made: dict[str, str] = {}
        used: set[str] = set()

        def resolve(v: Any) -> Any:
            if isinstance(v, dict):
                if set(v) == {"$ref"}:
                    if v["$ref"] not in made:
                        raise FemError(codes.batch.bad_ref, f"no earlier entry {v['$ref']}")
                    used.add(v["$ref"])
                    return made[v["$ref"]]
                return {k: resolve(x) for k, x in v.items()}
            return [resolve(x) for x in v] if isinstance(v, list) else v

        results: list[dict[str, Any]] = []
        failed = False
        for entry in entries:
            if failed:
                results.append({"id": entry["id"], "status": "skipped"})
                continue
            try:
                r = self._service(entry["method"], resolve(entry.get("params", {})))
            except FemError as e:
                failed = True
                error = self._wrapped(entry["method"], e)
                results.append({"id": entry["id"], "status": "error", "error": error})
                continue
            if isinstance(r, dict) and ("ref" in r or "handle" in r):
                made[entry["id"]] = r.get("ref") or r["handle"]
            results.append({"id": entry["id"], "status": "ok", "result": r})
        for x, entry in zip(results, entries):
            if x["status"] == "ok" and (entry.get("keep") or entry["id"] not in used):
                x["result"] = self._expose(x["result"])
        return {"results": results}

    def _service(self, method: str, params: dict[str, Any]) -> Any:
        svc = SERVICES.get(method)
        params = self._intern(params)
        if svc is not None:
            _checked(svc.params, params, method)
        allowed = method in ("core.log.message", "core.log.progress")
        requires = self.module.manifest.requires
        if not allowed and method not in ((requires.services if requires else None) or {}):
            raise FemError(
                codes.host.service_missing,
                f"{method} is not in [requires.services] of the manifest",
                hint=f'add "{method}" = "^1"',
            )
        self.calls.append((method, params))
        args = self._load(params)
        if method in self._answers:
            a = self._answers[method]
            r = a(**args) if callable(a) else a
        else:
            fn = getattr(self, "_" + method.replace(".", "_"), None)
            if fn is None:
                raise FemError(
                    codes.host.service_missing,
                    f"FakeKernel has no {method}; give it one with k.answer({method!r}, ...)",
                )
            names = inspect.signature(fn).parameters
            r = fn(**{(f"{k}_" if f"{k}_" in names else k): v for k, v in args.items()})
        r = self._store(r, svc)
        if svc is not None:
            _checked(svc.result, r, f"the answer to {method}")
        return r

    def _intern(self, v: Any) -> Any:
        """Inline objects become ``obj:<n>``, as in the kernel."""
        if isinstance(v, dict):
            if "header" in v:
                assert self._wire is not None
                o = self._wire.object(v["header"])
                pxf.check(o)
                return self._keep(o)
            return {k: self._intern(x) for k, x in v.items()}
        return [self._intern(x) for x in v] if isinstance(v, list) else v

    def _keep(self, o: pxf.PxfObject) -> str:
        self._next += 1
        name = f"obj:{self._next}"
        self._objects[name] = o
        return name

    def _load(self, v: Any) -> Any:
        """``obj:<n>`` as numpy arrays and objects."""
        if isinstance(v, str) and v.startswith("obj:"):
            if v not in self._objects:
                raise FemError(codes.batch.bad_ref, f"no object {v}")
            return pxf.plain(self._objects[v])
        if isinstance(v, dict):
            return {k: self._load(x) for k, x in v.items()}
        return [self._load(x) for x in v] if isinstance(v, list) else v

    def _store(self, r: Any, svc: Any) -> Any:
        """A Python answer as the service's result."""
        if svc is None:  # an extension service: objects may be anywhere
            if isinstance(r, (np.ndarray, pxf.PxfObject)):
                return {"ref": self._keep(self._object(r, "Vector"))}
            if isinstance(r, dict):
                return {
                    k: self._store(v, None) if isinstance(v, (np.ndarray, pxf.PxfObject)) else v
                    for k, v in r.items()
                }
            return r
        extra = {}
        if isinstance(r, tuple):
            r, extra = r
        if svc.answer == "nothing":
            return {}
        if svc.answer == "maybe_object":
            return {"hit": False} if r is None else {"hit": True, "ref": self._keep(r)}
        if svc.answer == "object":
            if isinstance(r, dict):
                return r
            kind = "Vector" if isinstance(r, np.ndarray) and r.ndim == 1 else "CsrMatrix"
            return {"ref": self._keep(self._object(r, kind)), **extra}
        if svc.answer == "scalar":
            return {"value": float(r)}
        if svc.answer == "flag":
            return {next(iter(svc.result.model_fields)): bool(r)}
        if svc.answer == "numbers":
            return {"values": [float(x) for x in np.atleast_1d(r)]}
        if svc.answer == "handle":
            return {"handle": r}
        return r

    def _object(self, r: Any, kind: str) -> pxf.PxfObject:
        if isinstance(r, pxf.PxfObject):
            return r
        if kind == "CsrMatrix" and isinstance(r, np.ndarray):
            return _csr(r)
        return pxf.coerce(kind, r)

    def _expose(self, r: Any) -> Any:
        """Adds the header to every object of a result."""
        if isinstance(r, list):
            return [self._expose(v) for v in r]
        if not isinstance(r, dict):
            return r
        r = {k: self._expose(v) for k, v in r.items()}
        ref = r.get("ref")
        if isinstance(ref, str) and ref in self._objects:
            assert self._wire is not None
            o = self._objects[ref]
            r.update(self._wire.put(o))
            r.pop("schema", None)
        return r

    # ---------------------------------------------------------- services

    def _system(self) -> System:
        if self.system is None:
            raise ValueError("set FakeKernel.system first, for example systems.scalar_decay()")
        return self.system

    def _time_system(self, s: System) -> pxf.PxfObject:
        names = list(s.operators)
        varying = any(callable(v) for v in s.constraints.values())
        meta: dict[str, Any] = {
            "atoms": [{"order": o, "matrix": n} for o, n in zip(s.orders, names)],
            "densities": [],
            "classical": s.classical,
            "max_order": s.orders[0],
            "initial": s.states,
            "field_split": [{"field": "u", "start": 0, "size": s.size, "units": s.units}],
            "constraints": {"constrained": len(s.constraints), "time_varying": varying},
        }
        if s.rhs is not None:
            meta["force"] = {"nonlinear": s.jacobian is not None}
        return pxf.BY_TYPE["TimeSystem"](meta=meta)

    def _fold(self, a: np.ndarray) -> np.ndarray:
        """Constrained dofs: identity rows and columns in matrices, 0 in vectors."""
        fixed = list(self._system().constraints)
        a = a.copy()
        a[fixed] = 0.0
        if a.ndim == 2:
            a[:, fixed] = 0.0
            a[fixed, fixed] = 1.0
        return a

    def _matrix(self, op: Any) -> np.ndarray:
        if isinstance(op, pxf.CsrMatrix):
            return op.to_dense()
        ops = self._system().operators
        if op not in ops:
            raise FemError(codes.plan.time_system, f"no operator {op!r}; there are {list(ops)}")
        return ops[op]

    def _core_assemble_matrix(
        self, op: Any, t: float = 0.0, constraints: str = "homogeneous", u: Any = None
    ) -> Any:
        a = self._matrix(op)
        return a if constraints == "none" else self._fold(a)

    def _core_assemble_combination(self, terms: Any, mode: str = "matrix", x: Any = None) -> Any:
        a: Any = sum(c * self._matrix(op) for c, op in terms)
        if mode == "action":
            if x is None:
                raise FemError(codes.batch.type_mismatch, "mode = action needs x")
            return self._fold(a @ x)
        return self._fold(a)

    def _core_assemble_action(self, op: Any, x: Any, scale: float = 1.0) -> Any:
        return self._fold(scale * (self._matrix(op) @ x))

    def _time(self, method: str, t: float | None) -> float:
        """The time a service works at, which has no default when time runs."""
        if t is None and self.system is not None and self.system.orders[0] > 0:
            raise FemError(
                codes.batch.type_mismatch,
                f"{method} needs a time in a problem with [time]: give t, such as t + dt "
                "for the end of the step",
            )
        return 0.0 if t is None else t

    def _core_assemble_force(
        self, t: float | None = None, u: Any = None, constraints: str = "homogeneous"
    ) -> Any:
        s = self._system()
        t = self._time("core.assemble.force", t)
        at = np.zeros(s.size) if u is None else u
        r = np.zeros(s.size) if s.rhs is None else np.asarray(s.rhs(t, at), float).reshape(-1)
        r = -r  # the force is minus the rest of the left side
        return r if constraints == "none" else self._fold(r)

    def _core_assemble_jacobian(
        self, u: Any, t: float | None = None, mode: str = "matrix", v: Any = None
    ) -> Any:
        s = self._system()
        t = self._time("core.assemble.jacobian", t)
        zero = np.zeros((s.size, s.size))
        j = zero if s.jacobian is None else np.atleast_2d(np.asarray(s.jacobian(t, u), float))
        return self._fold(j @ v) if mode == "action" else self._fold(j)

    def _core_assemble_lumped(self, op: Any, method: str = "row_sum") -> Any:
        a = self._matrix(op)
        if method == "hrz":
            d = np.diag(a)
            return d * (a.sum() / d.sum())
        return self._fold(a).sum(axis=1)

    def _core_assemble_term(
        self,
        term: str,
        coefficients: Mapping[str, Any] | None = None,
        out: str = "matrix",
        t: float | None = None,
    ) -> Any:
        known = {re.sub(r"\s", "", k): v for k, v in self._system().terms.items()}
        a = known.get(re.sub(r"\s", "", term))
        if a is None:
            raise FemError(
                codes.form.parse,
                f"System.terms has no {term!r}; it has: {', '.join(known) or 'none'}",
            )
        if callable(a):
            given = dict(coefficients or {})
            if t is not None and "t" in inspect.signature(a).parameters:
                given["t"] = t
            a = a(**given)
        a = np.asarray(a, dtype=float)
        if a.ndim != (2 if out == "matrix" else 1):
            raise FemError(codes.batch.type_mismatch, f"{term!r} is not a {out}")
        return self._fold(a)

    def _core_form_eval(
        self,
        expr: str,
        at: Any = None,
        of: str | None = None,
        t: float | None = None,
        vars: Mapping[str, Any] | None = None,
    ) -> Any:
        given = {} if of is None else {of: np.asarray(at, dtype=float)}
        given.update({k: np.asarray(v, dtype=float) for k, v in (vars or {}).items()})
        n = max((len(v) for v in given.values()), default=1)
        for name, v in given.items():
            if len(v) not in (1, n):
                raise FemError(
                    codes.batch.type_mismatch, f"{name} has {len(v)} values, others have {n}"
                )

        def missing(name: str) -> Any:
            def fail() -> Any:
                what = "the time: give t" if name == "t" else f"{name}: give its values in vars"
                raise FemError(codes.batch.type_mismatch, f'"{expr}" depends on {what}')

            return fail

        names: dict[str, Any] = {x: missing(x) for x in ("x", "y", "z", "t")}
        if t is not None:
            names["t"] = np.float64(t)
        names.update({k: given[k] for k in ("x", "y", "z") if k in given})
        known = {} if self.system is None else self.system.coefficients
        for name, c in known.items():
            if isinstance(c, str):
                at_ = dict(names)
                names[name] = lambda c=c, at_=at_: evaluate(c, at_)
            else:
                names[name] = np.float64(c)
        names.update(given)
        return np.broadcast_to(evaluate(expr, names), (n,))

    def _core_nonlinear_solve(
        self,
        u: Any,
        t: float | None = None,
        atol: float = 0.0,
        rtol: float = 1e-10,
        terms: Any = None,
        b: Any = None,
        max_iterations: int = 25,
        allow_failure: bool = False,
        line_search: bool = False,
        jacobian_every: int = 1,
        out: Any = None,
        slot: str = "default",
    ) -> Any:
        s = self._system()
        transient = s.orders[0] > 0
        if transient and terms is None and b is None:
            raise FemError(
                codes.batch.type_mismatch,
                "with time derivatives core.nonlinear.solve needs terms and b",
            )
        if not transient and not (terms is None and b is None):
            raise FemError(
                codes.batch.type_mismatch, "terms and b are for problems with time derivatives"
            )
        t = self._time("core.nonlinear.solve", t)
        terms = ([] if terms is None else terms) if transient else [(1.0, "K")]
        linear = sum((c * self._matrix(op) for c, op in terms), np.zeros((s.size, s.size)))
        known = np.zeros(s.size) if b is None else b
        free = self._free(s.size)

        def residual(x: np.ndarray) -> tuple[np.ndarray, float]:
            r = linear @ x + known - self._core_assemble_force(t, x, "none")
            return r, float(np.linalg.norm(r[free]))

        x = self._core_constraints_apply(u, t)
        r, norm = residual(x)
        norms, j = [norm], None
        # Numbers as large as those of b cancel; no less than their round-off is left.
        enough = max(atol + rtol * norm, 1e-14 * float(np.linalg.norm(known[free])))
        while not (norm <= enough or (len(norms) > 1 and norm == 0.0)):
            k = len(norms) - 1
            if k >= 3 and norm <= 1e-6 * norms[0] and norm > 0.5 * norms[-4]:
                break  # round-off keeps it there
            if k == max_iterations:
                if not allow_failure:
                    raise FemError(
                        codes.nonlinear.not_converged,
                        f"Newton did not converge in {k} iterations: the residual went from "
                        f"{norms[0]:.1e} to {norm:.1e}",
                        hint="allow_failure = True returns the last one, with "
                        'info["converged"] False',
                    )
                return x, {"converged": False, "iterations": k, "residuals": norms}
            if j is None or k % jacobian_every == 0:
                j = linear if s.jacobian is None else linear + np.atleast_2d(s.jacobian(t, x))
            step = self._core_linalg_solve(np.where(free, -r, 0.0), _csr(self._fold(j)))[0]
            old, w = x, 1.0
            x = self._core_constraints_apply(old + step, t)
            r, norm = residual(x)
            # Smaller by a little, for the length of the step (Armijo).
            for _ in range(HALVINGS if line_search else 0):
                good = norm <= (1.0 - 1e-4 * w) * norms[-1]
                if good or norm <= enough:
                    break
                w *= 0.5
                x2 = self._core_constraints_apply(old + w * step, t)
                r2, norm2 = residual(x2)
                if not norm <= norm2:
                    x, r, norm = x2, r2, norm2
            least = min(norms)
            norms.append(norm)
            if not np.isfinite(norm) or (norm > DIVERGED * least and norm > atol and least > 0):
                raise FemError(
                    codes.nonlinear.diverged,
                    f"Newton diverged in iteration {k + 1}: the residual went from "
                    f"{least:.1e} to {norm:.1e}",
                )
        return x, {"converged": True, "iterations": len(norms) - 1, "residuals": norms}

    def _core_vector_combine(self, terms: Any, out: Any = None) -> Any:
        if len({len(x) for _, x in terms}) != 1:
            raise FemError(codes.batch.type_mismatch, "vectors of different lengths")
        return sum(c * x for c, x in terms)

    def _free(self, n: int) -> np.ndarray:
        free = np.ones(n, dtype=bool)
        if self.system is not None:
            free[[i for i in self.system.constraints if i < n]] = False
        return free

    def _core_vector_dot(self, x: Any, y: Any) -> float:
        free = self._free(len(x))
        return float(x[free] @ y[free])

    def _core_vector_norm(
        self,
        x: Any,
        kind: str = "l2",
        rtol: float = 0.0,
        atol: float = 0.0,
        ref: Any = None,
        atol_dofs: Any = None,
        rtol_dofs: Any = None,
    ) -> float:
        free = self._free(len(x))
        v = x[free]
        if kind == "max":
            return float(np.abs(v).max(initial=0.0))
        if kind == "wrms":
            r = np.zeros(len(x)) if ref is None else ref
            a = atol if atol_dofs is None else atol_dofs[free]
            w = a + (rtol if rtol_dofs is None else rtol_dofs[free]) * np.abs(r[free])
            q = np.divide(v, w, out=v.copy(), where=w > 0)
            return float(np.sqrt((q @ q) / max(len(q), 1)))
        return float(np.sqrt(v @ v))

    def _core_linalg_factorize(self, a: Any, slot: str = "default") -> str:
        return self._handle(self._factors, a.to_dense())

    def _handle(self, table: dict[str, Any], value: Any) -> str:
        self._next += 1
        table[f"h:{self._next}"] = value
        return f"h:{self._next}"

    def _core_linalg_solve(
        self,
        b: Any,
        a: Any = None,
        handle: str | None = None,
        slot: str = "default",
        x0: Any = None,
        out: Any = None,
    ) -> Any:
        if handle is None and a is None:
            raise FemError(codes.batch.type_mismatch, "core.linalg.solve needs a or handle")
        m = self._known(self._factors, handle) if a is None else a.to_dense()
        try:
            x = np.linalg.solve(m, b)
        except np.linalg.LinAlgError as e:
            raise FemError(codes.linalg.singular, str(e)) from None
        return x, {"report": {"converged": True, "iterations": 1, "method": "numpy"}}

    def _core_linalg_matvec(self, a: Any, x: Any) -> Any:
        return a @ x

    def _core_linalg_eigen(
        self,
        a: Any,
        nev: int,
        b: Any = None,
        which: str = "smallest",
        target: float = 0.0,
        slot: str = "default",
    ) -> Any:
        m = a.to_dense()
        if b is not None:
            m = np.linalg.solve(b.to_dense(), m)
        w, v = np.linalg.eig(m)
        key = {"smallest": np.abs(w), "largest": -np.abs(w), "target": np.abs(w - target)}[which]
        take = np.argsort(key, kind="stable")[:nev]
        arrays = {"values": w[take].astype(complex), "vectors": v[:, take].astype(complex)}
        units = {"values": "1", "vectors": "1"}
        return pxf.BY_TYPE["EigenResult"](arrays, {"nev": len(take)}, units)

    def _value(self, v: Any, t: float, derivative: int) -> float:
        if not callable(v):
            return 0.0 if derivative else float(v)
        if derivative == 0:
            return float(v(t))
        h = 1e-4
        if derivative == 1:
            return float((v(t + h) - v(t - h)) / (2 * h))
        return float((v(t + h) - 2 * v(t) + v(t - h)) / h**2)

    def _core_constraints_apply(
        self,
        x: Any,
        t: float | None = None,
        derivative: int = 0,
        homogeneous: bool = False,
        out: Any = None,
    ) -> Any:
        t = 0.0 if homogeneous else self._time("core.constraints.apply", t)
        y = np.array(x)
        for dof, v in self._system().constraints.items():
            y[dof] = 0.0 if homogeneous else self._value(v, t, derivative)
        return y

    def _core_constraints_values(self, t: float | None = None, derivative: int = 0) -> Any:
        t = self._time("core.constraints.values", t)
        c = sorted(self._system().constraints.items())
        dofs = pxf.Vector(np.array([d for d, _ in c], dtype=float), units="1")
        values = np.array([self._value(v, t, derivative) for _, v in c])
        return values, {"dofs": self._keep(dofs)}

    def _known(self, table: dict[str, Any], handle: Any) -> Any:
        if handle not in table:
            raise FemError(codes.batch.bad_ref, f"no handle {handle}")
        return table[handle]

    def _core_history_open(
        self, name: str, capacity: int | None = None, len_: int | None = None
    ) -> str:
        for h, s in self._histories.items():
            if s.name == name:
                return h
        size = self._system().size if len_ is None else len_
        return self._handle(self._histories, _History(name, size, capacity))

    def _history(self, handle: str) -> _History:
        if handle not in self._histories:
            raise FemError(codes.store.history_unknown, f"no history {handle}")
        return self._histories[handle]

    def _core_history_append(
        self,
        handle: str,
        x: Any = None,
        step: int | None = None,
        t: float | None = None,
        values: Mapping[str, Any] | None = None,
    ) -> None:
        h = self._history(handle)
        entry = {"x": x} if values is None else dict(values)
        if (x is None) == (values is None) or not entry:
            raise FemError(codes.schema_.invalid, "an entry is x or values, one of them")
        if h.entries and list(h.entries[-1].values) != list(entry):
            names = ", ".join(h.entries[-1].values)
            raise FemError(codes.store.history_shape, f"the entries of {h.name} hold {names}")
        for v in entry.values():
            if len(v) != h.size:
                raise FemError(
                    codes.store.history_shape, f"{len(v)} values, the history has {h.size}"
                )
        if h.capacity is not None and len(h.entries) >= h.capacity:
            raise FemError(codes.store.history_full, f"{h.name} holds {h.capacity} entries")
        h.entries.append(_Entry({k: np.array(v) for k, v in entry.items()}, step, t))

    def _core_history_read(
        self, handle: str, k: int, count: int = 1, names: Any = None
    ) -> dict[str, Any]:
        h = self._history(handle)
        if k + count > len(h.entries):
            raise FemError(codes.store.history_range, f"entry {k + count - 1} of {len(h.entries)}")
        out = []
        for i in range(k, k + count):  # 0 is the newest
            e = h.entries[-1 - i]
            given = list(e.values) if names is None else names
            one: dict[str, Any] = {"k": i, "values": {n: self._part(e, n) for n in given}}
            one.update({n: v for n, v in (("step", e.step), ("t", e.t)) if v is not None})
            out.append(one)
        first = next(iter(out[0]["values"].values()))
        return {"ref": first["ref"], "entries": out}

    def _part(self, e: _Entry, name: str) -> dict[str, Any]:
        if name not in e.values:
            raise FemError(codes.store.history_unknown, f"the entries hold no {name!r}")
        return {"ref": self._keep(pxf.coerce("Vector", e.values[name]))}

    def _core_history_combine(
        self,
        handle: str,
        weights: Any,
        first: int = 0,
        name: str | None = None,
        sum: str = "kahan",
    ) -> Any:
        h = self._history(handle)
        if first + len(weights) > len(h.entries):
            raise FemError(
                codes.store.history_range,
                f"{len(weights)} weights from entry {first}, {len(h.entries)} entries",
            )
        y = np.zeros(h.size)
        for i, w in enumerate(weights, first):
            e = h.entries[-1 - i]
            y += w * e.values[name or next(iter(e.values))]
        return y

    def _core_history_drop_oldest(self, handle: str, n: int) -> None:
        del self._history(handle).entries[:n]

    def _core_history_drop_newest(self, handle: str, n: int) -> None:
        entries = self._history(handle).entries
        del entries[len(entries) - n :]

    def _core_history_info(self, handle: str) -> Any:
        h = self._history(handle)
        n = len(h.entries)
        return {"entries": n, "len": h.size, "bytes_ram": 8 * n * h.size, "bytes_disk": 0}

    def _core_history_times(self, handle: str) -> Any:
        newest = self._history(handle).entries[::-1]
        return {
            "times": [0.0 if e.t is None else e.t for e in newest],
            "steps": [e.step or 0 for e in newest],
        }

    def _core_history_close(self, handle: str) -> None:
        self._history(handle)
        del self._histories[handle]

    def _roll_back(self, before: dict[str, list[_Entry]]) -> None:
        """A rejected step leaves no trace in the histories (D-099)."""
        for name, h in self._histories.items():
            h.entries = before.get(name, [])

    def _core_cache_put(self, key: Any, x: Any) -> bool:
        name = json.dumps(key, sort_keys=True)
        if name in self._cache:
            return False  # as in the kernel, what is there stays
        o = x if isinstance(x, pxf.PxfObject) else pxf.coerce("Array", x)
        arrays = {k: a.copy() for k, a in o.arrays.items()}
        o = pxf.PxfObject._received(
            arrays, dict(o.units), {"type": o.TYPE, "meta": o.meta}, None, {}
        )
        o.header = None
        self._cache[name] = o
        return True

    def _core_cache_get(self, key: Any) -> Any:
        return self._cache.get(json.dumps(key, sort_keys=True))

    def _core_output_emit(self, u: Any, t: float | None = None, **_: Any) -> None:
        m = self.module.manifest
        if self.module.type != "monolithic" and not (m.capabilities or {}).get("span"):
            raise FemError(
                codes.batch.type_mismatch,
                "core.output.emit is for a module that replaces the solve, one of type "
                "monolithic or with a span: the kernel writes the outputs of the steps itself",
            )
        t = self._time("core.output.emit", t)
        if self.emitted and not t > self.emitted[-1][0]:
            raise FemError(
                codes.batch.type_mismatch,
                f"core.output.emit at t = {t} after one at t = {self.emitted[-1][0]}: "
                "the times must increase",
            )
        self.emitted.append((t, np.array(u)))

    def _core_log_message(self, message: str, level: str = "info") -> None:
        self.progress.append({"message": message})

    def _core_log_progress(self, fraction: float, message: str = "") -> None:
        self.progress.append({"fraction": fraction, "message": message})


def _check_step(step: Mapping[str, Any], dt: float, tol: float) -> None:
    """The sizes in the answer of a step, as the kernel checks them."""
    status = step["status"]

    def good(name: str, least: float, most: float) -> bool:
        x = step.get(name)
        return x is not None and least <= x <= most and np.isfinite(x)

    tiny = 5e-324
    if status != "stop" and not good("dt_next", tiny, np.inf):
        raise FemError(
            codes.step.bad_status,
            f"step returned {status}, and dt_next = {step.get('dt_next')}: give the size of "
            "the next step, above zero",
        )
    given = status == "accepted" or (status == "stop" and step.get("dt_taken") is not None)
    least = tiny if status == "accepted" else 0.0
    if given and not good("dt_taken", least, dt * (1 + 1e-9) + tol):
        raise FemError(
            codes.step.bad_status,
            f"step returned {status}, and dt_taken = {step.get('dt_taken')}: give the size of "
            f"the step it took, above zero and at most dt = {dt}",
        )


class _Own:
    """The kernel's own access to the memory it shares with the module."""

    def __init__(self, kernel: FakeKernel) -> None:
        self.segments = kernel.segments
        self._kernel = kernel

    cancelled = False

    def request(self, method: str, params: Mapping[str, Any]) -> Any:
        return self._kernel.allocate(params["bytes"])

    def notify(self, method: str, params: Mapping[str, Any]) -> None:
        pass


def _csr(a: np.ndarray) -> pxf.CsrMatrix:
    """A dense matrix as CSR, with the zeros left out."""
    rows, cols = np.nonzero(a)
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=len(a)))])
    return pxf.CsrMatrix.build(indptr, cols, a[rows, cols], a.shape)
