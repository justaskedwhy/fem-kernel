"""A module: its manifest, its functions, and the loop that answers the kernel."""

from __future__ import annotations

import base64
import faulthandler
import gc
import math
import os
import signal
import sys
import threading
import weakref
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TypeVar

from pydantic import ValidationError

from . import _state, codes, logs, pxf
from ._params import check_params
from ._version import KERNEL_API, SDK_VERSION
from .ctx import Call, Ctx, Link, Params
from .errors import FemError, UnknownMethod
from .hooks import HOOKS
from .interfaces import BY_TYPE, Interface
from .interfaces._base import Operation, Port
from .msg import manifest as manifest_types
from .msg._base import StepResult
from .shm import root

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

F = TypeVar("F", bound=Callable[..., Any])

MANIFEST = "fem-module.toml"
_LIFECYCLE = ("configure", "shutdown", "checkpoint", "restore")


def _find_manifest(path: str | os.PathLike[str]) -> Path:
    p = Path(path).resolve()
    if p.is_file() and p.suffix == ".toml":
        return p
    start = p if p.is_dir() else p.parent
    # Next to the file or in a folder above it: src/ layouts are three deep.
    folders = [start, *start.parents][:4]
    if root := os.environ.get("FEM_MODULE_ROOT"):
        folders.append(Path(root))  # the package is installed somewhere else
    for d in folders:
        if (d / MANIFEST).is_file():
            return d / MANIFEST
    raise FemError(codes.host.manifest, f"no {MANIFEST} next to {p} or in the folders above it")


def read_manifest(path: Path) -> manifest_types.Manifest:
    """Reads and checks a ``fem-module.toml``."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise FemError(codes.schema_.syntax, f"{path}: {e}") from None
    try:
        return manifest_types.Manifest.model_validate(data)
    except ValidationError as e:
        lines = [f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()]
        raise FemError(codes.host.manifest, f"{path}: " + "; ".join(lines)) from None


class _Provider(Interface):
    """Modules that fill no stage and only provide hooks and services (D-145)."""

    INTERFACE = "provider/1.0"
    TYPE = "provider"


class Module:
    """One FEM module.

    ::

        mod = Module.from_manifest(__file__)

        @mod.step
        def step(ctx, call): ...

        if __name__ == "__main__":
            mod.serve()

    Besides the lifecycle decorators below it has one decorator per operation of
    the interface its manifest names, and no others.
    """

    def __init__(self, manifest: manifest_types.Manifest, root: Path | None = None) -> None:
        self.manifest = manifest
        self.root = root
        self.id = manifest.module.id
        self.type = manifest.module.type
        self.interface = BY_TYPE.get(self.type, _Provider)()
        self.interface.handlers = {}
        self._lifecycle: dict[str, Callable[..., Any]] = {}
        self._services: dict[str, Callable[..., Any]] = {}
        provides = manifest.provides
        self._provided = {s.name: s for s in (provides.service if provides else None) or []}
        self._hooks: dict[str, Callable[..., Any]] = {}
        self._hooked = [h.name for h in (provides.hook if provides else None) or []]

    @classmethod
    def from_manifest(cls, path: str | os.PathLike[str]) -> Module:
        """Reads ``fem-module.toml`` next to ``path`` or in a folder above it.
        ``path`` is normally ``__file__``."""
        p = _find_manifest(path)
        return cls(read_manifest(p), p.parent)

    # ---------------------------------------------------- decorators

    def configure(self, fn: F) -> F:
        """``fn(ctx, params)``, once before the first call."""
        return self._on("configure", fn)

    def shutdown(self, fn: F) -> F:
        """``fn(ctx)``, before the process ends."""
        return self._on("shutdown", fn)

    def checkpoint(self, fn: F) -> F:
        """``fn(ctx)`` returns what ``fem run --resume`` needs of ``ctx.state``: numbers,
        text, numpy arrays, bytes, or lists, tuples and dicts of them (D-035)."""
        return self._on("checkpoint", fn)

    def restore(self, fn: F) -> F:
        """``fn(ctx, data)`` gets back what ``checkpoint`` returned, after ``init``."""
        return self._on("restore", fn)

    def service(self, name: str) -> Callable[[F], F]:
        """``@mod.service("ext.<module id>.<object>.<verb>")``: a service of the
        manifest's ``[[provides.service]]`` (D-029)."""
        if name not in self._provided:
            have = ", ".join(self._provided) or "none"
            raise ValueError(f"the manifest provides no service {name!r}; it provides: {have}")

        def add(fn: F) -> F:
            self._services[name] = fn
            return fn

        return add

    def hook(self, name: str) -> Callable[[F], F]:
        """``@mod.hook("output.interpolate")``: answers a hook of the kernel that the
        manifest names in ``[[provides.hook]]`` (D-145). ``fn(ctx, call)`` has the
        params and inputs that ``fem keys hooks`` lists."""
        if name not in self._hooked or name not in HOOKS:
            have = ", ".join(self._hooked) or "none"
            raise ValueError(f"the manifest provides no hook {name!r}; it provides: {have}")

        def add(fn: F) -> F:
            self._hooks[name] = fn
            return fn

        return add

    def _on(self, name: str, fn: F) -> F:
        if name in self._lifecycle:
            raise ValueError(f"@mod.{name} is used twice")
        self._lifecycle[name] = fn
        return fn

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name == "interface":
            raise AttributeError(name)
        if name in self.interface.OPERATIONS:
            return getattr(self.interface, name)
        have = ", ".join([*self.interface.OPERATIONS, *_LIFECYCLE, "service", "hook"])
        raise AttributeError(f"a {self.type} module has no {name!r}; it has: {have}")

    def __dir__(self) -> list[str]:
        return [*super().__dir__(), *self.interface.OPERATIONS]

    # ------------------------------------------------------- running

    def missing(self) -> list[str]:
        """What the interface and the manifest ask for and no function does."""
        ops = self.interface.OPERATIONS
        need = [n for n, op in ops.items() if op.required]
        need += [n for n in (self.manifest.capabilities or {}).get("ops", []) if n in ops]
        out = [f"@mod.{n}" for n in dict.fromkeys(need) if n not in self.interface.handlers]
        out += [f"@mod.service({n!r})" for n in self._provided if n not in self._services]
        return out + [f"@mod.hook({n!r})" for n in self._hooked if n not in self._hooks]

    def self_check(self) -> None:
        """Raises ``module.not_implemented`` when a required operation is missing."""
        if missing := self.missing():
            raise FemError(
                codes.module.not_implemented,
                f"{self.id} is a {self.type} module but does not define {', '.join(missing)}",
            )

    def serve(self) -> None:
        """Answers the kernel until it says ``shutdown``. Started as T0 (with files
        instead of a socket) it answers the one call and returns."""
        self.self_check()
        from . import transport

        sock = transport.kernel_socket()
        if sock is None:
            if "FEM_STATE_DIR" in os.environ:
                from . import t0

                t0.answer(self)
                return
            raise SystemExit(
                f"{self.id} is a FEM module: the kernel starts it, for example with "
                "`fem run problem.toml --module-dir <this folder>`. "
                "To try it alone, use fem_sdk.testing.FakeKernel."
            )
        if threading.current_thread() is threading.main_thread():
            # Ctrl-C reaches the whole process group; the kernel stops its modules.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        if not faulthandler.is_enabled():
            faulthandler.enable()  # a crash, such as a late write, names its line
        logs.install(dev=False)
        conn = transport.Connection(sock)
        conn.serve(Session(self, conn).handle)


class Session:
    """The state of a module that is running, behind a kernel or a FakeKernel."""

    def __init__(self, module: Module, link: Link, transport: str = "T1") -> None:
        self.module = module
        self.link = link
        self.transport = transport
        threads = int(os.environ.get("FEM_THREADS") or 1)
        self.ctx = Ctx(link, module.id, threads)
        # What ctx.state was like when `configure` and `init` were over: a run that
        # goes on from a checkpoint calls both again.
        self._made: dict[str, Any] = {}

    def handle(self, method: str, params: dict[str, Any]) -> Any:
        """Answers one request."""
        if method == "run":
            return self.run(params)
        fn = getattr(self, f"_{method}", None) if method in (*_LIFECYCLE, "initialize") else None
        if fn is None:
            raise UnknownMethod(method)
        return fn(params)

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        api = str(params.get("kernel_api", KERNEL_API))
        if api.split(".")[0] != KERNEL_API.split(".")[0]:
            raise FemError(
                codes.schema_.unsupported_version,
                f"the kernel speaks API {api}, fem-sdk {SDK_VERSION} speaks {KERNEL_API}",
                hint=f"install fem-sdk {api.split('.')[0]}.0 or newer in the module's environment",
            )
        self.ctx.threads = int(params.get("threads") or self.ctx.threads)
        self.ctx.wire.dev = bool(params.get("dev"))
        if self.transport != "fake":
            logs.install(self.ctx.wire.dev)
        m = self.module
        # The lower of the two minor versions is the one both know.
        common = min(api, KERNEL_API, key=lambda v: [int(x) for x in v.split(".")])
        return {
            "kernel_api": common,
            "module": m.id,
            "version": m.manifest.module.version,
            "interface": m.interface.INTERFACE,
            "pxf": "1.0",
            "transport": self.transport,
            "sdk": f"fem-sdk-python/{SDK_VERSION}",
            "operations": [*m.interface.handlers, *m._services, *m._hooks],
        }

    def _configure(self, params: dict[str, Any]) -> dict[str, Any]:
        self.ctx.params = Params(check_params(self.module.manifest.parameters, params))
        fn = self.module._lifecycle.get("configure")
        if fn is not None:
            fn(self.ctx, self.ctx.params)
        self._made = _state.prints(self.ctx.state)
        return {}

    def _shutdown(self, params: dict[str, Any]) -> dict[str, Any]:
        fn = self.module._lifecycle.get("shutdown")
        if fn is not None:
            fn(self.ctx)
        self.ctx.state.clear()
        return {}

    def _checkpoint(self, params: dict[str, Any]) -> dict[str, Any]:
        """``reload`` names the folder for ``ctx.state`` when this process is about to
        be replaced by one with new code (development mode)."""
        fn = self.module._lifecycle.get("checkpoint")
        answer: dict[str, Any] = {"data": None}
        data = fn(self.ctx) if fn is not None else None
        if isinstance(data, (bytes, bytearray)):
            answer = {"base64": base64.b64encode(data).decode()}
        elif data is not None:
            answer = {"data": _state.encode(data, "what it returns")}
        if folder := params.get("reload"):
            answer["state"] = _state.leave(self.ctx.state, self._made, Path(folder))
        elif fn is None and (lost := _state.changed(self.ctx.state, self._made)):
            answer["unsaved"] = lost
        return answer

    def _restore(self, params: dict[str, Any]) -> dict[str, Any]:
        fn = self.module._lifecycle.get("restore")
        answer = {}
        if folder := params.get("reload"):
            answer["lost"] = _state.take_over(self.ctx.state, Path(folder))
        data = _state.decode(params.get("data"))
        if "base64" in params:
            data = base64.b64decode(params["base64"])
        if fn is not None and data is not None:
            fn(self.ctx, data)
        return answer

    # ----------------------------------------------------------- run

    def run(self, params: dict[str, Any]) -> dict[str, Any]:
        """One operation."""
        name = params.get("operation", "")
        m = self.module
        if name in m._services:
            fn, op, check = m._services[name], _service_operation(m._provided[name]), None
        elif name in m._hooks:
            fn, op, check = m._hooks[name], HOOKS[name], None
        elif name in m.interface.handlers:
            fn, op = m.interface.handlers[name], m.interface.OPERATIONS[name]
            check = _models(m.type)[name][0]
        else:
            raise FemError(codes.module.not_implemented, f"{m.id} has no operation {name!r}")
        if check is not None:
            try:
                check.model_validate(params)
            except ValidationError as e:
                first = e.errors()[0]
                raise FemError(
                    codes.schema_.invalid,
                    f"{name}.{'.'.join(map(str, first['loc']))}: {first['msg']}",
                ) from None
        self.ctx.metrics = {}
        logs.current_call = params.get("call")
        call = Call(self.ctx, op, params)
        self.ctx.wire.begin()
        try:
            result = self._result(op, call, fn(self.ctx, call))
        finally:
            logs.current_call = None
        if name == "init":
            self._made = _state.prints(self.ctx.state)
        if self.ctx.wire.dev:
            self._warn_kept(call)
        return result

    def _warn_kept(self, call: Call) -> None:
        """The memory of a call may change or vanish after it (D-064)."""
        views: list[tuple[str, Any]] = []
        for port, made in call.inputs._made.items():
            for o in made if isinstance(made, list) else [made]:
                if isinstance(o, pxf.PxfObject):
                    views += [
                        (f"input {port}/{p}", weakref.ref(root(a))) for p, a in o.arrays.items()
                    ]
        views += self.ctx.wire.given
        made = o = None
        call.inputs._made.clear()
        call.out._values.clear()
        if any(r() is not None for _, r in views):
            gc.collect()
        for path, r in views:
            if r() is not None:
                self.ctx.log.warning(
                    "%s is still used after the call; keep a copy, np.array(x), "
                    "because its memory is the kernel's",
                    path,
                )

    def _result(self, op: Operation, call: Call, value: Any) -> dict[str, Any]:
        """What a function returned, as the result of ``run``."""
        ports = {p.name: p for p in op.outputs}
        given: dict[str, Any] = dict(call.out._values)
        if isinstance(value, StepResult):
            given["result"] = value
        elif isinstance(value, Mapping) and not _is_one(value, op):
            for name, v in value.items():
                given[call.out._name(name)] = v
        elif value is not None:
            objects = [p for p in op.outputs if p.object and not p.optional]
            if len(objects) != 1:
                raise FemError(
                    codes.host.port_type,
                    f"{op.name} must return a dict with {', '.join(ports) or 'nothing'}, "
                    f"found {type(value).__name__}",
                )
            given[objects[0].name] = value
        step = given.get("result") if "result" in ports else None
        ours = isinstance(step, StepResult)
        keep = step.keep_step if isinstance(step, StepResult) else True
        if isinstance(step, StepResult):
            step = step.to_json()
        status = step.get("status") if isinstance(step, Mapping) else None
        if status == "rejected":
            given = {"result": step}  # a rejected step has no new state
        elif (
            isinstance(step, Mapping)
            and status == "stop"
            and not (keep and any(k.startswith("state_new") for k in given))
        ):
            if keep and ours:
                raise FemError(
                    codes.step.bad_status,
                    "stop(keep_step=True) ends the run at the new state, but none was given",
                )
            if not keep and isinstance(value, Mapping) and _names_state(value):
                raise FemError(
                    codes.step.bad_status,
                    "the step returned a new state with stop(), which ends the run at the "
                    "state the step began with: write stop(keep_step=True) to keep the new one, "
                    "or leave it out",
                )
            # The run ends at the present state, whatever was begun of a new one.
            step = {"dt_taken": 0.0, **step}
            given = {"result": step, "state_new": call.inputs.state}

        outputs, result = {}, {}
        for name, v in given.items():
            if v is None:
                continue
            port = ports[name.partition("[")[0]]
            if port.name == "qp_state" and isinstance(v, Mapping):
                v = self._state(call, v)
            if port.list and port.object and isinstance(v, (list, tuple)):
                for i, x in enumerate(v):
                    outputs[f"{name}[{i}]" if i else name] = self._output(call, port, x)
            elif port.object:
                outputs[name] = self._output(call, port, v)
            else:
                result[name] = v.to_json() if isinstance(v, StepResult) else pxf._json(v)
        for p in op.outputs:
            if p.optional or p.name in outputs or p.name in result:
                continue
            if status == "rejected" or (p.list and p.name != "state_new"):
                continue
            raise FemError(codes.host.port_type, f"{op.name} returned no {p.name}")
        self.ctx.wire.hand_over(outputs)
        result["outputs"] = outputs
        if self.ctx.metrics:
            result["metrics"] = pxf._json(self.ctx.metrics)
        return result

    def _state(self, call: Call, new: Mapping[str, Any]) -> list[pxf.Field]:
        """New values at the quadrature points by field, in the units of the old ones."""
        old = call.inputs.block
        fields = []
        for name, v in new.items():
            if not isinstance(v, pxf.Field):
                unit = old.units.get(f"qp_state/{name}", "1")
                v = pxf.Field(v, {"name": name, "location": "qp"}, unit)
            fields.append(v)
        return fields

    def _output(self, call: Call, port: Port, v: Any) -> dict[str, Any]:
        from .batch import Pending

        wire = self.ctx.wire
        if isinstance(v, Pending):
            v = v.value
        if isinstance(v, pxf.PxfObject):
            o = v
        elif type(v).__name__ == "ndarray" and "Vector" in port.types:
            o = pxf.Vector(v, units=wire.unit_at(v) or "1")
        elif type(v).__name__ == "ndarray" and port.types[0] in ("LocalMatrices", "LocalVectors"):
            # They belong to the block of cells that came in.
            block = call.inputs.block.meta["cell_block"]
            o = pxf.coerce(port.types[0], {"values": v, "cell_block": block, "units": "1"})
        else:
            o = pxf.coerce(port.types[0], v)
        if port.types[0] in pxf.BY_TYPE and o.TYPE not in port.types:
            raise FemError(
                codes.host.port_type,
                f"output {port.name} is a {o.TYPE}, must be {' or '.join(port.types)}",
            )
        return {"ref": o.ref} if o.ref is not None else wire.put(o)


def _names_state(value: Mapping[str, Any]) -> bool:
    return any(k.startswith("state_new") or k in ("u_new", "v_new", "a_new") for k in value)


def _is_one(value: Mapping[str, Any], op: Operation) -> bool:
    """A dict that is the single output itself, such as ``{"points": ..., ...}``."""
    names = {p.name for p in op.outputs}
    if "state_new" in names:
        names |= {"u_new", "v_new", "a_new"}
    return bool(value) and not any(k.partition("[")[0] in names for k in value)


def _service_operation(s: manifest_types.Service) -> Operation:
    """A provided service as an operation with ports."""

    def ports(given: Mapping[str, str] | None) -> tuple[Port, ...]:
        out = []
        for name, text in (given or {}).items():
            many, optional = "[]" in text, text.endswith("?")
            types = tuple(t.strip(" []?") for t in text.split("|"))
            out.append(Port(name, types, many, optional, types[0] in pxf.BY_TYPE))
        return tuple(out)

    return Operation(s.name, True, [], ports(s.inputs), ports(s.outputs))


def _models(type_name: str) -> dict[str, Any]:
    from importlib import import_module

    return import_module(f".msg.{type_name}", __package__).OPERATIONS


def accept(*, dt_taken: float, dt_next: float) -> StepResult:
    """The step is good. ``dt_taken``: the size the step had, ``call.dt`` or less;
    ``dt_next``: the size to try next. Both by name, because one in the place of the
    other gives a wrong time without a word (D-101)."""
    return _step("accepted", dt_next=dt_next, dt_taken=dt_taken)


def reject(dt_next: float, reason: str | None = None) -> StepResult:
    """The step is not good enough: try again with ``dt_next``."""
    return _step("rejected", dt_next=dt_next, reason=reason)


def stop(
    reason: str | None = None, *, keep_step: bool = False, dt_taken: float | None = None
) -> StepResult:
    """End the run here, as wanted (a steady state, an event), at the state that the
    step began with. ``keep_step=True``: at the new state, as after ``accept``;
    ``dt_taken`` is then the size its step had, when that is not ``call.dt``."""
    if dt_taken is not None and not keep_step:
        raise FemError(
            codes.step.bad_status,
            "stop(dt_taken=...) goes with keep_step=True: without it the step is dropped",
        )
    step = _step("stop", reason=reason, dt_taken=dt_taken)
    step._keep_step = keep_step
    return step


def _step(status: Any, reason: str | None = None, **numbers: float | None) -> StepResult:
    given: dict[str, Any] = {k: float(v) for k, v in numbers.items() if v is not None}
    for name, v in given.items():
        if not (math.isfinite(v) and (v > 0 or (status == "stop" and v == 0))):
            raise FemError(codes.step.bad_status, f"{name} = {v}: give a size above zero")
    if reason is not None:
        given["reason"] = reason
    return StepResult(status=status, **given)
