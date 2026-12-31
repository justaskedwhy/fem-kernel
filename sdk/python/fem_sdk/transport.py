"""The wire (D-081): a Unix socket with u32 length + JSON frames, JSON-RPC both
ways, and shared-memory descriptors next to the frames.

A reader thread reads every frame, so that memory and cancel messages are handled
while the main thread computes. The main thread runs the module's functions, one
call at a time (D-087).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import socket
import struct
import threading
import traceback
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any

from . import codes
from .errors import Cancelled, FemError, UnknownMethod, rpc_error, service_error
from .shm import Segment, SegmentTable

log = logging.getLogger("fem_sdk.transport")

MAX_FRAME = 16 * 1024 * 1024
#: JSON-RPC's number for an unknown method
METHOD_NOT_FOUND = -32601
#: Seconds a call may go on after the kernel is gone.
ORPHAN_GRACE = 5.0

_CLOEXEC = getattr(socket, "MSG_CMSG_CLOEXEC", 0)
_END = object()


def encode_frame(message: Mapping[str, Any]) -> bytes:
    """One frame: the length as little-endian u32, then the JSON text."""
    body = json.dumps(message, separators=(",", ":"), allow_nan=False).encode()
    if len(body) > MAX_FRAME:
        raise FemError(
            codes.transport.frame_too_large,
            f"a message of {len(body)} bytes is over the limit of {MAX_FRAME}",
            hint="large data travels in arrays, not in params",
        )
    return struct.pack("<I", len(body)) + body


class FrameReader:
    """Cuts a byte stream into messages."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[dict[str, Any]]:
        self._buf += data
        out = []
        while len(self._buf) >= 4:
            n = int.from_bytes(self._buf[:4], "little")
            if n > MAX_FRAME:
                raise FemError(codes.transport.frame_too_large, f"a frame of {n} bytes")
            if len(self._buf) < 4 + n:
                break
            try:
                m = json.loads(self._buf[4 : 4 + n])
            except ValueError as e:
                raise FemError(codes.transport.bad_message, f"a frame is not JSON: {e}") from None
            if not isinstance(m, dict):
                raise FemError(codes.transport.bad_message, "a message must be a JSON object")
            out.append(m)
            del self._buf[: 4 + n]
        return out


def kernel_socket() -> socket.socket | None:
    """The socket the kernel gave this process: an open descriptor
    (``FEM_SOCKET_FD``) or a path (``FEM_SOCKET``)."""
    fd = os.environ.get("FEM_SOCKET_FD")
    if fd is not None:
        os.set_inheritable(int(fd), False)
        return socket.socket(fileno=int(fd))
    path = os.environ.get("FEM_SOCKET")
    if path is not None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(path)
        return s
    return None


class Connection:
    """The module's end of the socket."""

    def __init__(self, sock: socket.socket) -> None:
        self.segments = SegmentTable()
        self._sock = sock
        self._send_lock = threading.Lock()
        self._next_id = 0
        self._calls: queue.Queue[Any] = queue.Queue()
        self._lock = threading.Lock()
        #: request id = where its answer goes
        self._waiting: dict[int, queue.Queue[Any]] = {}
        self._current: Any = None
        self._cancelled: set[Any] = set()
        self._closed = False
        self._reader = threading.Thread(target=self._read, name="fem-reader", daemon=True)
        self._reader.start()

    # -------------------------------------------------- main thread

    @property
    def cancelled(self) -> bool:
        """The kernel cancelled the call that is running."""
        return self._closed or self._current in self._cancelled

    def request(self, method: str, params: Mapping[str, Any]) -> Any:
        """Asks the kernel and waits for the answer. Raises ``ServiceError`` when
        it fails and ``Cancelled`` when the call is cancelled."""
        box: queue.Queue[Any] = queue.Queue()
        with self._lock:
            if self.cancelled:
                raise Cancelled()
            self._next_id += 1
            i = self._next_id
            self._waiting[i] = box
        try:
            self._send({"jsonrpc": "2.0", "id": i, "method": method, "params": params})
            answer = box.get()
        finally:
            with self._lock:
                self._waiting.pop(i, None)
        if answer is _END:
            raise Cancelled()
        if "error" in answer:
            raise service_error(_error_object(answer["error"]))
        return answer.get("result")

    def notify(self, method: str, params: Mapping[str, Any]) -> None:
        """Tells the kernel something; there is no answer."""
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def next_call(self) -> dict[str, Any] | None:
        """The next request of the kernel, or None when it is gone."""
        m = self._calls.get()
        return None if m is _END else m

    def serve(self, handlers: Callable[[str, dict[str, Any]], Any]) -> None:
        """Answers requests until ``shutdown`` or the end of the kernel.

        ``handlers(method, params)`` returns the result or raises.
        """
        while (m := self.next_call()) is not None:
            method, i = m["method"], m["id"]
            with self._lock:
                self._current = i
            reply: dict[str, Any] = {"jsonrpc": "2.0", "id": i}
            try:
                if i in self._cancelled:
                    raise Cancelled()
                reply["result"] = handlers(method, m.get("params") or {})
                frame = encode_frame(reply)
            except (Exception, Cancelled) as e:  # noqa: BLE001 - every failure is an answer
                reply.pop("result", None)
                number = METHOD_NOT_FOUND if isinstance(e, UnknownMethod) else None
                reply["error"] = rpc_error(error_object(e), number)
                frame = encode_frame(reply)
            with self._lock:
                self._current = None
                self._cancelled.discard(i)
            try:
                self._send_frame(frame)
            except OSError:
                break
            if method == "shutdown":
                break
        self.close()

    def close(self) -> None:
        self._closed = True
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        if threading.current_thread() is not self._reader:
            self._reader.join(1.0)
        self._sock.close()
        self.segments.close_all()

    def _send(self, message: Mapping[str, Any]) -> None:
        frame = encode_frame(message)
        try:
            self._send_frame(frame)
        except OSError as e:
            raise FemError(codes.transport.closed, f"the kernel closed the connection: {e}") from e

    def _send_frame(self, frame: bytes) -> None:
        with self._send_lock:
            self._sock.sendall(frame)

    # -------------------------------------------------- reader thread

    def _read(self) -> None:
        frames, fds = FrameReader(), deque[int]()
        try:
            while True:
                data, new, _, _ = socket.recv_fds(self._sock, 1 << 16, 64, _CLOEXEC)
                for fd in new:
                    os.set_inheritable(fd, False)
                fds.extend(new)
                if not data:
                    break
                for m in frames.feed(data):
                    self._route(m, fds)
        except OSError:
            pass
        except Exception:
            log.exception("the connection to the kernel broke")
        finally:
            for fd in fds:
                os.close(fd)
            self._end()

    def _route(self, m: dict[str, Any], fds: deque[int]) -> None:
        method = m.get("method")
        if method is None:
            with self._lock:
                box = self._waiting.pop(m.get("id"), None)  # type: ignore[arg-type]
            if box is not None:
                box.put(m)
            return
        p = m.get("params") or {}
        if method == "$/segment_open":
            if not fds:
                raise FemError(codes.transport.fd_pass, f"segment {p['name']} has no descriptor")
            s = Segment.from_fd(p["name"], p["len"], bool(p.get("sealed")), fds.popleft())
            self.segments.add(s)
        elif method == "$/segment_closed":
            self.segments.closed(p["name"])
        elif method == "$/cancel":
            self._cancel(p.get("id", self._current))
        elif "id" in m:
            self._calls.put(m)
        else:
            log.debug("ignored the notification %s", method)

    def _cancel(self, i: Any) -> None:
        with self._lock:
            self._cancelled.add(i)
            if i == self._current:
                for box in self._waiting.values():
                    box.put(_END)

    def _end(self) -> None:
        with self._lock:
            gone, self._closed = not self._closed, True
            busy = self._current is not None
            for box in self._waiting.values():
                box.put(_END)
        self._calls.put(_END)
        if gone and busy:
            # Nobody waits for this call any more: do not compute forever.
            t = threading.Timer(ORPHAN_GRACE, os._exit, [1])
            t.daemon = True
            t.start()


def _error_object(e: Mapping[str, Any]) -> Mapping[str, Any]:
    data = e.get("data")
    if isinstance(data, Mapping) and "code" in data:
        return data
    return {
        "code": "host.service_failed",
        "category": "internal",
        "message": e.get("message", "the request failed"),
    }


def error_object(e: BaseException) -> dict[str, Any]:
    """What the kernel is told about an exception (D-106, D-108)."""
    if isinstance(e, (FemError, Cancelled)):
        return e.to_object()
    if isinstance(e, MemoryError):
        return FemError(codes.module.out_of_memory, str(e) or "out of memory").to_object()
    f = FemError(
        codes.module.unhandled_exception,
        f"{type(e).__name__}: {e}",
        details={
            "exception": type(e).__name__,
            "traceback": "".join(traceback.format_exception(type(e), e, e.__traceback__)),
        },
    )
    if isinstance(e.__cause__, FemError):
        f.__cause__ = e.__cause__
    return f.to_object()
