"""The socket and the file tier, against a kernel made of plain Python."""

import json
import mmap
import os
import socket
import threading

import numpy as np
import pytest

from fem_sdk import FemError, ServiceError, codes, pxf, t0
from fem_sdk.testing.echo import Echo
from fem_sdk.transport import Connection, FrameReader, encode_frame


class Kernel:
    def __init__(self):
        self.sock, theirs = socket.socketpair()
        self.sock.settimeout(10)
        self.conn = Connection(theirs)
        self.frames, self.ready = FrameReader(), []

    def send(self, method, params, i=None, fds=()):
        m = {"jsonrpc": "2.0", "method": method, "params": params}
        if i is not None:
            m["id"] = i
        self.raw(m, fds)

    def raw(self, m, fds=()):
        if fds:
            socket.send_fds(self.sock, [encode_frame(m)], list(fds))
        else:
            self.sock.sendall(encode_frame(m))

    def read(self):
        while not self.ready:
            self.ready += self.frames.feed(self.sock.recv(1 << 16))
        return self.ready.pop(0)


@pytest.fixture
def kernel():
    k = Kernel()
    echo = threading.Thread(target=k.conn.serve, args=(Echo(k.conn),))
    echo.start()
    yield k
    k.send("shutdown", {}, 999)
    echo.join(10)
    assert not echo.is_alive()


def shared(values):
    a = np.array(values, dtype=float)
    path = f"/tmp/fem-test-{os.getpid()}"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    os.unlink(path)
    os.write(fd, a.tobytes())
    return fd, a.nbytes


def test_echo_and_errors(kernel):
    kernel.send("echo", {"x": [1, "é"]}, 1)
    assert kernel.read()["result"] == {"x": [1, "é"]}
    kernel.send("nothing", {}, 2)
    assert kernel.read()["error"]["code"] == -32601
    kernel.send("sum", {"name": "fem-none"}, 3)
    assert "fem-none" in kernel.read()["error"]["message"]


def test_shared_memory(kernel):
    fd, n = shared([1.0, 2.0, 3.0])
    kernel.send("$/segment_open", {"name": "fem-1", "len": n, "sealed": True}, fds=[fd])
    os.close(fd)
    kernel.send("sum", {"name": "fem-1"}, 1)
    assert kernel.read()["result"] == {"sum": 6.0}
    kernel.send("$/segment_closed", {"name": "fem-1"})
    kernel.send("sum", {"name": "fem-1"}, 2)
    assert "error" in kernel.read()


def test_a_call_that_calls_back(kernel):
    kernel.send("ask", {"x": 21}, 1)
    assert kernel.read()["method"] == "log"
    q = kernel.read()
    assert q["method"] == "core.test.double"
    kernel.raw({"jsonrpc": "2.0", "id": q["id"], "result": q["params"]["x"] * 2})
    assert kernel.read() == {"jsonrpc": "2.0", "id": 1, "result": 42}


def test_cancel_ends_a_waiting_call(kernel):
    kernel.send("ask", {"x": 1}, 5)
    kernel.read(), kernel.read()
    kernel.send("$/cancel", {"id": 5})
    e = kernel.read()["error"]
    assert e["data"]["code"] == codes.runtime.cancelled
    kernel.send("echo", {}, 6)
    assert kernel.read()["result"] == {}


def test_service_errors_reach_the_module():
    k = Kernel()
    got = []

    def ask():
        try:
            k.conn.request("core.x.y", {})
        except ServiceError as e:
            got.append(e.code)

    t = threading.Thread(target=ask)
    t.start()
    i = k.read()["id"]
    data = {"code": "linalg.singular", "category": "numerical", "message": "no"}
    k.raw({"jsonrpc": "2.0", "id": i, "error": {"code": -32005, "message": "no", "data": data}})
    t.join(10)
    k.conn.close()
    assert got == ["linalg.singular"]


def test_frames_that_are_too_large():
    with pytest.raises(FemError) as e:
        FrameReader().feed((17 << 20).to_bytes(4, "little"))
    assert e.value.code == codes.transport.frame_too_large
    with pytest.raises(FemError) as e:
        encode_frame({"x": "a" * (16 << 20)})
    assert e.value.code == codes.transport.frame_too_large


def test_views_check_their_bounds():
    from fem_sdk.shm import Segment

    s = Segment.private("fem-1", mmap.PAGESIZE)
    assert s.view("f64", (4,), 0, writeable=True).shape == (4,)
    with pytest.raises(FemError):
        s.view("f64", (4,), mmap.PAGESIZE - 8, writeable=False)


# ------------------------------------------------------------------- T0


def test_a_file_call(module, tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    mod = module("linalg")

    @mod.setup
    def setup(ctx, call):
        ctx.state["diagonal"] = call.inputs.matrix.to_dense().diagonal()

    @mod.solve
    def solve(ctx, call):
        return {
            "solution": call.inputs.rhs / ctx.state["diagonal"],
            "report": {"converged": True, "iterations": 1},
        }

    mod.checkpoint(lambda ctx: ctx.state["diagonal"].tolist())
    mod.restore(lambda ctx, d: ctx.state.update(diagonal=np.array(d)))

    monkeypatch.setenv("FEM_STATE_DIR", str(tmp_path))
    a = pxf.CsrMatrix.build([0, 1, 2], [0, 1], [2.0, 4.0], (2, 2))
    calls = [("setup", {"matrix": a}), ("solve", {"rhs": pxf.Vector([2.0, 2.0], units="N")})]
    for op, inputs in calls:
        folder = tmp_path / op
        for sub in ("in", "out"):
            (folder / sub).mkdir(parents=True)
        for port, o in inputs.items():
            t0.write_object(folder / f"in/{port}.h5", port, o)
        (folder / "request.json").write_text(json.dumps({"method": "run", "operation": op}))
        t0.answer(mod, folder)
    x = t0.read_object(tmp_path / "solve/out/solution.h5")
    assert x.values.tolist() == [1.0, 0.5]
    assert json.loads((tmp_path / "solve/response.json").read_text()) == {}
