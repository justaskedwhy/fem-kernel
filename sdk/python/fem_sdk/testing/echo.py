"""The module ``test.echo``: the kernel's transport tests run it to check that
the SDK and fem-transport understand each other.

It answers methods of its own instead of an interface, so it sits directly on
:class:`fem_sdk.transport.Connection`. Start it with ``python -m
fem_sdk.testing.echo``.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

from .. import transport
from ..errors import UnknownMethod


class Echo:
    """The methods, one function each."""

    def __init__(self, conn: transport.Connection) -> None:
        self.conn = conn

    def __call__(self, method: str, params: dict[str, Any]) -> Any:
        fn = getattr(self, f"do_{method}", None)
        if fn is None:
            raise UnknownMethod(method)
        return fn(params)

    def do_initialize(self, p: dict[str, Any]) -> Any:
        return {
            "module": "test.echo",
            "version": "0.1.0",
            "kernel_api": p["kernel_api"],
            "transport": "shm",
        }

    def do_echo(self, p: dict[str, Any]) -> Any:
        return p

    def do_sum(self, p: dict[str, Any]) -> Any:
        s = self.conn.segments.get(p["name"])
        a = s.view("f64", (s.length // 8,), 0, writeable=False)
        return {"sum": float(np.sum(a))}

    def do_ask(self, p: dict[str, Any]) -> Any:
        self.conn.notify("log", {"level": "info", "message": "asking the kernel"})
        return self.conn.request("core.test.double", {"x": p["x"]})

    def do_spam(self, p: dict[str, Any]) -> Any:
        for i in range(20_000):
            print(f'{{"not": "a frame", "line": {i}}}')
            if i % 1000 == 0:
                print(f"spam {i}", file=sys.stderr)
        sys.stdout.flush()
        return {"done": True}

    def do_crash(self, p: dict[str, Any]) -> Any:
        print("about to crash", file=sys.stderr, flush=True)
        os._exit(3)

    def do_hang(self, p: dict[str, Any]) -> Any:
        while True:
            time.sleep(60)

    def do_fd_count(self, p: dict[str, Any]) -> Any:
        return {"fds": len(os.listdir("/dev/fd")), "segments": len(self.conn.segments)}

    def do_shutdown(self, p: dict[str, Any]) -> Any:
        return {}


def main() -> None:
    sock = transport.kernel_socket()
    if sock is None:
        raise SystemExit("test.echo is started by the tests of fem-transport")
    conn = transport.Connection(sock)
    conn.serve(Echo(conn))


if __name__ == "__main__":
    main()
