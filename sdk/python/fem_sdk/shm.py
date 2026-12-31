"""Shared-memory segments as numpy arrays, without copying (D-074)."""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import sys
import threading
from collections.abc import Iterator
from typing import Any

import numpy as np

from . import codes
from .errors import FemError

log = logging.getLogger("fem_sdk.shm")

#: PXF dtype = numpy dtype.
DTYPES: dict[str, np.dtype[Any]] = {
    "f64": np.dtype("<f8"),
    "f32": np.dtype("<f4"),
    "i64": np.dtype("<i8"),
    "i32": np.dtype("<i4"),
    "u32": np.dtype("<u4"),
    "u8": np.dtype("u1"),
    "c64": np.dtype("<c8"),
    "c128": np.dtype("<c16"),
}
NAMES = {v: k for k, v in DTYPES.items()}
ALIGN = 64

_mprotect = ctypes.CDLL(None).mprotect
_mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]


def address(a: np.ndarray) -> int:
    """Where an array's first element lies in this process."""
    return int(a.__array_interface__["data"][0])


def root(a: np.ndarray) -> np.ndarray:
    """The array that ``a`` and all views of it hold."""
    while isinstance(a.base, np.ndarray):
        a = a.base
    return a


class Segment:
    """One mapped piece of kernel memory."""

    def __init__(self, name: str, length: int, sealed: bool, mem: mmap.mmap) -> None:
        self.name = name
        self.length = length
        self.sealed = sealed
        self._mem = mem
        self._shared = False
        self.start = address(np.frombuffer(mem, np.uint8))
        #: offset = unit, for arrays made with `ctx.alloc`
        self.units: dict[int, str | None] = {}

    @classmethod
    def from_fd(cls, name: str, length: int, sealed: bool, fd: int) -> Segment:
        """Maps a received descriptor and closes it. Sealed segments (inputs)
        are mapped read-only."""
        prot = mmap.PROT_READ if sealed else mmap.PROT_READ | mmap.PROT_WRITE
        # Python keeps a copy of the descriptor with the map, which costs one
        # open file per segment; 3.13 can do without.
        extra: dict[str, Any] = {"trackfd": False} if sys.version_info >= (3, 13) else {}
        try:
            mem = mmap.mmap(fd, max(length, 1), flags=mmap.MAP_SHARED, prot=prot, **extra)
        except OSError as e:
            raise FemError(codes.shm.os, f"cannot map segment {name}: {e}") from e
        finally:
            os.close(fd)
        s = cls(name, length, sealed, mem)
        s._shared = True
        return s

    @classmethod
    def private(cls, name: str, length: int) -> Segment:
        """Memory of this process only, for the FakeKernel."""
        return cls(name, length, False, mmap.mmap(-1, max(length, 1)))

    def view(self, dtype: str, shape: tuple[int, ...], offset: int, writeable: bool) -> np.ndarray:
        """An array over part of the segment."""
        dt = DTYPES.get(dtype)
        if dt is None:
            raise FemError(codes.pxf.dtype, f"unknown dtype {dtype!r}")
        size = dt.itemsize
        for n in shape:
            size *= n
        if offset < 0 or offset + size > self.length:
            raise FemError(
                codes.shm.bad_view,
                f"{size} bytes at {offset} lie outside segment {self.name} of {self.length} bytes",
            )
        if size == 0:
            a = np.empty(shape, dt)
        else:
            # Unlike np.ndarray(buffer=...), this holds the memory: it cannot be
            # unmapped under an array that is still used.
            a = np.frombuffer(self._mem, dt, size // dt.itemsize, offset).reshape(shape)
        if not writeable:
            a.flags.writeable = False
        return a

    def protect(self) -> None:
        """Makes the pages read-only, for arrays made before too: a write ends the
        process instead of changing what the kernel has. Memory that is not shared
        with a kernel stays as it is."""
        if self._shared and not self.sealed:
            # On failure the memory stays writable; the kernel's hashes still look.
            _mprotect(self.start, max(self.length, 1), mmap.PROT_READ)

    def close(self) -> bool:
        """Unmaps the segment; False while an array still uses it."""
        try:
            self._mem.close()
        except BufferError:
            return False
        return True


class SegmentTable:
    """The segments this process has mapped, by name. The reader thread adds
    and removes them while the main thread computes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live: dict[str, Segment] = {}
        self._waiting: list[Segment] = []

    def add(self, s: Segment) -> None:
        with self._lock:
            self._live[s.name] = s

    def get(self, name: str) -> Segment:
        with self._lock:
            s = self._live.get(name)
        if s is None:
            raise FemError(codes.pxf.bad_ref, f"unknown segment {name}")
        return s

    def closed(self, name: str) -> None:
        """The kernel freed a segment: unmap it, or wait for the arrays that
        still use it."""
        with self._lock:
            s = self._live.pop(name, None)
            self._waiting = [w for w in self._waiting if not w.close()]
            if s is not None and not s.close():
                self._waiting.append(s)
                late = True
            else:
                late = False
        if late:
            log.warning(
                "segment %s is closed but an array still uses it; copy what you keep "
                "after a call (np.array(x))",
                name,
            )

    def close_all(self) -> None:
        with self._lock:
            for s in [*self._live.values(), *self._waiting]:
                s.close()
            self._live.clear()
            self._waiting.clear()

    def __len__(self) -> int:
        return len(self._live)

    def __iter__(self) -> Iterator[Segment]:
        with self._lock:
            return iter(list(self._live.values()))

    def locate(self, a: np.ndarray) -> tuple[Segment, int] | None:
        """The segment and offset an array lies in, when it is one unbroken
        row-major block of kernel memory."""
        if a.size == 0 or not a.flags.c_contiguous or a.dtype not in NAMES:
            return None
        at = address(a)
        for s in self:
            if s.start <= at and at + a.nbytes <= s.start + s.length:
                return s, at - s.start
        return None


def parse_ref(ref: str) -> tuple[str, int]:
    """Splits ``shm://<segment>/<offset>``."""
    name, _, off = ref.removeprefix("shm://").rpartition("/")
    if not ref.startswith("shm://") or not name or not off.isdigit():
        raise FemError(codes.pxf.bad_ref, f"{ref!r} is not shm://<segment>/<offset>")
    return name, int(off)
