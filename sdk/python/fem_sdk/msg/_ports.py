"""Port values in run params and results."""

from __future__ import annotations

from typing import Annotated, Union

from pydantic import Field

from ._base import Open
from .envelope import ObjRef


class KernelRef(Open):
    """An output that is an object the kernel already holds."""

    ref: Annotated[str, Field(pattern="^obj:[0-9]+$")]


OutputRef = Union[ObjRef, KernelRef]

__all__ = ["KernelRef", "ObjRef", "OutputRef"]
