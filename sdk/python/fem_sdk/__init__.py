"""Write FEM modules in Python as a few plain functions.

>>> from fem_sdk import Module, accept
>>> mod = Module.from_manifest(__file__)     # doctest: +SKIP

See the README of the package for a complete module, :mod:`fem_sdk.pxf` for the
objects modules exchange, :mod:`fem_sdk.helpers` for step-size control, and
:mod:`fem_sdk.testing` for tests without the kernel. :mod:`fem_sdk.typing` has the
types of ``ctx`` and ``call``, for editors.
"""

from . import codes, helpers
from ._version import SDK_VERSION as __version__
from .ctx import Call, Ctx
from .errors import Cancelled, FemError, NumericalError, ServiceError
from .module import Module, accept, reject, stop

__all__ = [
    "Call",
    "Cancelled",
    "Ctx",
    "FemError",
    "Module",
    "NumericalError",
    "ServiceError",
    "__version__",
    "accept",
    "codes",
    "helpers",
    "reject",
    "stop",
]
