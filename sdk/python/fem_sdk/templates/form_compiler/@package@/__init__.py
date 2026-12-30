"""TODO: what this compiler can do. For now: it refuses every form."""

from typing import Any

from fem_sdk import FemError, Module, codes
from fem_sdk.typing import CompileCall, Ctx

mod = Module.from_manifest(__file__)


@mod.compile
def compile_(ctx: Ctx, call: CompileCall) -> dict[str, Any]:
    """Turns a weak form into a shared library of tier T2.

    call.inputs.form: the form, as a tree in its meta.
    call.inputs.elements, call.inputs.rule: what to compile it for.
    call.targets: such as ["cpu"].
    Returns library, a CompiledFormulation: the path and BLAKE3 hash of the library, and
    the kernels in it. The library answers `kernel.eval`; see fem_module.h.
    """
    # TODO: write the code, compile it, and return
    #     pxf.CompiledFormulation({}, {"library": path, "hash": ..., "form": ..., "kernels": [...]})
    # A form that the compiler cannot do is refused like this; the kernel then uses its
    # own evaluator and warns.
    raise FemError(codes.module.not_implemented, "no form is supported yet")
