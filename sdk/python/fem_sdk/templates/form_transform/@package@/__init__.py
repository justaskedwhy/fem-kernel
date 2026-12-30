"""TODO: what this transform does to a form. For now: it returns the form as it is."""

import copy
from typing import Any

from fem_sdk import Module, pxf
from fem_sdk.typing import Ctx, TransformCall

mod = Module.from_manifest(__file__)


@mod.transform
def transform(ctx: Ctx, call: TransformCall) -> dict[str, Any]:
    """Rewrites a weak form.

    call.inputs.form: the form as a tree of plain dicts and lists, in its meta:
        trial, test (names of the fields) and terms.
    Returns form, which the kernel checks like one from a problem file, and storage,
    AuxDecl objects for fields that the new form needs.
    """
    form = copy.deepcopy(dict(call.inputs.form.meta))
    # TODO: change form["terms"].
    return {"form": pxf.WeakForm({}, form)}
