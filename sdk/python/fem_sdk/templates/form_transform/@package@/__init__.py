"""TODO: what this transform does to a form. For now: it returns the form as it is."""

import copy

from fem_sdk import Module, pxf

mod = Module.from_manifest(__file__)


@mod.transform
def transform(ctx, call):
    """Rewrites a weak form.

    call.inputs.form: the form as a tree of plain dicts and lists, in its meta:
        trial, test (names of the fields) and terms.
    Returns form, which the kernel checks like one from a problem file, and storage,
    AuxDecl objects for fields that the new form needs.
    """
    form = copy.deepcopy(dict(call.inputs.form.meta))
    # TODO: change form["terms"].
    return {"form": pxf.WeakForm({}, form)}
