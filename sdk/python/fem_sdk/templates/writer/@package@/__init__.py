"""TODO: the file format. For now: one CSV file per field."""

from pathlib import Path
from typing import Any

import numpy as np
from fem_sdk import Module, pxf
from fem_sdk.typing import Ctx, WriteCall

mod = Module.from_manifest(__file__)


@mod.write
def write(ctx: Ctx, call: WriteCall) -> dict[str, Any]:
    """Called at every output time.

    call.inputs.objects: the mesh first, then every field at the mesh nodes.
    call.out_dir: where the files go. call.step, call.t.
    Returns files: their names, relative to out_dir.
    """
    files = []
    # TODO: your format.
    for o in call.inputs.objects:
        if isinstance(o, pxf.Field):
            files.append(f"{o.meta['name']}_{call.step:06}.csv")
            np.savetxt(Path(call.out_dir) / files[-1], np.asarray(o), delimiter=",")
    return {"files": files}
