"""The examples in ``schemas/examples``, which the kernel's own tests read too."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from fem_sdk import FemError, pxf, t0, units
from fem_sdk.msg import core, envelope, error, iface, lock, manifest, problem, run
from fem_sdk.transport import FrameReader, encode_frame

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

EXAMPLES = Path(__file__).parents[3] / "schemas/examples"
#: documents that only the kernel reads and writes
OF_THE_KERNEL = {"attestation", "conformance"}
MODELS = {
    "batch": envelope.BatchParams,
    "error": error.Document,
    "iface": iface.Document,
    "lock": lock.Document,
    "manifest": manifest.Document,
    "msg": envelope.Document,
    "problem": problem.Document,
    "run": run.Document,
}


def files(kind: str) -> list:
    return [
        pytest.param(p, id=f"{p.parent.name}/{p.stem}")
        for p in sorted((EXAMPLES / kind).glob("*/*"))
        if p.suffix != ".expect" and p.parent.name not in {"services", *OF_THE_KERNEL}
    ]


def read(path: Path) -> object:
    text = path.read_text()
    return json.loads(text) if path.suffix == ".json" else tomllib.loads(text)


def test_every_area_has_a_model():
    areas = {p.name for kind in ("valid", "invalid") for p in (EXAMPLES / kind).iterdir()}
    assert areas == {*MODELS, "services", *OF_THE_KERNEL}


@pytest.mark.parametrize("path", files("valid"))
def test_valid(path):
    data = read(path)
    model = MODELS[path.parent.name].model_validate(data)
    assert model.to_json() == data


@pytest.mark.parametrize("path", files("invalid"))
def test_invalid(path):
    with pytest.raises(ValidationError):
        MODELS[path.parent.name].model_validate(read(path))


def params_model(service: str) -> type:
    _, obj, verb = service.split(".")
    camel = "".join(w.capitalize() for w in f"{obj}_{verb}".split("_"))
    return getattr(core, f"{camel}Params")


@pytest.mark.parametrize("kind", ["valid", "invalid"])
def test_service_requests(kind):
    for r in read(EXAMPLES / kind / "services/requests.json"):
        model = params_model(r["method"])
        if kind == "valid":
            model.model_validate(r["params"])
        else:
            with pytest.raises(ValidationError):
                model.model_validate(r["params"])


# ----------------------------------------------------------- objects


def values(a: dict) -> np.ndarray:
    """The array of a sample; complex numbers are pairs."""
    v = np.array(a["values"])
    if a["dtype"] == "c128":
        v = v[..., 0] + 1j * v[..., 1]
    dtype = {"c128": np.complex128, "f64": np.float64, "i32": np.int32, "i64": np.int64}
    return v.astype(dtype[a["dtype"]]).reshape(a["shape"])


def check(o: pxf.PxfObject, sample: dict) -> None:
    assert o.TYPE == sample["type"]
    assert o.meta == sample["meta"]
    assert set(o.arrays) == set(sample["arrays"])
    for path, a in sample["arrays"].items():
        want = values(a)
        assert o[path].dtype == want.dtype
        assert o[path].shape == want.shape
        np.testing.assert_array_equal(o[path], want)
        assert (path in o.units) == ("unit" in a)
        if "unit" in a:
            units.check(a["unit"], o.units[path])


@pytest.mark.parametrize("path", sorted((EXAMPLES / "pxf").glob("*.json")), ids=lambda p: p.stem)
def test_objects(path, tmp_path):
    pytest.importorskip("h5py")
    sample = read(path)
    check(t0.read_object(path.with_suffix(".h5")), sample)
    # Made here and written, it is the same again.
    arrays = {p: values(a) for p, a in sample["arrays"].items()}
    unit = {p: a["unit"] for p, a in sample["arrays"].items() if "unit" in a}
    own = getattr(pxf, sample["type"], None)
    if own is None:
        return
    o = own.__new__(own)
    pxf.PxfObject.__init__(o, arrays, sample["meta"], unit)
    t0.write_object(tmp_path / "own.h5", "own", o)
    check(t0.read_object(tmp_path / "own.h5"), sample)


@pytest.mark.parametrize(
    "path", sorted((EXAMPLES / "pxf/refused").glob("*.json")), ids=lambda p: p.stem
)
def test_refused_objects(path):
    sample = read(path)
    if sample["code"] == "pxf.dtype":
        pytest.skip("the SDK converts the numbers it is given")
    own = getattr(pxf, sample["type"])
    o = own.__new__(own)
    unit = {p: a["unit"] for p, a in sample["arrays"].items() if "unit" in a}
    with pytest.raises(FemError):
        pxf.PxfObject.__init__(
            o, {p: values(a) for p, a in sample["arrays"].items()}, sample["meta"], unit
        )


# ----------------------------------------------------------- recorded frames

FRAMES = read(EXAMPLES / "frames/frames.json")
RAW = (EXAMPLES / "frames/frames.bin").read_bytes()


@pytest.mark.parametrize("chunk", [1, 7, 4096, len(RAW)])
def test_frames_in_any_pieces(chunk):
    reader, found = FrameReader(), []
    for i in range(0, len(RAW), chunk):
        found += reader.feed(RAW[i : i + chunk])
    assert found == [f["message"] for f in FRAMES]


def test_the_sdks_frames_have_not_changed():
    at = 0
    for f in FRAMES:
        n = 4 + int.from_bytes(RAW[at : at + 4], "little")
        if f["from"] == "module":
            assert encode_frame(f["message"]) == RAW[at : at + n], f["name"]
        at += n


@pytest.mark.parametrize("f", FRAMES, ids=lambda f: f["name"])
def test_frame_messages(f):
    m = envelope.Document.model_validate(f["message"])
    assert m.to_json() == f["message"]
    if "schema" in f:
        body = m.params if m.method else m.result
        getattr(envelope, f["schema"]).model_validate(body)
