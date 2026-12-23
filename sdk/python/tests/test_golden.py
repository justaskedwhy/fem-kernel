"""The examples in ``schemas/examples``, which the kernel's own tests read too."""

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from fem_sdk.msg import core, envelope, error, iface, lock, manifest, problem, run
from fem_sdk.transport import FrameReader, encode_frame

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

EXAMPLES = Path(__file__).parents[3] / "schemas/examples"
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
        if p.suffix != ".expect" and p.parent.name != "services"
    ]


def read(path: Path) -> object:
    text = path.read_text()
    return json.loads(text) if path.suffix == ".json" else tomllib.loads(text)


def test_every_area_has_a_model():
    areas = {p.name for kind in ("valid", "invalid") for p in (EXAMPLES / kind).iterdir()}
    assert areas == {*MODELS, "services"}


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
