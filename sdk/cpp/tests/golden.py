"""Writes the examples in schemas/examples as one JSON file: golden.py <examples> <out>."""

import json
import sys
import tomllib
from pathlib import Path


def read(path: Path) -> object:
    text = path.read_text(encoding="utf-8")
    return json.loads(text) if path.suffix == ".json" else tomllib.loads(text)


root, out = Path(sys.argv[1]), Path(sys.argv[2])
golden = {"frames": read(root / "frames/frames.json")}
for kind in ("valid", "invalid"):
    golden[kind] = [
        {"area": p.parent.name, "name": p.stem, "data": read(p)}
        for p in sorted((root / kind).glob("*/*"))
        if p.suffix != ".expect"
    ]
golden["pxf"] = [{"name": p.stem, **read(p)} for p in sorted((root / "pxf").glob("*.json"))]
out.write_text(json.dumps(golden, ensure_ascii=False), encoding="utf-8")
