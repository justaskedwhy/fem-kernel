# schemas/

The central JSON Schemas (draft 2020-12) and the error catalog. They are the
single source of truth (D-048): the kernel's Rust types and every SDK's types
are generated from these files.

| File | What it describes | Rust type (fem-schema) |
|---|---|---|
| `problem/1.0.json` | `problem.toml`, what a user writes to run a simulation | `ProblemFile` |
| `manifest/1.1.json` | `fem-module.toml`, a module's manifest | `Manifest` |
| `lock/1.0.json` | `modules.lock`, pinned module versions and hashes | `Lock` |
| `error/1.0.json` | the error object every boundary emits (D-096, D-106) | `ErrorObject` |
| `msg/envelope/1.0.json` | one JSON-RPC message between kernel and module, including `batch` (D-101) | `Message` (+ typed params, `BatchParams`) |
| `msg/services/core/1.0.json` | params and results of every `core.*` service (D-115); `x-services` lists name, version and the type each returns | read at run time (`fem_schema::services`) |
| `iface/1.0.json` | the format of an interface descriptor | `Interface` |
| `iface/<type>/1.toml` | the 14 interface descriptors: operations, ports, capability keys, kernel checks (D-096) | read at run time (`fem_schema::iface`) |
| `hook/1.0.json` | the format of a hook descriptor (D-145) | `Hook` |
| `hook/<name>/1.toml` | the hooks: when the kernel calls them, who answers, params and ports | read at run time (`fem_schema::hook`) |
| `run/1.0.json` | `run.json` in a run folder (D-061, D-091) | `RunRecord` |
| `attestation/1.0.json` | a signed result of `fem conform`, `attestation.json` in the folder of a module (D-116) | `Attestation` |
| `conformance/report/1.0.json` | what `fem conform` found, in `.fem/conformance/` (D-116) | `ConformanceReport` |
| `pxf/<Type>/1.0.json` | the PXF object types (Mesh, CsrMatrix, ...): the JSON Schema checks the header's `meta`, the `x-pxf` block lists the arrays with dtype, shape symbols, unit rule and index rules | read at run time by fem-pxf (`spec_for`) |
| `error/catalog.toml` | every error and warning code with its category | constants in `fem_ids::codes` |
| `examples/valid/`, `examples/invalid/` | samples every reader must accept or reject | used by the golden tests of the kernel and of every SDK |
| `examples/frames/` | frames of the T1 protocol, recorded from a run: `frames.bin` holds the bytes one after another, `frames.json` says for each who sent it, which message it is and which type its params or result have. Read by fem-transport and every SDK |
| `examples/pxf/` | PXF objects: `<name>.json` says what is in `<name>.h5`, which the kernel wrote. The kernel, the Python and the C++ SDK read both. `refused/` holds headers no reader may accept |

Each invalid example has a `.expect` file next to it listing the problems it
must produce, one `code path` per line.

## Changing a schema

1. Edit the JSON file (or `error/catalog.toml`).
2. Run `cargo xtask gen` to regenerate the Rust code, the types of the SDKs and the
   pages of the user guide that are made from the schemas.
3. Add or update an example under `examples/`.
4. Commit the schema, the generated code and the example together.

CI runs `cargo xtask check` and fails if the generated code does not match
the schemas.

Versioning (D-070): a minor version only adds optional fields; a major
version may change anything. Files people write are strict (an unknown key
is an error with a did-you-mean hint); messages are lenient (fields from a
newer minor version are ignored).

The `[services]` table of `catalog.toml` and the `x-services` block of the
services schema must agree; `cargo xtask check` fails if they do not.

Port types in descriptors: `Type`, `Type?` (optional), `Type[]` (list),
`A | B` (alternatives). A type is a PXF object (`pxf/<Type>/`), one of the
plain message types (`Params`, `ObjRef`, `StepResult`, `FileList`,
`Scalars`), or a PXF type whose object schema is still to be written (the
list is in `crates/fem-schema/tests/golden.rs`, `PENDING_PXF`).

## The `x-pxf` block

```json
"x-pxf": {"type": "Mesh", "version": "1.0", "symbols": {},
  "arrays": [{"path": "blocks/*/connectivity", "dtype": "i32", "shape": ["C*", "k*"],
              "required": false, "unit": "index", "index_of": "N"}]}
```

- `path`: `*` stands for a block number (`blocks/0/...`, `blocks/1/...`).
- `shape`: a fixed size, a symbol (`N`), a per-block symbol (`C*`), a symbol
  plus a constant (`n+1`, for CSR offsets) or `...` for any trailing axes.
  Every array that uses the same symbol must agree on its value.
- `symbols`: symbols taken from `meta` by JSON pointer (`"D": "/num_dofs"`).
- `unit`: `required` (any unit), `dimensionless` (must be `"1"`) or `index`
  (none, or `"1"`).
- `index_of`: every value is `>= 0` and `<` that symbol.
- `offsets_into`: CSR offsets into another array: start at 0, never
  decrease, end at the other array's length.
