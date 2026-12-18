# schemas/

The central JSON Schemas (draft 2020-12) and the error catalog. They are the
single source of truth (D-048): the kernel's Rust types and every SDK's types
are generated from these files.

| File | What it describes | Rust type (fem-schema) |
|---|---|---|
| `problem/1.0.json` | `problem.toml`, what a user writes to run a simulation | `ProblemFile` |
| `manifest/1.0.json` | `fem-module.toml`, a module's manifest | `Manifest` |
| `lock/1.0.json` | `modules.lock`, pinned module versions and hashes | `Lock` |
| `error/1.0.json` | the error object every boundary emits (D-096, D-106) | `ErrorObject` |
| `msg/envelope/1.0.json` | one JSON-RPC message between kernel and module | `Message` (+ typed params) |
| `error/catalog.toml` | every error and warning code with its category | constants in `fem_ids::codes` |
| `examples/valid/`, `examples/invalid/` | samples every reader must accept or reject | used by the golden tests |

Each invalid example has a `.expect` file next to it listing the problems it
must produce, one `code path` per line.

## Changing a schema

1. Edit the JSON file (or `error/catalog.toml`).
2. Run `cargo xtask gen` to regenerate the Rust code.
3. Add or update an example under `examples/`.
4. Commit the schema, the generated code and the example together.

CI runs `cargo xtask check` and fails if the generated code does not match
the schemas.

Versioning (D-070): a minor version only adds optional fields; a major
version may change anything. Files people write are strict (an unknown key
is an error with a did-you-mean hint); messages are lenient (fields from a
newer minor version are ignored).

Not here yet: the per-service message schemas (`msg/services/`), the
interface descriptors (`iface/`), the PXF object headers (`pxf/`) and
`run.json`. They arrive with the crates that read them (M2 and M3).
