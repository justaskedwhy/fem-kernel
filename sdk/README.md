# sdk/

Software development kits for writing modules in other languages.

- [`python/`](python): the Python SDK.
- [`cpp/`](cpp): the C++20 SDK.
- `julia/`: the Julia SDK, kept empty until v1.1.

`fem new --lang python|cpp <type> <publisher>.<name>` starts a module of any type from
the templates of an SDK: a small working project with a manifest, a test and a README.

The [user guide](../docs/book/src/writing/ladder.md) says how to write, test and publish
a module.

`test-templates.sh` makes a module of every type, runs its tests and `fem conform` at the
strict level; `test-e1.sh` runs example E1 with a solver written with an SDK. CI does both,
and `fem conform` for the examples of each SDK.
