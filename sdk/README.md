# sdk/

Software development kits for writing modules in other languages.

- [`python/`](python): the Python SDK.
- [`cpp/`](cpp): the C++20 SDK.
- `julia/`: the Julia SDK, kept empty until v1.1.

`fem new --lang python|cpp <type> <publisher>.<name>` starts a module of any type from
the templates of an SDK: a small working project with a manifest, a test and a README.

`test-templates.sh` makes a module of every type and runs its test; `test-e1.sh` runs
example E1 with a solver written with an SDK. CI does both.
