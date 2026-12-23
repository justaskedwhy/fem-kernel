# @id@

A module of type `@type@` for the FEM kernel, written with the C++ SDK.

| | |
|---|---|
| `fem-module.toml` | what the module is: id, version, capabilities, params, and the services it uses |
| `src/` | the code |
| `test/` | tests that need no kernel |

It works as it is, on something small. Replace the parts marked `TODO`, and keep the
tests passing on the way:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=<where the C++ SDK is installed>
cmake --build build && ctest --test-dir build --output-on-failure
```

To use it, name it in a slot of a problem file, `use = "@id@@^0.1"`, and run

```sh
fem run problem.toml --dev --module-dir <the folder that holds this folder>
```

`--dev` lets a module run that is not pinned in `modules.lock`; `fem modules lock`
pins it.
