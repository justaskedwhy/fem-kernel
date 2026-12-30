# @id@

A module of type `@type@` for the FEM kernel, written with the C++ SDK.

| | |
|---|---|
| `fem-module.toml` | what the module is: id, version, capabilities, params, and the services it uses |
| `src/` | the code |
| `test/` | its tests |

It works as it is, on something small. Replace the parts marked `TODO`, and keep the
tests passing on the way:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=<where the C++ SDK is installed>
cmake --build build && ctest --test-dir build --output-on-failure -LE examples
```

To use it, put this into a problem file

```toml
@use@
```

and run, while you work on the module,

```sh
fem run problem.toml --dev --module-dir <the folder that holds this folder>
```

`--dev` lets a module run that is not installed. When it is ready, install it in the project of
the problem file, from the folder of that project. That copies it to `modules/`, runs the basic
tests and pins it in `modules.lock`, and `fem run` takes it without `--dev`:

```sh
fem modules add <the path of this folder>    # fem modules add @id@
```

## Tests

| Rung | | |
|---|---|---|
| 1, 2 | tests in your language, and with `FakeKernel` | `ctest` |
| 3 | protocol, shapes and units, in the real kernel | `fem conform . --level basic` |
| 4 | the mathematical properties; pass it before you publish | `fem conform . --level strict` |
| 5 | @examples@ | `fem test --examples .` |

With `fem` on the PATH, `ctest` runs all five; `-LE examples` leaves rung 5 out. `.github/workflows/test.yml` runs rungs 1 to 4 for every
push and rung 5 every night. `[conformance]` in the manifest says what the tests should
expect of the module.

## Publishing

Push the folder to a git server and tag a version. Others add it to their project with

```sh
fem modules add git+https://<host>/<repository>@<tag>
```

which copies it, runs the basic tests and pins it in `modules.lock`.
