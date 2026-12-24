# @id@

A module of type `@type@` for the FEM kernel, written with the Python SDK.

| | |
|---|---|
| `fem-module.toml` | what the module is: id, version, capabilities, params, and the services it uses |
| `@package@/__init__.py` | the code |
| `tests/` | its tests |

It works as it is, on something small. Replace the parts marked `TODO`, and keep the
tests passing on the way:

```sh
pip install <fem-kernel>/sdk/python pytest
pytest
```

`<fem-kernel>` is a clone of the kernel: the SDK is not on PyPI yet.

To use it, name it in a slot of a problem file, `use = "@id@@^0.1"`, and run

```sh
fem run problem.toml --dev --module-dir <the folder that holds this folder>
```

`--dev` lets a module run that has not passed `fem conform`.

## Tests

| Rung | | |
|---|---|---|
| 1, 2 | tests in your language, and with `FakeKernel` | `pytest` |
| 3 | protocol, shapes and units, in the real kernel | `fem conform . --level basic` |
| 4 | the mathematical properties; pass it before you publish | `fem conform . --level strict` |
| 5 | the standard examples with this module in them | `fem test --examples .` |

With `fem` on the PATH, `pytest` runs rungs 3 and 4 too, and `pytest -m examples` rung 5. `.github/workflows/test.yml` runs rungs 1 to 4 for every
push and rung 5 every night. `[conformance]` in the manifest says what the tests should
expect of the module.

## Publishing

Push the folder to a git server and tag a version. Others add it to their project with

```sh
fem modules add git+https://<host>/<repository>@<tag>
```

which copies it, runs the basic tests and pins it in `modules.lock`.
