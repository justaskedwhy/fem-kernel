# @id@

A module of type `@type@` for the FEM kernel, written with the Python SDK.

| | |
|---|---|
| `fem-module.toml` | what the module is: id, version, capabilities, params, and the services it uses |
| `@package@/__init__.py` | the code |
| `tests/` | tests that need no kernel |

It works as it is, on something small. Replace the parts marked `TODO`, and keep the
tests passing on the way:

```sh
pip install fem-sdk pytest
pytest
```

To use it, name it in a slot of a problem file, `use = "@id@@^0.1"`, and run

```sh
fem run problem.toml --dev --module-dir <the folder that holds this folder>
```

`--dev` lets a module run that is not pinned in `modules.lock`; `fem modules lock`
pins it.
