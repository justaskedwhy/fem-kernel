# Five rungs

A module is a folder with a manifest, `fem-module.toml`, and code in any language. `fem new`
makes one that works from the first minute:

```sh
fem new --lang python linalg mylab.my_solver
fem new --lang cpp time_integrator mylab.my_scheme
```

The id is `<publisher>.<name>`; every one of the 14 [module types](../types/index.md), and `provider`, can
stand in the second place. Look for `TODO` in the code, and climb five rungs, each slower
and more thorough than the one before:

| Rung | What it finds | How |
|---|---|---|
| 1. Tests in your language | mistakes in your maths | `pytest` (`pip install pytest`), `ctest` |
| 2. `FakeKernel` | wrong messages, shapes and names | the same; no kernel needed |
| 3. `fem conform --level basic` | what goes wrong with the real kernel: memory, cancelling, error codes, units | seconds |
| 4. `fem conform --level strict` | wrong mathematics: orders, symmetry, exactness | seconds to minutes |
| 5. The standard examples | whether a whole simulation still gets the known answer | `fem test --examples .`, minutes |

The new module passes all five as it is, so you start green and stay green. (No standard example
has a place for a `bc`, `formulation` or `monolithic` module; there rung 5 is a problem of your own.) It also has a
file for GitHub Actions that runs rungs 1 to 4 on every push and rung 5 every night.

Between the rungs, use it in a problem of your own:

```sh
fem run problem.toml --dev --module-dir <the folder that holds the module's folder>
```

or in a standard example, which knows its answer. E1 is the smallest. The commands stand in a folder that has the
[`examples`](https://github.com/justaskedwhy/fem-kernel/tree/main/examples) of the repository next to that of the module:

| Type | Try it with |
|---|---|
| `linalg` | `fem run examples/E01_poisson/problem.toml --dev --module-dir . --set linalg.default.use=mylab.my_solver@^0.1` |
| `element` | the same with `--set fields.u.space.element=mylab.my_element@^0.1` |
| `quadrature` | the same with `--set fields.u.space.quadrature=mylab.my_quadrature@^0.1` |
| `function_space` | the same with `--set fields.u.space.function_space=mylab.my_space@^0.1` |
| `mesher` | the same with `--set mesher.use=mylab.my_mesher@^0.1 --set 'mesher.params={cells=4}'` |
| `postprocessor` | the same with `--set 'postprocessor=[{use="mylab.my_probe@^0.1"}]'` |
| `writer` | the same with `--set 'writer=[{use="mylab.my_writer@^0.1"}]'` |
| `time_integrator` | `fem run examples/E06_heat/problem.toml --dev --module-dir . --set time_integrator.use=mylab.my_scheme@^0.1 --set 'time_integrator.params={}'` |

The params of the old module stay in the file when only `use` changes, and `fem` refuses those that yours does not
have; that is why two of the commands replace `params` as well. `--set` cannot reach **one** entry of a list of tables, such as
the second `[[bc]]` or `[[postprocessor]]`: it replaces the whole list, as above, or you edit a copy of the file.

`--dev` lets a module run that has not passed rung 3. The results are then marked as
unverified. A relative `--module-dir` counts from the current folder. When a module with the same id
is installed in `modules/`, the one of `--module-dir` runs, and a line says so.

## How a module talks to the kernel

The kernel calls the operations of the module's interface, such as `setup` and `solve`, and
hands over arrays in shared memory, so nothing is copied. The module may call back while it
works: [services](../reference/services.md) assemble matrices, solve systems, evaluate
expressions and keep the history of a run.

There are three ways to connect. A Python module can use T0 and T1, a C++ module all three. The
code of an operation is the same in T1 and T2; in T0 there are no services, so a module that
calls back needs one of the others. In T0 nothing stays in memory between calls either: write
`checkpoint` and `restore`, as for [`--resume`](python.md#checkpoints), or use T1:

| Tier | | For |
|---|---|---|
| T0 | one start per call, HDF5 files in and out | existing programs |
| T1 | a process that stays, with messages over a socket and arrays in shared memory | Python, and C++ that may crash |
| T2 | a library inside the kernel | compiled code that is called often |

Modules never talk to each other. Everything goes through the kernel, which checks shapes,
units and ranges on the way.
