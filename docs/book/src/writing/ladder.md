# Five rungs

A module is a folder with a manifest, `fem-module.toml`, and code in any language. `fem new`
makes one that works from the first minute:

```sh
fem new --lang python linalg mylab.my_solver
fem new --lang cpp time_integrator mylab.my_scheme
```

The id is `<publisher>.<name>`; every one of the 14 [module types](../types/index.md) can
stand in the second place. Look for `TODO` in the code, and climb five rungs, each slower
and more thorough than the one before:

| Rung | What it finds | How |
|---|---|---|
| 1. Tests in your language | mistakes in your maths | `pytest`, `ctest` |
| 2. `FakeKernel` | wrong messages, shapes and names | the same; no kernel needed |
| 3. `fem conform --level basic` | what goes wrong with the real kernel: memory, cancelling, error codes, units | seconds |
| 4. `fem conform --level strict` | wrong mathematics: orders, symmetry, exactness | seconds to minutes |
| 5. The standard examples | whether a whole simulation still gets the known answer | `fem test --examples .`, minutes |

The new module passes all five as it is, so you start green and stay green. It also has a
file for GitHub Actions that runs rungs 1 to 4 on every push and rung 5 every night.

Between the rungs, use it in a problem of your own:

```sh
fem run problem.toml --dev --module-dir <the folder that holds the module's folder>
```

`--dev` lets a module run that has not passed rung 3. The results are then marked as
unverified.

## How a module talks to the kernel

The kernel calls the operations of the module's interface, such as `setup` and `solve`, and
hands over arrays in shared memory, so nothing is copied. The module may call back while it
works: [services](../reference/services.md) assemble matrices, solve systems, evaluate
expressions and keep the history of a run.

There are three ways to connect, and the same code works in all of them:

| Tier | | For |
|---|---|---|
| T0 | one start per call, HDF5 files in and out | existing programs |
| T1 | a process that stays, with messages over a socket and arrays in shared memory | Python, and C++ that may crash |
| T2 | a library inside the kernel | compiled code that is called often |

Modules never talk to each other. Everything goes through the kernel, which checks shapes,
units and ranges on the way.
