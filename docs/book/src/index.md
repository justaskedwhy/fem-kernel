# The FEM kernel

A finite element framework in two parts:

- **The kernel** is a program, `fem`. It reads a problem file, plans the run, assembles
  the equations, keeps the memory, checks everything that goes in and out, and writes the
  results.
- **Modules** do the rest: meshing, elements, solvers, time stepping, output. Each fills one
  slot of the pipeline, in any language, and a slot takes any module of its type.

So a new method can be tried where it matters, in a complete simulation, by writing only
the part that is new. Everything around it stays the same, and the
[standard examples](examples/index.md) say whether the answer is still right.

```toml
[linalg.default]
use = "fem.ref.direct@^1"       # today a sparse LU,
# use = "mylab.my_solver@^0.1"  # tomorrow your own
```

## Where to start

| You want to | Read |
|---|---|
| solve a problem | [Installing](start/install.md), [a first run](start/first-run.md), then [problem files](problem/overview.md) |
| write a module | [Five rungs](writing/ladder.md), then [Python](writing/python.md) or [C++](writing/cpp.md) |
| know what a module of some type must do | [Module types](types/index.md) |
| look something up | [All keys of a problem file](problem/reference.md), [commands](reference/cli.md), [error codes](reference/errors.md) |

## What it does and does not do

One machine, Linux or macOS, from one core to all of them. Meshes of segments, triangles,
quadrilaterals, tetrahedra, hexahedra, wedges and pyramids, with Lagrange elements up to
order 4. Stationary, time-dependent, nonlinear and eigenvalue problems. Units are part of
every number: they are checked, and brought into one system when the file is loaded.

There is no support for Windows, several machines or graphics cards yet. What the kernel
knows about but refuses to run is listed in
[`docs/deferred.md`](https://github.com/justaskedwhy/fem-kernel/blob/main/docs/deferred.md).
