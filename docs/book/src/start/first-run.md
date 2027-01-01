# A first run

Example E1 solves the Poisson equation on the unit square,

\\[ -\Delta u = f, \qquad u = 0 \text{ on the boundary}, \\]

with a load made so that the exact answer is \\( u = \sin(\pi x) \sin(\pi y) \\).

```sh
fem run examples/E01_poisson/problem.toml
```

It ends with something like

```text
expect pass convergence: 1.970821 (expected 2 within 1.00e-1)
expect pass convergence.h1: 0.987276 (expected 1 within 1.00e-1)
solver default: fem.ref.direct@1.0.0 (sparse Cholesky (faer)), 5 solves, 9 iterations
size: 8192 cells, 4225 unknowns
errors 0, warnings 0
run ok: 0 steps, 1 outputs: examples/E01_poisson/runs/20261224T061248Z_c4cc216e
```

The kernel solved the problem on five meshes, each twice as fine as the one before, and
measured how fast the error falls. It should fall with order 2, and does. The next lines say
which solver it used and how big the finest problem was, and the last one where the results are.

## The problem file

<!-- gen: file examples/E01_poisson/problem.toml -->

```toml
# E1: Poisson on the unit square with an exact solution. P1 on triangles.
# The other files in this folder change only the element and the cells.
schema = "fem.problem/1.0"

[meta]
name = "E1 Poisson"
description = "-laplace(u) = f on the unit square, u = sin(pi x) sin(pi y)"

[units]
system = "nondimensional"

[geometry]
shape = "square"

[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 4, cell = "tri" }

[fields.u]
space = { degree = 1 }
units = "1"

[coefficients]
f = { expr = "2*pi^2*sin(pi*x)*sin(pi*y)" }

[equations]
weak_form = "inner(grad(u), grad(v))*dx = f*v*dx"

[[bc]]
field = "u"
on = ["left", "right", "bottom", "top"]
value = 0

[linalg.default]
use = "fem.ref.direct@^1"

[expect.exact]
u = { expr = "sin(pi*x)*sin(pi*y)" }

[expect.convergence]
quantity = "error.l2"
vary = "mesh.refine"
levels = 5
rate = { value = 2.0, tol = 0.1 }

[expect.convergence.h1]
quantity = "error.grad"
rate = { value = 1.0, tol = 0.1 }
```

<!-- /gen -->

- `[geometry]` and `[mesher]`: what the domain is, and the module that meshes it.
- `[fields.u]`: the unknown, here with linear elements. `units = "1"` says that it has none.
- `[equations]`: the weak form, much as on paper. `v` is the test function of `u`.
- `[[bc]]`: the values on the boundary. `left` and the others are tags of the mesh.
- `[linalg.default]`: the module that solves the linear systems.
- `[expect]`: what the answer should be. Only examples and tests have it.

`use = "fem.ref.direct@^1"` names a module and the versions you accept: 1.0 or newer, but
not 2.0.

Every run writes files for ParaView, unless you choose another `[[writer]]`:
`fem view examples/E01_poisson/runs/<name>`.

## Trying things out

`--set` changes one value without touching the file:

```sh
fem run examples/E01_poisson/problem.toml --set mesher.params.cell=quad
fem run examples/E01_poisson/problem.toml --set fields.u.space.degree=2
```

The second one fails with exit code 5: the error now falls with order 3, and the file says
2. `fem check` does everything up to the first computation, which finds most mistakes in no
time:

```sh
fem check examples/E01_poisson/problem.toml
```

Mistakes are shown where they are, with a guess at what you meant:

```text
error[schema.unknown_key]: unknown key `degre` in [fields.u.space]
   ┌─ problem.toml:20:11
   │
20 │ space = { degre = 1 }
   │           ^^^^^ did you mean `degree`?
   │
   = help: keys allowed here: components, degree, element, function_space, mixed, quadrature
   = see: fem explain schema.unknown_key
```

`fem explain` with the code between the brackets says more: what usually leads to it, how to
fix it, and an example. [Error codes](../reference/errors.md) lists them all.

## Looking at the result

Every run gets a folder of its own under `runs/`, next to the problem file, and nothing is
ever overwritten. [The run folder](../reference/run-folder.md) says what is in it. For a
summary:

```sh
fem report examples/E01_poisson/runs/20261224T061248Z_c4cc216e
```

For pictures, a run needs a writer. Example E6, the heat equation, has one:

```toml
[[writer]]
use = "fem.ref.vtkhdf@^1"
```

```sh
fem run examples/E06_heat/problem.toml --out heat
fem view examples/E06_heat/runs/heat      # opens ParaView
```

To read numbers in Python, open `results.h5`:

```python
import h5py

with h5py.File("examples/E06_heat/runs/heat/results.h5") as f:
    u = f["objects/u_nodes_000004/values"][:]  # the values at the mesh nodes
    print(u.max(), f["objects/u_nodes_000004/values"].attrs["unit"])
```
