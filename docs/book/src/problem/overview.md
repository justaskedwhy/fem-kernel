# Problem files

A problem file is [TOML](https://toml.io). It says what to solve, which module fills each
slot, and how the run behaves. This is one with units, time steps and output:

```toml
schema = "fem.problem/1.0"

[geometry]
shape = "rectangle"
size = ["1 m", "0.5 m"]

[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = [32, 16], cell = "quad" }

[fields.T]
space = { degree = 2 }
units = "K"

[coefficients]
rho = "7800 kg*m^-3"
cp = "460 J*kg^-1*K^-1"
k = "45 W*m^-1*K^-1"
flux = "2000 W*m^-2"

[equations]
weak_form = """
rho*cp*dt(T)*v*dx + k*inner(grad(T), grad(v))*dx = flux*v*ds("right")
"""

[[bc]]
field = "T"
on = "left"
value = "300 K"

[initial.T]
value = "300 K"

[time]
end = "600 s"
dt0 = "10 s"

[time_integrator]
use = "fem.ref.bdf@^1"
params = { order = 2 }

[output]
times = { every = "60 s" }

[[writer]]
use = "fem.ref.vtkhdf@^1"

[linalg.default]
use = "fem.ref.direct@^1"
```

## The tables

| Table | |
|---|---|
| `[units]` | `system = "nondimensional"` makes every plain number dimensionless; [units](values.md#units) |
| `[geometry]` | the domain, in words the mesher knows: a shape and a size, or files |
| `[mesher]`, `[[mesh_transform]]` | the first mesh, and what changes it |
| `[fields.<name>]` | an unknown: its space and unit |
| `[coefficients]` | what the equation uses besides the unknowns; [values](values.md) |
| `[equations]` | the [weak form](equations.md), or a formulation module |
| `[[bc]]`, `[[constraint]]` | boundary values, and periodic sides |
| `[initial.<field>]` | the state at the start |
| `[time]`, `[time_integrator]` | [time steps](time.md) |
| `[eigen]` | an [eigenvalue problem](time.md#eigenvalues) instead of `[equations]` |
| `[nonlinear]` | when [Newton's method](time.md#nonlinear-equations) stops |
| `[linalg.default]`, `[linalg.eigen]` | the solvers |
| `[[postprocessor]]`, `[[writer]]`, `[output]` | what is computed from the solution and written |
| `[checkpoint]` | how often the state is saved, for `--resume` |
| `[runtime]`, `[memory]` | cores and memory; [settings](../reference/settings.md) |
| `[expect]` | [the known answer](expect.md) |

[All keys](reference.md) lists everything in them.

## Slots

A table with `use` is a slot. It takes a module of one type:

```toml
[linalg.default]
use = "fem.ref.cg_amg@^1"        # id @ versions
params = { rtol = 1e-10 }        # checked against the module's own list
fallback = "fem.ref.direct@^1"   # used when the first one fails
```

The versions follow [Cargo's rules](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html):
`^1` is 1.0 or newer below 2.0, `^0.1` is 0.1.0 or newer below 0.2, `=1.2.3` is only that
one. `modules.lock` in the project folder keeps the exact version and content that you
used; see [publishing](../writing/publishing.md).

The kernel has its own Lagrange elements, Gauss rules, dof numbering, boundary conditions
and form evaluator, so `element`, `quadrature`, `function_space`, `form_compiler` and the
`use` of a `[[bc]]` may stay empty.

## Several files

`include` merges other files into this one. What the file itself says wins:

```toml
# p2.toml: the same problem with quadratic elements
schema = "fem.problem/1.0"
include = ["problem.toml"]

[fields.u]
space = { degree = 2 }
```

Two included files may not set the same key. `runs/<name>/problem.toml` is the merged file.
