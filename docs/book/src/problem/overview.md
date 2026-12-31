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
| `[adapt]` | [a finer mesh where the error is large](#a-finer-mesh-where-it-matters) |
| `[eigen]` | an [eigenvalue problem](time.md#eigenvalues) instead of `[equations]` |
| `[nonlinear]` | when [Newton's method](time.md#nonlinear-equations) stops |
| `[linalg.default]`, `[linalg.eigen]` | the solvers |
| `[[postprocessor]]`, `[[writer]]`, `[output]` | what is computed from the solution and written |
| `[checkpoint]` | how often the state is saved, for `--resume` |
| `[runtime]`, `[memory]` | cores and memory; [settings](../reference/settings.md) |
| `[expect]` | [the known answer](expect.md) |

`fem keys` prints this list, and `fem keys <table>` what is in one of them.
[All keys](reference.md) has everything on one page.

## Slots

A table with `use` is a slot. It takes a module of one type:

```toml
[linalg.default]
use = "fem.ref.cg_amg@^1"        # id @ versions
params = { rtol = 1e-10 }        # checked against the module's own list
fallback = "fem.ref.direct@^1"   # used when the first one fails
timeout = "10 min"               # the longest time one call may take
```

`fem modules show fem.ref.cg_amg` lists what a module takes. A call that takes longer than its
`timeout` ends the run with the error `transport.timeout`. A module may bring a limit of its own
in its manifest; without either there is none.

The versions follow [Cargo's rules](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html):
`^1` is 1.0 or newer below 2.0, `^0.1` is 0.1.0 or newer below 0.2, `=1.2.3` is only that
one. `modules.lock` in the project folder keeps the exact version and content that you
used; see [publishing](../writing/publishing.md).

The kernel has its own Lagrange elements, Gauss rules, dof numbering, boundary conditions
and form evaluator, so `element`, `quadrature`, `function_space`, `form_compiler` and the
`use` of a `[[bc]]` may stay empty.

## Solvers

`fem.ref.direct` factorizes the matrix, `fem.ref.cg_amg` iterates and is the choice for large
problems. Both take the method that fits the matrix: for a symmetric one Cholesky or
conjugate gradients, which are the fastest, and LU or GMRES when that fails or the matrix is
not symmetric. `fem.ref.direct` goes straight to LU when a diagonal entry is not positive. To choose yourself, name it:

```toml
[linalg.default]
use = "fem.ref.direct@^1"
params = { method = "lu" }       # or "cholesky"; "cg" or "gmres" for fem.ref.cg_amg
```

`report.json` lists the methods that solved the systems under `linalg`, and in `fell_back` how
often the first choice failed.

## A finer mesh where it matters

With `[adapt]` the kernel solves, lets a postprocessor estimate the error of every cell, has a
mesh transform split the worst cells, and solves again:

```toml
[[postprocessor]]
use = "fem.ref.zz@^1"          # compares the gradient with a smoother one

[adapt]
levels = 8                     # at most this many meshes
tolerance = 0.02               # enough when the estimate is this small
max_cells = 200_000            # enough when the mesh has this many cells

[adapt.refine]                 # this is what an empty table does
use = "fem.ref.refine@^1"
params = { theta = 0.5 }       # the worst cells, with half of the squared error
```

The estimate of `fem.ref.zz` is relative: 0.02 is two percent of the norm of the gradient. For a
displacement give it `params = { of = "sym_gradient" }`, the strain: the gradient of a beam that bends is nearly all
rotation, which carries no stress, and the estimate looks small while the strain is wrong. With
elements of degree 1 and 2 it is close to the true error; from degree 3 on it is too large where the
solution has a corner, up to about twice. When
the meshes run out before the `tolerance` is met, the run ends with the warning
`adapt.tolerance`. With several postprocessors that estimate, or several fields, say which one
counts with `indicator` and `field`.

Each solve starts from the solution on the mesh before, which saves Newton iterations. The
output is that of the last mesh, and it has the estimate of every cell. `report.json` lists the
cells, unknowns and estimate of every mesh under `adapt`. A problem in time is solved from its
start on every mesh; the mesh does not change between time steps.

Here `fem.ref.refine` splits only cells with straight sides, and leaves hanging nodes, to which
the kernel fits the solution. [E15](../examples/E15_adaptive_l_shape.md) is an example.

### Curved boundaries

Refining does not improve a curved boundary: new points lie on the sides of the old cells, so a disc of 8 triangles stays
an octagon, and the error stops falling at that of the octagon. Make finer meshes with Gmsh, use a
curved mesh (cells of order 2), or tell `fem.ref.refine` what the boundary is:

```toml
[[mesh_transform]]
use = "fem.ref.refine@^1"
params = { levels = 1, sphere = { tag = "rim", radius = 1.0, center = [0, 0] } }
```

The points on the facets with this tag then move to the circle in 2D, and to the sphere in 3D. With `axis = [0, 0, 1]` they
move to a cylinder around the line through `center`. A study with `vary = "mesh.refine"` applies the table again for each level;
for `[adapt]` give them in `[adapt.refine]`.

## Surfaces and polygons

The cells of a mesh file may have fewer dimensions than their coordinates: triangles in space
make a surface. `grad` is then the gradient along the cells. `fem.ref.refine` can move the points
of a surface out to a sphere or a cylinder, as in [E16](../examples/E16_sphere.md).

A mesh of a module may also have polygons, convex and with 3 to 32 sides. The kernel has linear
functions for them, and [element](../types/element.md) and [quadrature](../types/quadrature.md)
modules with the capability `polytopes` can bring their own.

## Several files

`include` puts other files in front of this one. The kernel makes one document of them, and only that is checked. For
one key the file itself wins:

```toml
# p2.toml: the same problem with quadratic elements
schema = "fem.problem/1.0"
include = ["problem.toml"]

[fields.u]
space = { degree = 2 }
```

Lists of tables **add up**: `[[bc]]`, `[[constraint]]`, `[[postprocessor]]`, `[[writer]]` and the others. The
entries of the included files come first, then those of the file itself:

```toml
# load.toml: everything of beam.toml, and one more condition
schema = "fem.problem/1.0"
include = ["beam.toml"]

[[bc]]
field = "u"
on = "right"
value = ["0 m", "-1 mm"]
```

So an entry of an included file cannot be taken out again. Keep in the shared file what all problems have, and
put the rest into the files that include it.

- `fem check` says which keys a file replaces: `fields.u.space.degree: p2.toml:6 replaces problem.toml:12`.
- `fem check --expanded` prints the whole document, with the file and line of what is from another file.
- Messages point to the line in the file where a value is written, and say which file includes it.
- Two included files may not set the same key to different values, because neither goes before the other.
- An included file can have an `include` of its own; its paths count from the folder it is in.

`runs/<name>/problem.toml` is the whole document.
