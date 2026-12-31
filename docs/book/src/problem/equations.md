# Equations

The kernel solves weak forms, everything left of `=` minus everything right of it. Every
field has a test function. With one field it is `v`. With several, write either one form
with `v_<field>` for each, or one form per field, in which `v`, `w` or `q`, as you like, is
the test function of that field:

```toml
[coefficients]
nu = 1.0
f = { expr = ["1", "0"] }

[equations]
define = ["eps = sym(grad(u))"]

[equations.weak_form]
u = "2*nu*inner(eps, sym(grad(v)))*dx - p*div(v)*dx = dot(f, v)*dx"
p = "q*div(u)*dx = 0"
```

`define` gives names to parts of a form, in order. A macro is a part with arguments:

```toml
[macros]
"eps(u)" = "sym(grad(u))"
"elastic(u, v, mu, lam)" = "2*mu*inner(eps(u), eps(v)) + lam*div(u)*div(v)"

[equations]
weak_form = "elastic(u, v, mu, lam)*dx = dot(f, v)*dx"
```
 [Stokes flow](../examples/E04_stokes.md)
shows a complete problem with two fields.

## What a form can hold

| | |
|---|---|
| Integrals | `*dx` over the cells, `*ds` over the boundary, `*dS` over the facets between cells; each also over tagged parts only, as in `*ds("left", "top")` |
| Derivatives | `grad`, `div`, `curl`; in time `dt(u)`, `dt2(u)` |
| Fractional derivatives | `dt_frac(u, 0.5)` (Caputo): needs a time integrator module with `densities = true`; none is included yet |
| Products | `*`, `inner(A, B)`, `dot(a, b)`, `outer`, `cross` |
| Matrices | `tr`, `det`, `inv`, `transpose` or `A.T`, `sym`, `skew`, `dev`, `cofac`, `Identity(2)` |
| Functions | `exp`, `log`, `sqrt`, `sin`, `cos`, `abs`, `min`, `max`, `pow` or `^`, `gamma`, `ifelse(c, a, b)` (a where c > 0, else b), `between(x, a, b)` (1 where x is from a to b, else 0) |
| Between cells | `jump(u)`, `avg(u)`, `u('+')`, `u('-')` |
| Known values | the coefficients, `x`, `t`, the normal `n` and the cell size `cell_size` |

Some operators have a sign, for forms that look as they do on paper:

| Sign | is | Sign | is |
|---|---|---|---|
| `∇u` | `grad(u)` | `a·b` | `dot(a, b)` |
| `∇·u` | `div(u)` | `A:B` | `inner(A, B)` |
| `∇×u` | `curl(u)` | `a×b` | `cross(a, b)` |
| | | `a⊗b` | `outer(a, b)` |

The form is checked before anything runs: shapes, units, and that every term has exactly
one test function. It may be nonlinear in the unknowns; the kernel derives the Jacobian
itself.

## How the integrals are computed

Every integral is a sum over the points of a quadrature rule, which is exact for polynomials up to some degree. The kernel
chooses that degree for each integral, and `fem check` prints it:

```text
quadrature of dx for u: degree 2 for the matrix, 3 for the vector
```

It is the degree of the test function plus that of the unknown, plus the highest one of what else stands in the integral.
There a field counts with its degree, and a coefficient that is an expression, and `x` written in the form, with one more
than the test function. Only the highest one counts: powers and products are not added up, so a form with `u^5`, or a
coefficient that jumps or rises steeply inside a cell, is integrated only roughly. On coarse cells that can be seen in the answer.
In a nonlinear problem the matrix has the degree of the residual, and equations that share a field all have the highest
degree of any of them.

To see whether it matters, set a higher degree for all integrals and compare:

```toml
[equations]
weak_form = "..."
quadrature_degree = 8
```

An integral that reads a `qp_state` field keeps the points of that field.

## Conventions

- **`grad(u)[i, j]` is ∂u<sub>i</sub>/∂x<sub>j</sub>**: a row for each component, a column for each direction. So the
  convection term (w · ∇)u is `dot(grad(u), w)`, and `F = Identity(3) + grad(u)` is the deformation
  gradient.
- **`*` between two matrices is the matrix product**, and between a matrix and a vector it is the matrix
  applied to the vector. The product with two sums is `inner(A, B)`, which gives a number.
- **All integrals are over the mesh as it was made.** `dx`, `ds`, `n` and `grad` never move with a
  displacement. A constant load on a side is then a dead load: it keeps its direction and its total. One
  that follows the body has to be [written with F](large-strain.md#a-pressure-that-follows-the-surface).
- **`x` is the whole point in a form**, a vector with 2 or 3 components, and there is no `y` or `z`. In
  an `{ expr = "..." }` of the problem file it is different: there `x`, `y` and `z` are numbers.
  Put what depends on them into a [coefficient](values.md#expressions).
- **`'+'` is the cell with the lower number**, and `n('+')` points out of it into the `'-'` cell; `jump(u)` is
  `u('+') - u('-')`. The numbers come from the mesh, so which side is `'+'` can change along a line and from one mesh to the
  next. Use only forms that do not change when the sides swap. `inner(avg(grad(u)), n('+'))*jump(v)*dS` is one: `n('+')`
  and `jump(v)` both change their sign. `g*jump(v)*dS`, a load on the line between two parts, is not.
- **There is no indexing.** `u[0]` is not in the language. Take a component with a constant vector,
  `ex = [1, 0]` in `[coefficients]` and `dot(u, ex)` in the form, and an entry of a matrix with
  `inner(grad(u), exy)`, where `exy = [[0, 1], [0, 0]]` picks ∂u<sub>x</sub>/∂y.
- **There is no derivative of an energy.** Write the stress; the kernel derives the tangent from it.
- **Time is `t`.** It may stand in a form, `sin(t)*v*ds("right")`, or in a coefficient. In a problem with units it is a
  time, so `sin(omega*t)` needs an `omega` in `s^-1`. In an `expr` it is a plain number, in the unit of
  time of the problem.

Several of these at once: water that flows through a channel with the velocity `w`, with a heat source
that swings in time.

```toml
schema = "fem.problem/1.0"

[geometry]
shape = "rectangle"
size = ["2 m", "1 m"]

[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = [16, 8] }

[fields.T]
space = { degree = 1 }
units = "K"

[coefficients]
rho_c = "4.2e6 J*m^-3*K^-1"
k = "0.6 W*m^-1*K^-1"
w = ["1e-6 m/s", "0 m/s"]
omega = "1e-5 s^-1"
q0 = "2 W/m^3"

[equations]
define = ["q = q0*(1 + sin(omega*t))"]
weak_form = """
rho_c*dt(T)*v*dx + rho_c*dot(w, grad(T))*v*dx + k*inner(grad(T), grad(v))*dx = q*v*dx
"""

[[bc]]
field = "T"
on = "left"
value = "290 K"

[initial.T]
value = "290 K"

[time]
end = "10 h"
dt0 = "0.5 h"

[time_integrator]
use = "fem.ref.bdf@^1"

[linalg.default]
use = "fem.ref.direct@^1"

[[postprocessor]]
use = "fem.ref.probe@^1"
params = { points = [["2 m", "0.5 m"]] }
```

## Operators of modules

An installed module may add operators. In the form they are called by their name, like the
built-in ones:

```toml
[equations]
weak_form = "dt(u)*v*dx + q*past(u, c)*v*dx = f*v*dx"

[[service_provider]]            # the module that computes it
use = "mylab.memory@^1"
```

Without the table `fem check` refuses the form with `plan.service_missing`. Every operator has a class, which says what it acts on. An operator of the class `space` gets
the values at the points of a cell. One of the class `time` gets the whole history of an
unknown, which is its first argument, for equations with memory. More labels may follow, such as
`time.memory.exponential`. `fem modules list --class time` lists the installed operators of a
class and of those below it.

The full name of an operator is `<module id>:<name>`. When two modules have an operator of the
same name, or when you want a shorter one or a sign, `[operators]` says which is meant:

```toml
[operators]
past = "mylab.memory:past"
"Ψ" = "mylab.memory:past"
```

A name of your own cannot be the one of a built-in operator.

## Conditions on the boundary

A **given value** (Dirichlet) is a table:

```toml
[[bc]]
field = "u"
on = ["left", "right"]          # tags of the mesh
value = { expr = "sin(pi*y)" }

[[bc]]
field = "d"
on = "bottom"
value = 0
params = { component = "y" }    # only the second component; 1 says the same

[[constraint]]
kind = "periodic"
pairs = [["left", "right"]]
```

Two `[[bc]]` for the same component of a field on the same side are an error, also when one of them comes from an
`include`. Where two sides meet, in a corner or along an edge, their values may differ. There **the first `[[bc]]`
counts**, those of included files before those of the file itself, and the run warns with `bc.shared`, which names both
tables. On a coarse mesh that choice can be seen in the answer: with a moving lid at 1 on a box with walls at 0, put
the walls first when the lid must not reach into the corners. What a [bc module](../types/bc.md) or a `[[constraint]]` says
must agree with the other conditions; if not, the run ends with `space.constraint_conflict`.

A **given flux or force** is part of the form, as a `ds` term. Integrating by parts leaves an integral over
the boundary on the left, and it goes to the right of the `=` sign with a plus. With `n` the outer
normal:

| Equation | What `g` is | On the right of `=` | A plus means |
|---|---|---|---|
| -div(k grad T) = f | k ∂T/∂n, in W/m² | `+ g*v*ds("right")` | heat flows **into** the body |
| -div(σ) = f | the traction σ n, in Pa | `+ dot(g, v)*ds("right")` | a force on the body in the direction of `g` |
| the same, under a pressure `p` | -p n | `- p*dot(n, v)*ds("right")` | `p` pushes on the body |

An **exchange with the surroundings** (Robin), such as cooling by air of the temperature `T_air`, is a flux that
depends on the unknown: g = h (T_air - T). The part with the unknown is stiffness, and it can stand on
either side of `=`, with the sign that belongs there:

```toml
[equations]
weak_form = """
k*inner(grad(T), grad(v))*dx + h*T*v*ds("right")
  = q*v*ds("left") + h*T_air*v*ds("right")
"""
```

| Condition | Left of `=` | Right of `=` |
|---|---|---|
| k ∂T/∂n = h (T_air - T) | `+ h*T*v*ds` | `+ h*T_air*v*ds` |
| k ∂u/∂n + α u = r | `+ alpha*u*v*ds` | `+ r*v*ds` |
| a spring under a body, σ n = -c u, with c in N/m³ | `+ c*dot(u, v)*ds` | |

A plus on the left takes energy away. With a minus there the boundary feeds the solution, and the matrix
may be singular.

**Without a condition** a side is free: no flux, no force. Nothing has to be written for it.
[E18](../examples/E18_flux_and_robin.md) has all four kinds on one rectangle, and a wall with a heat flux and
cooling in SI units. In [E19](../examples/E19_vibrating_cantilever.md) a traction changes in time.

## Parts of the domain and materials

`dx`, `ds` and `dS` take the names of tags. A mesh with a tag for each material, as
[from Gmsh](gmsh.md), gets a term for each:

```toml
[equations]
weak_form = """
k_brick*inner(grad(T), grad(v))*dx("brick") + k_wool*inner(grad(T), grad(v))*dx("wool")
  = q*v*ds("left")
"""
```

- `dx("brick", "wool")` is over both, `dx` over all cells. Cells that no term has make the matrix singular.
- `ds` is for the boundary only. `ds("joint")` of a line inside the domain is refused.
- `dS("joint")` is over the facets between two cells. A function may have two values there, so say which one:
  a heat source `s` in W/m² in the joint is `+ s*avg(v)*dS("joint")`.

The box mesher tags only the sides. There a coefficient can tell the materials apart. Let the cells end where the
material does:

```toml
schema = "fem.problem/1.0"

[geometry]
shape = "rectangle"
size = ["0.2 m", "0.1 m"]

[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = [8, 4] }

[fields.T]
space = { degree = 1 }
units = "K"

# Brick for x < 0.1 m, wool behind it. In an expression x counts in metres.
[coefficients]
k = { expr = "ifelse(0.1 - x, 0.8, 0.04)", units = "W*m^-1*K^-1" }
q = "10 W/m^2"

[equations]
weak_form = 'k*inner(grad(T), grad(v))*dx = q*v*ds("left")'

[[bc]]
field = "T"
on = "right"
value = "280 K"

[linalg.default]
use = "fem.ref.direct@^1"

[[postprocessor]]
use = "fem.ref.probe@^1"
params = { points = [["0 m", "0.05 m"]] }

[expect]
"probe.T[0]" = { value = "306.25 K", rtol = 1e-9 }    # 280 + 10*(0.1/0.8 + 0.1/0.04)
```

A number instead of a name means the tag with that number: `ds(2)`, `dx(1)`, `on = 2`. In a mesh from
[Gmsh](gmsh.md) these are the numbers of the physical groups, as the file has them; the box mesher numbers its
sides itself, so use their names there.

## A module in place of the form

A formulation module computes the element matrices itself, for equations that the language
above cannot say:

```toml
[equations]
use = "mylab.my_formulation@^0.1"
params = { k = 2.0 }
```

[Its page](../types/formulation.md) says what it gets and returns.

## Speed

The kernel evaluates forms with its own evaluator, which is exact and general. A
[form compiler](../types/form_compiler.md) module can turn them into machine code. The
kernel compares what it gets with its own evaluator, uses it when they agree, and keeps it
for the next run.
