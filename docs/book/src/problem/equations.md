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
| Integrals | `*dx` over the cells, `*ds` over the boundary, `*ds("left", "top")` over tagged parts, `*dS` over the facets between cells |
| Derivatives | `grad`, `div`, `curl`; in time `dt(u)`, `dt2(u)`, `dt_frac(u, 0.5)` (Caputo) |
| Products | `*`, `inner(A, B)`, `dot(a, b)`, `outer`, `cross` |
| Matrices | `tr`, `det`, `inv`, `transpose` or `A.T`, `sym`, `skew`, `dev`, `cofac`, `Identity(2)` |
| Functions | `exp`, `log`, `sqrt`, `sin`, `cos`, `abs`, `min`, `max`, `pow` or `^`, `gamma`, `ifelse`, `indicator` |
| Between cells | `jump(u)`, `avg(u)`, `u('+')`, `u('-')` |
| Known values | the coefficients, `x`, `t`, the normal `n` and the cell size `h` |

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

## Operators of modules

An installed module may add operators. In the form they are called by their name, like the
built-in ones:

```toml
[equations]
weak_form = "dt(u)*v*dx + q*past(u, c)*v*dx = f*v*dx"
```

Every operator has a class, which says what it acts on. An operator of the class `space` gets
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

## Boundary conditions

```toml
[[bc]]
field = "u"
on = ["left", "right"]          # tags of the mesh
value = { expr = "sin(pi*y)" }

[[bc]]
field = "d"
on = "bottom"
value = 0
params = { component = 1 }      # only the second component

[[constraint]]
kind = "periodic"
pairs = [["left", "right"]]
```

A number instead of a name means the tag with that number: `ds(2)`, `dx(1)`, `on = 2`. In a mesh from
Gmsh these are the numbers of the physical groups, as the file has them; the box mesher numbers its
sides itself, so use their names there.

Fluxes and tractions are part of the form, as `ds` terms. Without either, a boundary is
free: the natural condition of the form holds.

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
