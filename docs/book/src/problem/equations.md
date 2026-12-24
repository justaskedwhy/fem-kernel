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

The form is checked before anything runs: shapes, units, and that every term has exactly
one test function. It may be nonlinear in the unknowns; the kernel derives the Jacobian
itself.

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
