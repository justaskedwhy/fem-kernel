# Solids at large strain

A solid that changes its shape a lot needs a nonlinear form, Newton's method and some care with the load.
This page pulls and pushes a block of rubber, 10 cm wide, that is glued to a plate at `back`. Start your
own from it, or from the standard example with a known solution:

```sh
fem new problem block --from E10
```

## The problem file

<!-- gen: file docs/book/code/block.toml -->

```toml
schema = "fem.problem/1.0"

[geometry]
shape = "cube"
size = "0.1 m"

[mesher]
use = "fem.ref.box_mesher@^1"
params = { cells = 4, cell = "hex" }

[fields.u]
space = { degree = 2, components = 3 }
units = "m"

# lambda and mu are those of small strain. g is the force per area of the undeformed
# block at its front side (z = 0.1 m), along z. A plus pulls.
[coefficients]
mu = "1 MPa"
lambda = "2 MPa"
g = ["0 MPa", "0 MPa", "1 MPa"]

# F is the deformation gradient and P the first Piola-Kirchhoff stress of a
# compressible Neo-Hookean material. The kernel derives the tangent itself.
[equations]
define = [
  "F = Identity(3) + grad(u)",
  "J = det(F)",
  "P = mu*(F - inv(F).T) + lambda*log(J)*inv(F).T",
]
weak_form = 'inner(P, grad(v))*dx = dot(g, v)*ds("front")'

[[bc]]
field = "u"
on = "back"
value = ["0 m", "0 m", "0 m"]

[linalg.default]
use = "fem.ref.direct@^1"

[[postprocessor]]
use = "fem.ref.probe@^1"
params = { points = [["5 cm", "5 cm", "10 cm"]] }
```

<!-- /gen -->

`fem run block.toml` ends with

```text
probe.u[0][2] = 0.047894 m
newton: at most 5 iterations
```

- **The mesh is the undeformed body.** `dx`, `ds`, `grad` and the normal `n` belong to it. That is why the stress
  is the first Piola-Kirchhoff stress `P`: force per area of the undeformed body.
- **`g` is a dead load.** It keeps its direction, and it is a force per undeformed area. For a pressure that
  follows the surface see [below](#a-pressure-that-follows-the-surface).
- **Write the stress, not the energy.** There is no derivative of an energy in a form. You derive `P` on paper, and
  the kernel derives the tangent from `P`.
- A Cauchy stress `sigma` that you want to put in is `P = J*sigma*inv(F).T`. `*` is the matrix product here.

## When Newton's method does not converge

Pull five times harder, with 5 MPa:

```text
error[nonlinear.diverged]: Newton diverged in iteration 4 at t = 0: the residual went from 6.1e3 to inf
```

A full step went so far that a cell was turned inside out, and `log(J)` of a negative `J` is no number. Two
things help. Try them in this order.

**1. Line search.** One line. It halves the step until the residual goes down:

```toml
[nonlinear]
line_search = true
```

**2. Load steps.** Give the load a factor that grows with `t`, and the problem a `[time]` table. No integrator is needed,
because nothing depends on the rate: `t` is only the load factor, and each step starts from the last solution.

```toml
[coefficients]
g = { expr = ["0", "0", "5*t"], units = "MPa" }     # in an expression, t counts in seconds

[time]
end = "1 s"
dt0 = "0.1 s"       # ten load steps
```

Both give the same answer:

| Load | At once | With line search | Load steps |
|---|---|---|---|
| 1 MPa | 5 iterations, 0.047894 m | | |
| 3 MPa | 6 iterations, 0.208526 m | 6 iterations, 0.208526 m | 5 steps, at most 4 iterations each, 0.208526 m |
| 5 MPa | diverges | 8 iterations, 0.400969 m | 10 steps, at most 5 iterations each, 0.400969 m |

Line search is cheaper. Load steps also show the way to the end, one output for each step with
`[output] times = { every_steps = 1 }`, and they stay on the path that the real body takes, which matters
when there is more than one solution. You can use both together. `on_numerical = "retry_smaller_dt"` is for time
integrators and does not work with load steps, so choose `dt0` small enough yourself.

## Reading the residuals

`report.json` in the [run folder](../reference/run-folder.md) has the residual of every iteration of every load step under `stats.newton`; `fem report` prints them,
and `fem run -v` shows them while it runs. For the pull with 1 MPa in one step:

```text
1.4e3   5.2e2   2.9e1   1.4e-1   2.3e-6   4.9e-12
```

Near the solution the number of correct digits doubles with each iteration: 1.4e-1, then 2.3e-6, then
4.9e-12. That is what an exact tangent gives.

| What you see | What it means |
|---|---|
| goes down slowly at first, then very fast | all is well |
| goes down by the same factor each time, to the end | the tangent is not exact: `jacobian_every` above 1, or a module whose matrix is not the derivative of its vector |
| goes up and down, or to `inf` | too far from the solution: line search, then load steps |
| stands still at a small value, with the warning `nonlinear.round_off` | the end of what 16 digits can do. The solution is fine |
| stands still at a large value with line search | there may be no solution near: a limit load, or buckling |

## Pushing: buckling

Push with 0.4 MPa (`g = ["0 MPa", "0 MPa", "-0.4 MPa"]`) and the block gets 1.27 cm shorter. Push with 0.6 MPa in load steps and there is an
answer too, but with a warning:

```text
warning[linalg.not_positive_definite]: linalg.default: the matrix is not positive definite:
check the signs of the material values, or the solid may have buckled
```

At a stable equilibrium the tangent is positive definite. If it is not **at the end of a load step**, the straight shape is
no longer stable, and the real block bends to the side. The kernel finds the straight one all the same,
because the mesh and the load are perfectly symmetric. In steps of 0.05 MPa the warning first comes at 0.55 MPa. Euler's
formula for a column that is clamped at one end gives π² E I / (4 L²) / A = 0.55 MPa with the E of small strain,
2.67 MPa. For a block as thick as it is long that close match is luck.

What to do about the warning:

- With the load put on at once, it can come from an iteration on the way, where nothing is in equilibrium: the pull with 3 MPa
  warns at once, and not in five steps. **Repeat the run in load steps.** If the warning goes away, all was well.
- If it stays, look for the load where it begins: make `end` in `[time]` smaller until it goes.
- To follow the bent shape, break the symmetry with a small side load, such as a thousandth of `g`.
- It also comes from a wrong sign in the material or the form. Then it comes for the smallest load too.

## A pressure that follows the surface

The force of a pressure `p` on the deformed surface, written on the undeformed one, is
-p J F<sup>-T</sup> n (Nanson's formula). On the right of the `=` sign, with `n` the outer normal:

```toml
[equations]
weak_form = 'inner(P, grad(v))*dx = -p*J*dot(inv(F).T*n, v)*ds("front")'
```

Its derivative is part of the tangent, which is then not symmetric in general. The solver sees that by itself.

## Other things to know

- Nearly incompressible material (`lambda` a hundred times `mu` or more) locks: the body looks far too stiff. `degree = 2`
  helps up to a point. Beyond that take the pressure as a second unknown, as `nearly_incompressible.toml` of
  [E3](../examples/E03_cooks_membrane.md) does for small strain.
- Refine the mesh once and compare. `--set mesher.params.cells=8` gives 0.047955 m for the pull with 1 MPa.
- A material whose stress depends on its history needs a
  [formulation module](../types/formulation.md) with a state of its own.
