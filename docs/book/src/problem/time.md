# Time, eigenvalues and Newton

## Time steps

A form with `dt(u)` or `dt2(u)` needs a time range, a time integrator and the state at the
start:

```toml
[time]
end = 0.5
dt0 = 0.05          # the first step; an adaptive integrator goes on from there

[time_integrator]
use = "fem.ref.newmark@^1"

[initial.u]
value = { expr = "sin(pi*x)" }
rate = 0            # u', for second order in time

[output]
times = { every = 0.1 }     # or { at = [0.1, 0.5] }, or { every_steps = 10 }

[checkpoint]
every = 0.1
```

`fem.ref.bdf` is for `dt(u)`, with order 1 or 2 and fixed or adaptive steps;
`fem.ref.newmark` for `dt2(u)`. Steps end on the output times, unless
`off_grid = "interpolate"` allows values in between: on the line between two steps, or on
the cubic that also fits `u'` when the integrator carries it, as `fem.ref.newmark` does.

The times in a problem file carry units when the problem has them (`end = "2 s"`), and
they must be times: `fem check` refuses `dt0 = "1 m"`. Other units of time than the one of the
equation are fine here, `end = "2 h"` next to seconds, as long as the factor between them is
exact. This is the only place where the kernel converts a value.

When a step fails in the numbers, for example because the linear solver does not converge,
the run ends with the last accepted step saved. It can try again with half the step
instead, at most `max_rejects` times in a row:

```toml
[failure]
on_numerical = "retry_smaller_dt"
```

An integrator that takes a step in several parts asks for smaller steps on its own as well.

Ctrl-C finishes the running step, writes a checkpoint and stops. A second one stops right
away. `fem run problem.toml --resume` goes on from the last checkpoint, in a new run
folder, and gives the same numbers as a run without a stop.

## Eigenvalues

`[eigen]` in place of `[equations]` states \\( K x = \lambda M x \\) with two bilinear forms:

```toml
[eigen]
a = "inner(grad(u), grad(v))*dx"
b = "u*v*dx"
nev = 10
which = "smallest"      # or "largest", or "target" with target = 50

[linalg.eigen]
use = "fem.ref.eigen@^1"

[linalg.default]
use = "fem.ref.direct@^1"
```

Every mode is an output, with its eigenvalue in the place of the time.
[E13](../examples/E13_laplace_eigenvalues.md) is a complete example. For the natural
frequencies of a structure, `a` is the stiffness and `b` the mass, and
\\( \lambda = \omega^2 \\).

## Nonlinear equations

The kernel solves nonlinear stationary problems with Newton's method, and time integrators
can use the same. It stops when the norm of the residual is below `atol + rtol` times the
one at the start:

```toml
[nonlinear]
rtol = 1e-10
atol = 0
max_iterations = 25
```

Far from the solution a full Newton step can make things worse. `line_search = true` then
halves the step until the residual goes down. `jacobian_every = 3` builds a new matrix only
in every third iteration: more iterations, each much cheaper with a direct solver.

A residual that grows without end stops the run with the error `nonlinear.diverged`.

A load that is too much for one go can grow with `t`: give the problem a `[time]` range,
and each step starts from the answer of the last. [E10](../examples/E10_neo_hookean.md)
does that.
