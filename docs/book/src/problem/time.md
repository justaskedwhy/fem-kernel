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

`fem.ref.bdf` is for `dt(u)`, with fixed or adaptive steps. It is BDF2, of order 2; `params = { order = 1 }` makes it
backward Euler, which damps more and is less exact. `fem.ref.newmark` is for `dt2(u)`. The summary of a run says which
method it was and its steps: `time: BDF2, dt = 0.005 s, 20 steps`. Both **shorten a step to end on an output time**. So with `dt0 = "3 ms"`
and `times = { every = "1 ms" }` every step is 1 ms, and with `dt0 = "0.3 ms"` they go 0.3, 0.3, 0.3, 0.1.
Choose a `dt0` that divides the output times, or say that the steps stay as they are:

```toml
[time_integrator]
use = "fem.ref.newmark@^1"
params = { output = "grid" }
```

With `"grid"` an output time between two steps takes the values of the nearest step, and a warning says so. The output has the
time and number of that step, and in `run.json` the time that was asked for as `t_requested`.
With `off_grid = "interpolate"` in `[output]` a module gives the values in between, through the
[hook](../reference/hooks.md) `output.interpolate`: the time integrator when it answers the
hook, else `fem.ref.interp`. That one lays a cubic between the steps, with the slopes `u'` that
`fem.ref.newmark` carries, or with slopes from the last steps when the equation has only
`dt(u)`. A table chooses the module, or its params:

```toml
[output]
times = { every = 0.1 }
off_grid = "interpolate"

[hooks.output.interpolate]
use = "fem.ref.interp@^1"
params = { slopes = "monotone" }    # no swing past the values of the steps
```

The slopes need some steps of the past. In the first step of a run with `dt(u)`, and in the
first one after a restart or on a new mesh, the values lie on the line between the two steps.

The times in a problem file carry units when the problem has them (`end = "2 s"`), and
they must be times: `fem check` refuses `dt0 = "1 m"`. Other units of time than the one of the
problem are fine, `end = "2 h"` next to seconds: like [every value](values.md#units) they are
brought into the units of the problem when the file is loaded.

### The state at the start

An equation with `dt(u)` needs `value` in `[initial.<field>]`. One with `dt2(u)` needs `value` and `rate`, the
velocity, also when it is zero. `rate` has its own unit, that of the field over a time:

```toml
[initial.u]
value = ["0 m", "0 m"]
rate = ["0 m/s", "-2 m/s"]
```

The acceleration at the start follows from the equation. A field `ev` that a
[formulation module](../types/formulation.md) keeps at the quadrature points takes a start value the same way,
with `value` in `[initial.ev]`; without one it starts at 0.

### Choosing the step

For vibrations count the steps in one period T = 2π/ω of the slowest motion that matters to you. The period of
`fem.ref.newmark` is too long by about (ω dt)²/12:

| Steps in a period | Period too long by |
|---|---|
| 10 | 3 % |
| 20 | 0.8 % |
| 50 | 0.13 % |
| 100 | 0.03 % |

The error adds up: after ten periods with 20 steps each, the motion is late by 8 % of a period. To get
ω, solve the [eigenvalue problem](#eigenvalues) of the same body first, or take it from a formula. The first
mode of the steel beam in [E19](../examples/E19_vibrating_cantilever.md) has 42 Hz, so T = 24 ms, and `dt0 = "0.2 ms"`
gives 120 steps. When in doubt, halve `dt0` and compare: with a method of order 2 the difference must be
four times smaller each time.

For heat and other equations with `dt(u)` nothing swings, and the step follows from how fast the answer changes. Let
`fem.ref.bdf` find it, with `params = { adaptive = true, atol = 1e-6 }`. `atol` is the error of a step that is always
allowed, in the unit of the field: 1e-3 of the values you expect is a good start.

`fem.ref.newmark` also has the explicit central differences, `params = { method = "central_difference" }`, for waves and
impacts. The step must be below a limit that the smallest cell sets, and a run beyond it blows up. Its mass matrix is a diagonal, which
costs accuracy: the order is that of the elements for degree 1, and for degree 2 on quadrilaterals and hexahedra
with `lumping = "hrz"`. In other cases it is about 2, and a warning says so. Damping keeps the order 2 in time, but lowers
the limit of the step.

A step of `dt(u)` or `dt2(u)` that is too long gives a smooth curve that is wrong. For an equation with
`dt2(u)` the run looks at how fast the solution swings, and warns with `time.coarse_dt` when a
period has fewer than 10 steps. The estimate needs an equation that is linear in `u`, and it
sees the slow swing that carries most of the motion, not every fast one.

When a step fails in the numbers, for example because the linear solver does not converge,
the run ends with the last accepted step saved. It can try again with half the step
instead, at most `max_rejects` times in a row:

```toml
[failure]
on_numerical = "retry_smaller_dt"
```

The steps after it grow back: twice as long after four good ones or a few more, so that they come back to the grid of
`dt0`, until they are `dt0` again. The summary counts
what happened: `6 steps rejected, smallest dt 0.0015625`.

An integrator that takes a step in several parts asks for smaller steps on its own as well.
This needs a `[time_integrator]`. In a problem with [load steps](#load-steps), which has none, `retry_smaller_dt`
is refused.

## Stopping and going on

```toml
[checkpoint]
every = "10 s"                  # of the time of the problem, not of the clock
# every = { every_steps = 100 } # or a number of steps
```

A checkpoint has the state of the run, and `results.h5` gets every output so far with it. So a run that
is killed keeps [its results up to there](../reference/run-folder.md#what-a-stopped-run-keeps).

Ctrl-C finishes the running step, writes a checkpoint, with or without `[checkpoint]`, and stops. It
prints the command that goes on from there. A second one stops right away.

`fem run problem.toml --resume` goes on from the last checkpoint, in a new run
folder, and gives the same numbers as a run without a stop. It has to be the same problem:

- These may change: `end` in `[time]`, `[output]`, `[checkpoint]`, `[expect]` and `[runtime]`. A later `end`
  makes a finished run longer. Comments and the order of the tables do not matter.
- Anything else is refused with `resume.problem_changed`, which names the keys.
- So is a mesh, or another file that the problem reads, that is not the one of that run.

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

A weak form that is linear in the unknowns, such as that of linear elasticity, is solved once, with
no iteration and no test: the run says `linear: 1 solve`, also in each time step, and `[nonlinear]`
is not read. A form with an operator of a module that gives no derivative counts as nonlinear.

A computer keeps 16 digits, so the residual cannot get as small as one likes: for a fine mesh or a
slender body it may stay at 1e-8 of the first one. When it is below 1e-6 of the first and no longer
gets smaller, the kernel takes the solution and says so with the warning `nonlinear.round_off`, which
has the value it reached. The reference solvers `fem.ref.cg_amg` and `fem.ref.eigen` do the same.

Far from the solution a full Newton step can make things worse. `line_search = true` then
halves the step until the residual goes down. `jacobian_every = 3` builds a new matrix only
in every third iteration: more iterations, each much cheaper with a direct solver.

A residual that grows without end stops the run with the error `nonlinear.diverged`.

`[nonlinear]` is for problems without a time integrator. An integrator has its own settings for Newton's
method, among its params, and with one `[nonlinear]` is refused:

```toml
[time_integrator]
use = "fem.ref.newmark@^1"
params = { newton_rtol = 1e-8, max_newton = 20 }
```

### Load steps

A load that is too much for one go can grow with `t`: give the problem a `[time]` range and **no**
`[time_integrator]`, and each step starts from the answer of the last:

```toml
[coefficients]
g = { expr = ["0", "0", "5*t"], units = "MPa" }

[time]
end = "1 s"
dt0 = "0.1 s"
```

[Solids at large strain](large-strain.md) shows when this helps and when a line search is better, and
[E10](../examples/E10_neo_hookean.md) is a complete example.
