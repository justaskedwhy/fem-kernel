# When a run fails

A failed run says what went wrong, where and when, and what may help. An example is the elastic
wave of [E7](../examples/E07_elastic_wave.md) with an explicit integrator and too large a step:

```text
error[step.unstable]: the solution blows up at t = 0.72
 = note: the change per step turns around and grows 7.0 times in every step, as it does when dt is above the limit of fem.ref.newmark@1.0.0
 = help: take dt0 below about 3.77e-2 (it is 0.06), or an implicit integrator
         the limit goes with the smallest cell, where two nodes are 1.67e-1 apart
 = see: fem explain step.unstable
```

The first line says what is wrong, `note` why, `help` what to do about it. On a terminal errors are
red, warnings yellow and help green; `--color never` or the variable `NO_COLOR` turns that off, and
`--color always` keeps it in a pipe.

`fem explain` with the code says more about it, and `fem diagnose` with the run folder puts together
all that is known about the run:

```sh
fem explain step.unstable
fem diagnose runs/beam
```

## What a run checks

| `--validate` | |
|---|---|
| `off` | only what the run needs to go on |
| `basic` | the default: every new solution is finite and does not blow up |
| `strict` | also the residual of every linear solve, and compiled kernels against the reference evaluator on some cells of the run |

The blow-up that `basic` looks for is that of a time step above the limit of an explicit integrator: the change per step
turns around every time and grows. After eight such steps in a row the run stops. A run that ends earlier, after three of them and with a
change 1000 times larger than before, ends with the warning `step.suspect`. A solution that grows slowly, or a run of
one or two steps, is not caught: look at the numbers of short runs yourself.

`strict` allows a linear solver ten times the residual that its `rtol` asks for, but never more than 1e-6 of the
right-hand side, however loose `rtol` is. Any run warns with `linalg.loose` when an `rtol` is above 1e-3.

`basic` costs next to nothing. `strict` is for a module that you do not trust yet. The search for
the cause, such as the first coefficient that is not finite, starts only after something went
wrong. The problem file can say it too:

```toml
[diagnostics]
validate = "strict"
```

## Before the run

`fem check` finds what needs no computation: wrong keys, units and tags, a field that nothing
holds in place, an initial value that contradicts the boundary, and a memory budget that is too
small. It also says what the run will hold, when the mesher can tell the number of cells:

```text
memory: about 38.7 MiB of the budget of 9.4 GiB for 1024 cells and 12.7 thousand unknowns (the program itself 15.0 MiB, mesh 41.5 KiB, matrices 9.0 MiB, vectors 792.2 KiB, solver: about 13.9 MiB)
```

Most of it is often the linear solver; [Memory](memory.md) says more.

A warning about something that you mean to be so can be switched off by its code:

```toml
[diagnostics]
allow = ["plan.free_motion"]
```

## A module that fails

When a module crashes, stops or returns something wrong, the run keeps that call in `bad/` of its
folder. `fem replay` makes the call again, without the rest of the run, for as often as it takes to
fix the module:

```sh
fem replay runs/beam
```

It says whether the call still fails, or that something else comes out now. A module that builds
on earlier calls may need those as well. For that, run the problem with
`--keep-intermediates`, which writes the inputs and outputs of every call to `objects/`. The
replay then makes all of them in order and compares each with what came out in the run:

```sh
fem run beam.toml --keep-intermediates --out kept
fem replay runs/kept
fem replay runs/kept --stage solve
```

This also shows whether a new version of a module still gives the old numbers. It can take a lot
of disk space.
