# Your first problem

This page goes from an empty folder to a picture, and then changes one thing at a time.

## Make the file

```sh
fem new problem beam --kind static --dim 2 --components 2
```

writes `beam/problem.toml`: an elastic square, held at the left side and pulled down by its
weight. It runs as it is, and `TODO` marks each place where your own problem goes in. Without
the options, `fem new problem beam` asks three questions instead: what kind of problem, in how
many dimensions, and how many components the unknown has.

| `--kind` | |
|---|---|
| `static` | nothing depends on time: heat flow, elasticity |
| `transient` | changes in time: something heats up, or, with `--components` equal to `--dim`, a solid moves |
| `eigen` | eigenvalues, such as natural frequencies |
| `nonlinear` | solved by Newton's method |
| `mixed` | two unknowns: a flow with velocity and pressure |

To start from a [standard example](../examples/index.md), name it:
`fem new problem membrane --from E03`.

## Check it

```sh
fem check beam/problem.toml
```

finds mistakes without computing anything. Each one comes with the line it is in, what to do
about it (`help`) and where to read more (`see`). Fix the first one first: the others often
follow from it.

What can go into a table, and what a module can do, is a command away:

```sh
fem keys time                       # the keys of [time]
fem modules list --type linalg      # the solvers you have
fem modules show fem.ref.direct     # what one of them takes, with an example
```

## Run it

```sh
fem run beam/problem.toml --out first
```

ends with the numbers that matter:

```text
probe.u[0][0] = -4.107825e-15
probe.u[0][1] = -0.607706
solver default: fem.ref.direct@1.0.0 (sparse Cholesky (faer)), 1 solve, 2 iterations
size: 256 cells, 2178 unknowns
errors 0, warnings 0
run ok: 0 steps, 1 outputs: beam/runs/first
```

`probe` is the module under `[[postprocessor]]`: the two components of `u` at its first point,
the middle of the square. The last line names the folder with the results. A first run also
writes `modules.lock`, which keeps the exact modules you used, so that the next run uses the
same; keep it with the problem file.

## Look at it

```sh
fem report beam/runs/first          # what ran, and how long it took
fem view beam/runs/first            # the pictures, in ParaView
fem view beam/runs/first --warp u   # the deformed shape, when u is a displacement
```

## Change one thing

`--set` changes one value for one run, and `--out` names it, so that you can compare:

```sh
fem run beam/problem.toml --out fine --set mesher.params.cells=32
fem run beam/problem.toml --out linear --set fields.u.space.degree=1
fem run beam/problem.toml --out iterative --set linalg.default.use="fem.ref.cg_amg@^1"
```

| Run | Changed | `probe.u[0][1]` |
|---|---|---|
| `first` | | -0.6077 |
| `fine` | cells half as wide | -0.6080 |
| `linear` | linear elements | -0.6033 |
| `iterative` | another solver | -0.6077 |

The finer mesh changes the third digit: the answer is as good as that. Linear elements are
further off on the same mesh. The solver changes nothing you can see, which is how it should
be.

Then make it yours: the domain in `[geometry]`, the material in `[coefficients]`, the supports
in `[[bc]]`. Change one table at a time, with `fem check` in between.

When you know the answer to a problem like yours, write it into [`[expect]`](../problem/expect.md),
and every run checks it.
