# Memory

A run has a budget: `--mem 8G`, or

```toml
[memory]
budget = "8G"
```

(K, M, G and T are KiB, MiB, GiB and TiB; `"8GiB"`, `"50%"` and a number of bytes work too)

and 60% of the RAM without either. In a container or a job with a limit of its own (cgroups, as Docker and
Slurm use them), the smaller of the RAM and that limit counts, here and below; the log says which. The
budget counts everything the run holds: the meshes, matrices and
vectors that the kernel shares with the modules, and the heap of the kernel, of the libraries it
loads and of every module process. The heap is not booked but measured: ten times a second, and
after every stage, the kernel asks the system what the processes hold.

## Before the run

`fem check` says what the run will hold, when the mesher can tell the number of cells:

```text
memory: about 885.8 MiB of the budget of 9.4 GiB for 41.0 thousand cells and 330.5 thousand unknowns (the program itself 15.0 MiB, mesh 1.6 MiB, matrices 160.0 MiB, vectors 20.2 MiB, solver: about 689.0 MiB)
```

The program itself holds about 15 MiB before there is any data, so a smaller budget never does. Fields
of `kind = "qp_state"` have an entry of their own when there are any. `solver` is what the linear solver says it needs, within a factor of two or so. A direct solver
often takes many times as much as the matrix, above all in 3D; `fem.ref.cg_amg` takes far less for
large 3D problems. While the kernel assembles a matrix it holds about as much again as the matrix
takes; that is free when the solver starts, so the line has it only when the solver takes less.
When the solver module cannot tell, the line ends with "and what the linear
solver itself takes". In a problem with a time there is an entry `outputs`: the solutions that wait in memory
for the next checkpoint, or for the end of the run.

When this is more than the budget, `fem check` warns with `memory.high` and names a budget to try. The run starts all the
same, since the number is an estimate.

## While it runs

- Above 70% of the budget, the kernel writes the outputs it still holds to `results.h5`. If that is not
  enough, it moves what it needs last to `spill/` in the run folder and reads it back later. That makes the
  run slower and changes no result.
- At 80% of the budget it warns with `memory.high`, once, with the stage and what holds the most.
- At the budget it stops the run: `run.memory_exceeded`, exit code 4. The run folder has its report
  as after any failure, and `fem diagnose` reads it.

```text
error[run.memory_exceeded]: the run was stopped: it held 772.1 MiB of its memory budget of 700.0 MiB in "solve" (fem.ref.direct 487.8 MiB, the kernel 284.3 MiB)
 = help: try a budget of 1400M, with `--mem 1400M` or `budget = "1400M"` in [memory]; or take fewer cells or a lower degree
 = see: fem explain run.memory_exceeded
```

Whatever the budget, a run also stops at 90% of the RAM, or of the limit of the container. A run that the system killed for want of
memory leaves no report; `fem diagnose` then says in which stage it was and what it held.

The kernel measures on Linux and macOS.

## Afterwards

`fem report` shows both peaks, and `report.json` has them under `memory`: `peak` for what the kernel
shared, `process_peak` for all that the processes held.

## For solver modules

A solver module that knows what it needs can say so with the operation `estimate` of
[linalg/1](../types/linalg.md) and the capability `estimates = true`: it gets the number of
unknowns, of entries of the matrix and of space dimensions, and whether the matrix is symmetric, and
answers `{ bytes = ... }`.
