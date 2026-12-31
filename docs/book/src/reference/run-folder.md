# The run folder

Every run gets a folder of its own, `runs/<time>_<hash>/` in the project folder, or the name
given with `--out`. Nothing in it is changed later. `fem check` keeps its last five plans in `.fem/check/` of the project
folder instead, so `runs/` has only what ran or was asked to run. It says what ran and what came out:

| File | |
|---|---|
| `problem.toml` | the problem as it ran: `include` and `--set` worked in |
| `modules.lock` | the lock of the project, when it has one. `run.json` has the versions and hashes in any case |
| `plan.json` | the plan: the equations as the kernel read them, the tasks, and an estimate of the memory |
| `run.json` | how it went: status, settings, module calls, steps, `[expect]`, errors with their `place` in the problem file, memory |
| `log.jsonl` | the log, one JSON object per line: the findings of the plan, what the modules print, and the main events. With `-v` or `--dev` also a span for each stage, module call and service call |
| `protocol.jsonl` | every message between the kernel and the modules, with `--dev` |
| `results.h5` | the solution at each output time so far, written at every checkpoint and at the end |
| `output/` | what the writer made, such as `solution_000000.vtkhdf`; `fem view` opens it, and `fem view --warp u` as the [deformed shape](cli.md#fem-view) |
| `report.json` | where the time and the memory went, and which methods the solvers used; `fem report` prints it |
| `warp.py` | made by `fem view --warp` |
| `running.json` | only while the run goes on: its process, where it is and what it holds, for `fem diagnose` when the system kills it |
| `checkpoints/` | for `--resume` |
| `modules/` | for each module its messages, and for T0 the files it got and gave |
| `objects/` | what went into and came out of every module call, with `--keep-intermediates` |
| `bad/` | the call in which a module failed or returned something wrong, for `fem replay` |
| `spill/` | memory that did not fit; empty after the run |

`calls` in `run.json` has the first 50 and the last 50 calls: which module, its version and
manifest, the params and seeds it got, the hashes of its inputs, how long it took, and how many bytes
went in and out. `peak_memory` is the most its process has held so far. `calls_left_out` counts the
calls between them, and `module_calls` has the totals of each module over the whole run. With
`--keep-intermediates` every call is there.

Calls of modules to services of the kernel are among them, each with the version of the service
and who provided it.

`inputs` in `run.json` has the hash of the mesh and of every other file that the problem read, by its
path. `fem report` prints them.

## What a stopped run keeps

A run that is killed, by the system or by a power cut, does not write its last files. What is there then:

| | with `[checkpoint]` | without |
|---|---|---|
| `results.h5` | the outputs up to the last checkpoint | nothing, or what was written when the [memory got short](memory.md) |
| `checkpoints/` | the last ones, so `--resume` goes on from there | nothing |
| `log.jsonl` | everything up to the end | the same |
| `run.json`, `report.json` | missing: the run writes them at its end | missing |

The file is closed after each time, so it can be read while the run goes on, by h5py too. Only a kill in
the very moment of writing can leave a file that HDF5 does not open; a run that goes on from
such a one says so and begins a new `results.h5`.

A run that you stop with Ctrl-C, or that fails, writes all its files. `fem diagnose runs/<name>`
says what happened to any run, and gives the command that goes on from it when there is a checkpoint.

## Where time and memory went

`report.json` has under `stages` the seconds of each stage and `peak`, the most memory that the kernel
and the modules shared while it ran, in bytes. `module_calls` has one entry per module: calls,
`seconds` inside of it, `around_s` for what the kernel did before and after each call, bytes in and out,
and `peak_memory` of its process. A module that shares the process of the kernel has the peak of that.
Under `memory`, `peak` is what the kernel shared at most, and `process_peak` what all the processes
held together, with their heaps ([Memory](memory.md)).

| Entry | |
|---|---|
| `changed_modules` | modules whose files are not those of the last run in this project |
| `nondeterministic` | modules that do not promise the same result every time (`deterministic = false`) |
| `reloaded` | modules that were started again during the run, with `--dev` |
| `service_cache` | for each cached service: answers from the cache, and calls that were made |
| `leases` | how often modules got hold of shared memory, and what they never gave back |

The checks of `[expect.convergence]` run the problem on several levels. `results.h5` has the
finest one, and single values such as `max.u` are checked on that level.

## Where to find a number

| You look for | It is in |
|---|---|
| The values of a probe, or of any postprocessor, at every output time | `report.json`, `stats.scalars`: a list of `{ t, values }`. Their units are in `stats.scalar_units` |
| How Newton's method converged | `report.json`, `stats.newton`: for each load step its number `step`, its `t` and `residuals`, the size of the residual before each iteration and after the last. `fem report` prints them, and `fem run -v` shows them as they come. A problem without load steps has one entry. `stats.newton_residuals` has those of the last solve. `stats.newton_iterations` is the largest number of iterations that any solve took |
| The output times | `run.json`, `outputs`: `t`, the number of the `step`, and the `path` of the solution in `results.h5` |
| The errors and the rate of `[expect.convergence]` | `report.json`, `stats.convergence`: cells, unknowns, `dt` and the errors of each level. The result of the check is in `run.json`, `expect` |
| The frequencies of an eigenvalue problem | `report.json`, `stats.frequencies_hz`, when the eigenvalues are squares of a frequency; `stats.eigenvalues` has the eigenvalues, `stats.eigenvalue_unit` their unit |
| The rounds of `[adapt]` | `report.json`, `stats.adapt`: cells, unknowns and the estimated error of each mesh |
| What a module prints | `log.jsonl`, in the lines with `"target": "module"`; `fem run -v` shows them as they come |
| How many cells and unknowns there were | `report.json`, `stats.cells` and `stats.dofs`; of the finest level when there are several |

The numbers are in the units of the problem, times and residuals too.

As an example, the deflection of the beam in [E19](../examples/E19_vibrating_cantilever.md) over time, written as a
table for a spreadsheet:

```python
import csv
import json
import sys


def history(folder, name):
    """The times and values of one number of a postprocessor, and its unit."""
    with open(f"{folder}/report.json") as f:
        stats = json.load(f)["stats"]
    rows = [(s["t"], s["values"][name]) for s in stats["scalars"]]
    return rows, stats["scalar_units"][name]


if __name__ == "__main__":  # python3 history.py runs/first > tip.csv
    rows, unit = history(sys.argv[1], "probe.u[0][1]")
    out = csv.writer(sys.stdout)
    out.writerow(["t in s", f"deflection in {unit}"])
    out.writerows(rows)
```

And what a module printed:

```python
def printed(folder, module):
    """The lines that a module printed, or logged with ctx.log."""
    with open(f"{folder}/log.jsonl") as f:
        lines = [json.loads(line) for line in f]
    fields = [r["fields"] for r in lines if r["target"] == "module"]
    return [f["message"] for f in fields if f["module"] == module]
```

## results.h5

A plain HDF5 file, for h5py, HDFView or MATLAB:

```python
import h5py

with h5py.File("runs/first/results.h5") as f:
    points = f["objects/mesh_vtk/points"][:]
    u = f["objects/u_nodes_000000/values"][:]  # one row per point
    print(f["objects/u_nodes_000000/values"].attrs["unit"])
```

`objects/u_000000` holds the unknowns themselves, one number per dof, and
`objects/u_nodes_000000` the values at the mesh nodes. The number counts the outputs. Every
object says its type and version in its attributes, and every array its unit.

The other files are described by JSON Schemas; `fem schema run` prints the one of `run.json`.
