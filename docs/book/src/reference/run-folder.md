# The run folder

Every run gets a folder of its own, `runs/<time>_<hash>/` in the project folder, or the name
given with `--out`. Nothing in it is changed later. It says what ran and what came out:

| File | |
|---|---|
| `problem.toml` | the problem as it ran: `include` and `--set` worked in |
| `modules.lock` | the lock of the project, when it has one. `run.json` has the versions and hashes in any case |
| `plan.json` | the plan: the equations as the kernel read them, the tasks, and an estimate of the memory |
| `run.json` | how it went: status, settings, module calls, steps, `[expect]`, errors, memory |
| `log.jsonl` | the log, one JSON object per line: the findings of the plan, and a span for each stage, module call and service call |
| `protocol.jsonl` | every message between the kernel and the modules, with `--dev` |
| `results.h5` | the solution at each output time |
| `output/` | what the writer made, such as `solution_000000.vtkhdf`; `fem view` opens it, and `fem view --warp u` as the [deformed shape](cli.md#fem-view) |
| `report.json` | where the time and the memory went, and which methods the solvers used; `fem report` prints it |
| `warp.py` | made by `fem view --warp` |
| `running.json` | only while the run goes on: its process, where it is and what it holds, for `fem diagnose` when the system kills it |
| `checkpoints/` | for `--resume` |
| `calls/` | the files that T0 modules get and give |
| `objects/` | what went into and came out of every module call, with `--keep-intermediates` |
| `bad/` | the call in which a module failed or returned something wrong, for `fem replay` |
| `spill/` | memory that did not fit; empty after the run |

`calls` in `run.json` has one entry per call of a module: which one, its version and manifest,
the params and seeds it got, the hashes of its inputs, how long it took, and how many bytes went
in and out. `peak_memory` is the most its process has held so far.

Calls of modules to services of the kernel are there too, each with the version of the service
and who provided it.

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
