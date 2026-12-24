# The run folder

Every run gets a folder of its own, `runs/<time>_<hash>/` in the project folder, or the name
given with `--out`. Nothing in it is changed later. It says what ran and what came out:

| File | |
|---|---|
| `problem.toml` | the problem as it ran: `include` and `--set` worked in |
| `modules.lock` | the lock of the project, when it has one. `run.json` has the versions and hashes in any case |
| `plan.json` | the plan: the equations as the kernel read them, the tasks, and an estimate of the memory |
| `run.json` | how it went: status, settings, module calls, steps, `[expect]`, errors, memory |
| `log.jsonl` | the log, one JSON object per line |
| `results.h5` | the solution at each output time |
| `output/` | what the writer made, such as `solution_000000.vtkhdf` |
| `report.json` | where the time and the memory went, and which methods the solvers used |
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

The checks of `[expect]` that need more than one mesh run their own problems, whose results
are not kept.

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
