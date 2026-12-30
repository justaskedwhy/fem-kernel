# Settings

How a run behaves can be said on the command line, in `~/.fem/config.toml` for all your
problems, and in the problem file.

For what belongs to the machine, the first of these that says something wins: the command
line, `~/.fem/config.toml`, the problem file, the default. For what belongs to the problem
(`[units] check` and `[dev] enabled`) the user's file is not asked: the command line, the
problem file, the default. `run.json` lists every setting with its value and where it came
from.

| Setting | Default | |
|---|---|---|
| `runtime.threads` | physical cores minus one | worker threads; `--threads` |
| `runtime.io_threads` | 2 | threads for files and sockets |
| `runtime.deterministic` | `false` | the same bits for any number of threads; `--deterministic` |
| `runtime.affinity` | off | pins threads to cores |
| `runtime.module_reserve` | 0 | cores kept free for modules |
| `runtime.chunk` | chosen per loop | how many items a thread takes at once |
| `runtime.batch_max_entries` | 256 | the most service calls in one batch |
| `memory.budget` | 60% of the RAM | what the run may use, all its processes together; `--mem`, see [Memory](memory.md) |
| `memory.huge_pages` | `"off"` | `"transparent"` or `"reserved"`, on Linux |
| `memory.huge_pages_min` | 32 MiB | the smallest array that gets them |
| `modules.search_path` | none | more folders with modules; `--module-dir` |
| `modules.update` | `"locked"` | which newer versions than those in the lock may be used: `"patch"`, `"minor"` or `"major"` |
| `units.check` | `"error"` | `"warn"` or `"off"` |
| `dev.enabled` | `false` | `--dev` |

For example:

```toml
# ~/.fem/config.toml
[runtime]
threads = 12

[memory]
budget = "48G"
```

When memory runs short, the kernel first moves what it needs last to `spill/` in the run
folder, and stops with exit code 4 when that does not help; see [Memory](memory.md).

Three keys of the problem file trade speed, size and precision; all are off or at their most
careful by default:

- `compression = 4` in `[output]` packs the arrays in `results.h5`, from 1 (fast) to 9 (small).
- `node_orderings` in `[mesh]` names files with node orderings of other programs, for modules
  that ask for one that the kernel does not know.
- Time integrators may ask for a plain sum over the history instead of one that carries the
  round-off along; see `core.history.combine` in [services](services.md).

## Where modules are found

In this order: the folders of `--module-dir` and `modules.search_path`, `modules/` in the
project folder, `~/.fem/modules`, the folders in `FEM_MODULE_PATH`, and the built-in ones in
`../share/fem/modules` next to the program. The first folder that has the id wins.

## Environment variables

| Variable | |
|---|---|
| `FEM_MODULE_PATH` | more folders with modules, separated by `:` |
| `FEM_BUILTIN_MODULES` | the folder of the built-in modules, when it is not next to `fem` |
| `FEM_PARAVIEW` | the program that `fem view` starts |
| `FEM` | the `fem` that the test functions of the SDKs start |

Modules are started with `FEM_THREADS`, the number of threads they should use,
`FEM_MODULE_ID` and `FEM_MODULE_ROOT`.
