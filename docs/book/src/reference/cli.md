# Commands and exit codes

`fem <command> --help` prints the same, for the version that you have.

## fem run

```sh
fem run problem.toml
fem run problem.toml --set time.dt0="1 s" --out fine
fem run problem.toml --resume
```

plans and runs a problem file, and checks its `[expect]`.

| Option | |
|---|---|
| `--out <NAME>` | name of the run folder under `runs/`; a time stamp otherwise |
| `--set <KEY=VALUE>` | changes one value of the file; may be given more than once |
| `--resume [<RUN>]` | goes on from the last checkpoint of an earlier run, in a new run folder |
| `--mem <MEM>` | memory budget: `32G`, `512M` or bytes |
| `--threads <N>` | worker threads |
| `--deterministic` | the same bits for any number of threads |
| `--dev` | allows modules that are not in `modules.lock` or have not passed `fem conform` |
| `--deny-warnings` | warnings of the plan are errors |
| `--module-dir <DIR>` | searches this folder for modules first |
| `--project <DIR>` | the folder with `runs/`, `modules/` and `modules.lock`; the one of the problem file otherwise |

[Settings](settings.md) says what wins when a value is also in a file.

## fem check

```sh
fem check problem.toml
```

plans and stops before the first step: everything that can be wrong with the problem file is
found here. It takes the options of `fem run` except `--resume`.

## fem view

```sh
fem view runs/20261224T061248Z_c4cc216e
```

opens what the writer made in ParaView. `FEM_PARAVIEW` names the program when it is not on the
PATH.

## fem report

```sh
fem report runs/20261224T061248Z_c4cc216e
```

prints the timings, the solver calls and the warnings of a run.

## fem new

```sh
fem new --lang python linalg mylab.my_solver
fem new --lang cpp bc mylab.my_bc --out my_bc
```

makes a [module](../writing/ladder.md) that works. `--lang` is `python` or `cpp`, `--out` the
folder to make, and `--templates` a template folder in place of the one of the installed SDK.

## fem conform

```sh
fem conform mylab.my_solver --level strict
```

[tests a module](../writing/testing.md), given by its folder or by the id of an installed one.

| Option | |
|---|---|
| `--level <LEVEL>` | `basic` or `strict` |
| `--only <ID>` | only this test; may be given more than once |
| `--explain <ID>` | what a test does and why it usually fails |
| `--list` | every test |
| `--perf` | timings too |
| `--keep` | keeps the inputs and outputs of failed tests |
| `--timeout <SECONDS>` | how long one test may take; 30 otherwise |
| `--project`, `--module-dir` | as for `fem run` |

## fem test

```sh
fem test --conformance . --level strict
fem test --examples .
```

`--conformance` is `fem conform` for a folder. `--examples` runs every
[standard example](../examples/index.md) with the module in its slot. `--level`, `--project`
and `--module-dir` are as above.

## fem modules

| Command | |
|---|---|
| `fem modules list` | installed modules and their state in the lock |
| `fem modules add <PATH>` | copies a folder or `git+https://host/repo@tag` to `modules/`, tests it and pins it |
| `fem modules lock` | pins what is installed |
| `fem modules verify` | compares what is installed with the lock |
| `fem modules diff <A> <B>` | what changed between two copies |

`--project` and `--module-dir` are as for `fem run`; `diff` takes neither.

## fem schema and fem version

```sh
fem schema problem
fem schema --out schemas
fem version
```

`fem schema` prints the JSON Schema of a file format, for editors that complete and check
TOML, or writes all of them with `--out`. `fem version` prints the version of everything that
has one.

## For every command

| Option | |
|---|---|
| `--log <LOG>` | `pretty`, or `json` for one JSON object per line |
| `-v`, `--verbose` | more, up to `-vvv` |
| `-q`, `--quiet` | less, up to `-qq` |
| `--color <COLOR>` | `auto`, `always` or `never` |

## Exit codes

| Code | |
|---|---|
| 0 | everything worked |
| 1 | the problem file or its plan has errors; nothing ran |
| 2 | the kernel failed |
| 3 | a module failed, or did not pass its tests |
| 4 | the memory budget is too small |
| 5 | the run finished, and `[expect]` found a wrong answer |
| 130 | stopped with Ctrl-C |

Ctrl-C finishes the running step, writes a checkpoint and stops. A second one ends the running
call, a third the process.
