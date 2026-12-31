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
| `--out <NAME>` | name of the run folder under `runs/`, without `runs/` in front; a time stamp otherwise |
| `--set <KEY=VALUE>` | changes one value of the file; may be given more than once. The value is written as in the file: `--set time.dt0="1 s"`, `--set 'mesher.params={cells=4}'`. It cannot reach one entry of a list of tables, such as the second `[[bc]]`, only replace the whole list: `--set 'writer=[{use="fem.ref.vtkhdf@^1"}]'` |
| `--resume [<RUN>]` | goes on from the last checkpoint of an earlier run, in a new run folder; [what may change](../problem/time.md#stopping-and-going-on) |
| `--mem <MEM>` | [memory budget](memory.md) of the whole run: `32G`, `512M` or bytes |
| `--threads <N>` | worker threads |
| `--deterministic` | the same bits for any number of threads |
| `--dev` | for modules that you are writing: see [While you write a module](../writing/testing.md#while-you-write-a-module) |
| `--validate <LEVEL>` | what the run checks of its own results: `off`, `basic` (the default) or `strict`; see [When a run fails](diagnosis.md) |
| `--keep-intermediates` | writes the inputs and outputs of every module call to `objects/`, for `fem replay` |
| `--deny-warnings` | warnings of the plan are errors, and a run that warned ends with exit code 5 after it wrote its results |
| `--expanded` | prints the problem with the tables of its `include` files and the changes of `--set`, and says where each is from; nothing is checked |
| `--all` | shows every error of the problem file, not just the first 20 |
| `--module-dir <DIR>` | searches this folder for modules first, before `modules/` of the project: with the same id, the one here runs, and a line says so. A relative one counts from the current folder |
| `--project <DIR>` | the folder with `runs/`, `modules/` and `modules.lock`, which must exist; the one of the problem file otherwise |

At the end it prints the checks of `[expect]`, the values of the postprocessors, the solvers
used and how many errors and warnings there were. The last line names the run folder, for
scripts. Warnings of the same kind are shown once, with their number.

The first run writes `modules.lock` with every module it used. With `--dev`, modules that are
not pinned and tested stay out of it.

[Settings](settings.md) says what wins when a value is also in a file.

## fem check

```sh
fem check problem.toml
```

plans and stops before the first step, with every check that `fem run` makes before it computes:
keys, units, the tags that `[[bc]]` and the weak form name, the points of `fem.ref.probe`, whether every
module can do its part, and the mesh file: its format, its tags, its unit of length. What needs the mesh itself
is left to the run when the mesher cannot tell it beforehand; `fem run` then checks it right after
meshing. It takes the options of `fem run` except `--resume`, `--validate` and
`--keep-intermediates`, which only matter while a run goes. It makes no folder in `runs/`: the last five
plans are in `.fem/check/`, where `fem diagnose` finds them, and `--out` names a folder of your own.

## fem view

```sh
fem view runs/20261224T061248Z_c4cc216e
```

opens what the writer made in ParaView. `FEM_PARAVIEW` names the program when it is not on the
PATH.

```sh
fem view runs/beam --warp u --scale 100
```

shows the deformed shape: `--warp` names the vector field that moves the points, such as the
displacement, and `--scale` how many times as far (1 without it). It writes `warp.py` into the run
folder, a script that sets up ParaView's filter *Warp By Vector*. Start from it for pictures of your
own.

`fem view`, `fem report`, `fem diagnose` and `fem replay` take the newest run in `./runs` when
no run folder is given.

## fem report

```sh
fem report runs/20261224T061248Z_c4cc216e
```

prints a run stage by stage and module by module: time, memory, bytes moved, the solver calls and
the warnings. It names the modules whose files are not those of the run before, those that do not
promise the same result every time, and memory that a module never gave back.

## fem diagnose

```sh
fem diagnose runs/20261224T061248Z_c4cc216e
```

says what became of a run, what usually leads to that, and what to do next. Without a folder it takes
the last run or check, whichever came later, also one that found a mistake before anything ran. See
[When a run fails](diagnosis.md).

## fem replay

```sh
fem replay runs/fine
fem replay runs/fine --stage solve
fem replay runs/fine --call 12
```

makes the calls that a run kept again, with the modules as they are now, and compares the results:
all of a run with `--keep-intermediates`, or else the one in which a module failed. `--stage`
takes only the calls of one stage, `--call` only the one with this number in `run.json`. The exit
code is 5 when something else comes out. `--project` and `--module-dir` are as for `fem run`.

## fem explain

```sh
fem explain plan.module_missing
fem explain
```

says what a code means, what usually leads to it and how to fix it, with an example. It knows
the codes of installed modules too. Without a code it lists those of the kernel, as
[Error codes](errors.md) does.

## fem keys

```sh
fem keys
fem keys time
fem keys geometry
fem keys geometry --use fem.ref.box_mesher
fem keys linalg.default --problem beam/problem.toml
fem keys mesher --set mesher.params.cells=8
```

lists the tables of a problem file, or the keys of one table: type, default and meaning.

Some keys belong to a module, not to the kernel: the `params` of every table that names a module
with `use`, and `[geometry]`, whose keys are those of the mesher. For those, `fem keys` follows the
table to its module. With a problem file (`--problem`, `problem.toml` in the current folder, or the
only one a folder below)
it takes the module that the file chooses, shows its keys, says which of them the file sets,
which are missing and which keep their default, and ends with a table to start from. The file is
read as `fem check` reads it, with the files it includes, and `--set` changes a value. `--use`
shows another module in its place. When nothing chooses a module, it lists the installed modules
that fit, those first that take what the file already has, with the keys each one needs, its main
choices, and a table to paste.

`fem modules show <id>` shows everything a module has; without an id it lists the installed ones.

## fem doctor

```sh
fem doctor
```

checks the installation: this program, the modules, HDF5, the SDKs and ParaView. It says what to
do about each thing that is missing, and ends with exit code 1 when no problem could run. What is
marked `optional` is not needed for that. It does not look at problem files: `fem check` does.

## fem new

```sh
fem new problem beam --kind static
fem new problem membrane --from E03
```

`fem new problem` makes a folder with a problem file that runs as it is; see
[Your first problem](../start/first-problem.md).

| Option | |
|---|---|
| `--kind <KIND>` | `static`, `transient`, `eigen`, `nonlinear` or `mixed` |
| `--dim <DIM>` | 2 or 3 dimensions; 2 otherwise |
| `--components <N>` | components of the unknown; 1 otherwise |
| `--from <EXAMPLE>` | a copy of a standard example instead |

Without any of them it asks, when it runs in a terminal.

```sh
fem new --lang python linalg mylab.my_solver
fem new --lang cpp bc mylab.my_bc --out my_bc
```

make a [module](../writing/ladder.md) that works. `--lang` is `python` or `cpp`, `--out` the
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
[standard example](../examples/index.md) with the module in its slot. It ends with exit code 3 when one
fails, and also when none ran or when E1, the simplest, was skipped although it has a slot for the
module: the last line says why. `--level`, `--project`
and `--module-dir` are as above. After the tests of the kernel, `--conformance` runs the programs that
the module names in [`[tests]`](../writing/manifest.md#tests).

## fem bench

```sh
fem bench . --refine 3 5
fem bench --from E06/bdf2
```

runs a standard example as it is and with your module in its slot, on a mesh whose cells are halved that many
times, and prints the time and the memory of each stage side by side. Without a module it measures
the example alone. The fastest of `--repeat` runs counts, 3 otherwise.

## fem services

```sh
fem services
fem services core.vector
```

lists what a module can ask for with versions, arguments and providers, the services that installed
modules add included. [Services](services.md) has those of the kernel.

## fem cache

```sh
fem cache clear
```

empties `.fem/cache`, where compiled forms, the results of [cached services](../writing/manifest.md#service)
and what modules put there are kept from run to run. All of it is made again when it is needed.

## fem modules

| Command | |
|---|---|
| `fem modules list` | installed modules and their state in the lock; `--type <TYPE>` shows those of one type and what they do, `--class <CLASS>` the operators of a class, `--hook <HOOK>` those that answer a hook |
| `fem modules show <ID>` | what a module does: its geometry keys and params with types and defaults, an example, its ports and its own errors |
| `fem modules add <PATH>` | copies a folder or `git+https://host/repo@tag` to `modules/`, builds it with CMake when it is C++ source, tests it and pins it |
| `fem modules info <ID>` | where a module is from, whether it may run and why not, its services and its own errors |
| `fem modules update [<ID>]...` | takes the newest versions: the newest tag in git, or the newest one installed; tests and pins them. `--dry-run` only says what would change. It stays within `modules.update` of the [settings](settings.md); `--allow <LEVEL>`, which is `patch`, `minor` or `major`, goes further this time, and the command names the smallest that is enough |
| `fem modules attest <MODULE>` | signs the result of the last `fem conform` with the key in the file `--key`, or a `--new-key` made there, for `--signer`; see [Publishing a module](../writing/publishing.md#a-signed-test-result) |
| `fem modules lock` | pins what is installed |
| `fem modules verify` | compares the modules of the project with the lock and ends with a line such as "4 match, 1 not pinned: mylab.my_solver@1.0.0". Exit code 1 when one differs or is not pinned, and when there is no lock or no such project. The kernel's own modules are left out; files that `fem modules add` built are listed as "built here, not pinned" |
| `fem modules trust <ID>...` | lets modules that came with a project run on this computer, as they are now. `fem check` and `fem run` stop at one that was neither tested nor accepted here, whatever the lock says: see [A project from somebody else](../writing/publishing.md#a-project-from-somebody-else) |
| `fem modules build <ID>` | builds an installed C++ module again after a change of its source, pins it and tests it |
| `fem modules diff <A> <B>` | what changed between two copies |

`--project` and `--module-dir` are as for `fem run`; `diff` takes neither.

## fem schema and fem version

```sh
fem schema problem
fem schema --out schemas
fem schema --project
fem version
```

`fem schema` prints the JSON Schema of a file format, for editors that complete and check
TOML, or writes all of them with `--out`. `--project` writes one for the problem files of a
project, with the installed modules in it; see [Completion in your editor](../start/editor.md).
`fem version` prints the version of everything that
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
| 1 | the problem file, its plan or its mesh has errors, or the run cannot go on from the checkpoint; nothing was computed |
| 2 | the kernel failed. When it says "this is a bug in fem, not in your file", please report it with the files it names |
| 3 | a module failed, or did not pass its tests |
| 4 | the [memory budget](memory.md) is too small, or the run reached it |
| 5 | the run finished, and `[expect]` found a wrong answer or `--deny-warnings` a warning; or a replayed call gave another result |
| 6 | a linear, eigenvalue or nonlinear solver did not converge |
| 64 | the command was written wrongly: an unknown option, or a missing argument |
| 130 | stopped with Ctrl-C |

Ctrl-C finishes the running step, writes a checkpoint and stops, and prints the command that goes on from it. A second one ends the running
call, a third the process. In all three cases the status of the run is `interrupted`.
