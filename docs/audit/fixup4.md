# Fix-up 4: help for users

What became of the rows of `rows.md` in pull request 12.

| Rows | Part of the audit | Item | Status | Notes |
|---|---|---|---|---|
| 1 | cli-and-problem-file | `fem new problem` | done | `--kind static/transient/eigen/nonlinear/mixed`, `--from E03`, `--dim`, `--components`; three questions in a terminal; every starting point runs in a test |
| 3 | cli-and-problem-file | Time values in a related unit are scaled once at load (P-08) | done | exact factors only (D-067); `end = "1 min"` with `dt0 = "1 s"` runs |
| 42 | cli-and-problem-file | `problem.scale_unrelated` | done | raised when no exact factor fits; tested |
| 4 | cli-and-problem-file | First run writes `modules.lock` | deviated | every module used is pinned, but not those that run only thanks to `--dev`: they change under development |
| 15 | cli-and-problem-file | `fem run --use slot=module` | done | dropped from the spec (D-137); `--set mesher.use=...` does it |
| 18 | cli-and-problem-file | Expected `details` fields per code in the catalog | done | `details` in `[explain."<code>"]`, shown by `fem explain` |
| 28 | cli-and-problem-file | Warnings raised during a run reach the console | done | once per code and module, with their number |
| 29 | cli-and-problem-file | The console prints the chain of causes of an error | done | `caused by [code]`; `see:` names the innermost code |
| 31 | cli-and-problem-file | Includes inside an included file | done | followed; a file that includes itself is an error; the conflict message names both files |
| 32 | cli-and-problem-file | Call records in `run.json` | done | params, manifest hash, seeds, bytes in and out, peak memory; params over 1 KiB as hash and size |
| 33 | cli-and-problem-file | Snapshot tests of `--help` and of every diagnostic format | done | `crates/fem-cli/tests/snapshots`; `FEM_BLESS=1` writes them anew |
| 49, 50, 52, 53, 57 | cli-and-problem-file | `[macros]` syntax; `--dev` as a flag; run folder layout; older command names; same key in file and include | done | in the decision entry below; the guide shows the syntax |
|  | cli-and-problem-file | Docs: install guide, error catalog, problem-file doc, guide overview | done | the first and the last were true again since fix-up 3 and are checked; the other two are Claude Docs, corrected with this PR |
| 82 | interfaces-and-services | `max_cells` limit | done | points of a bc module come in blocks (D-139), the last type that refused |
| 83 | interfaces-and-services | `deadline_s` per call | done | `timeout` of a slot, else of the manifest (D-081) |
| 91 | interfaces-and-services | `[[error]]` author codes | done | the module's fix is the `help:` of its error; `fem explain` and `fem modules show` know its codes |
|  | interfaces-and-services | capabilities `dtypes` | done | row in `docs/deferred.md`, v2 (D-139) |
| 117 | interfaces-and-services | `multi_block = false` gets a pipelined stream | done | decision entry: blocks of up to 256 cells |
| 191 | kernel-crates-low | Optional timeout per module in the problem file | done | T0, T1; tested with a sleeping module |
| 220 | kernel-crates-low | `transport.spawn` shows the manifest line | done | `(command at modules/x/fem-module.toml:11)` |
| 200 | kernel-crates-low | `RunId` names the run folder and every checkpoint | done | type removed; decision entry |
| 199, 206 | kernel-crates-low | `nondimensionalize_time`; `units.time_scale_not_time`; task modes | done | decision entry, as built (D-138) |
| 227, 228, 229, 233, 239 | kernel-crates-low | `IdGen` bound; `mul`, `div`, `powi`; unit grammar; users of `Allocator`; T0 outputs | done | decision entry |
| 166 | kernel-crates-high | run.json record per call | done | see the row on call records |
| 168 | kernel-crates-high | Deadline of module calls in a run | done | see the row on `deadline_s` |
| 185, 186 | kernel-crates-high | Dirichlet value conflicts; `fem resume` | done | D-140 |
|  | kernel-crates-high | Whole runs agree with 1 and 16 threads | not done | stays as decided (D-137); fix-up 6 builds the test |
| 251 | sdks-and-docs | `--module-dir` with a relative folder | done | counts from the current folder |
| 252 | sdks-and-docs | `pip install fem-sdk pytest` in the template README | done | installs from a clone until the package is published |
| 253 | sdks-and-docs | `FEM_SKIP_LARGE_TESTS=1` | done | README and install page |
| 254 | sdks-and-docs | Python code samples: package names | done |  |
| 255 | sdks-and-docs | "The same code works in all of" T0, T1 and T2 | done | says what Python and T0 do not have |
| 273 | sdks-and-docs | Python class `FunctionSpace` | done | decision entry: `SpaceParts`, `DofMap`, `BasisTable` |
|  | user-help | 1. Errors that say what to do | done | with places in included files; 20 errors, then `fem check --all` |
|  | user-help | 2. Warnings that are seen once | deviated | `--deny-warnings` still means the warnings of the plan (D-106) |
|  | user-help | 3. `fem explain <code>` | done | all codes, and those of installed modules |
|  | user-help | 4. Finding options | done | after the review: `default` is a field of the schema, and `fem keys` has a column for it |
|  | user-help | 5. Starting up | done | `fem new problem`, `fem doctor`, "Your first problem", summary at the end of a run |
