# Fix-up 5: operators, diagnosis, adaptive runs, SDKs

What became of the rows of `rows.md` in pull requests 13 and 14.

| Rows | Part of the audit | Item | Status | Notes |
|---|---|---|---|---|
| 8 | cli-and-problem-file | `fem replay <run> --stage <id>` | done | also `--call N`; without kept objects it replays the call that failed, from `bad/`; exit code 5 when the result differs |
| 9 | cli-and-problem-file | `keep_intermediates` and the `objects/` folder | done | `[diagnostics] keep_intermediates` or `--keep-intermediates` |
| 10 | cli-and-problem-file | `--strict` on runs | done | is `--validate strict` (D-137 keeps one name) |
| 11 | cli-and-problem-file | `--validate off, basic or strict` on runs | done | flag and `[diagnostics] validate`; strict checks solver residuals and compiled kernels, both tested with a module that is wrong |
| 24 | cli-and-problem-file | Check 10: constraint values match the initial data at t = 0 | deviated | `fem check` compares constant values; expressions and files need the mesh and are compared at the start of the run, as before |
| 26 | cli-and-problem-file | Check 14 and the memory estimate of `fem check` | deviated | `memory: about ...` line and `memory` in the JSON; a budget that cannot be enough is `plan.budget` (exit 4); needs a mesher that says how many cells it makes, see deviation 4 |
| 64 | interfaces-and-services | formulation `assembles_global` | done | optional operation `assemble`; `local` is no longer required; the kernel folds the constraints |
| 70 | interfaces-and-services | `fem replay`: rerun one recorded call | done | `--call N` |
| 88 | interfaces-and-services | service calls recorded in run.json | done | inputs, `version`, `provider` |
| 94 | interfaces-and-services | operator `class` | done | `space` or `time.<label>`; the kernel reads the first part (D-139); `fem modules list --class` |
| 122 | kernel-crates-high | Validation levels `--validate off\|basic\|strict`, `--strict` | done | see above |
| 123, 124 | kernel-crates-high | Strict check: compiled kernels compared on sampled cells of the run mesh | done | up to 8 cells of some blocks; `stats.compared_cells` |
| 125 | kernel-crates-high | `fem replay <run> --stage <id>` | done | see above |
| 126 | kernel-crates-high | `objects/` folder and `keep_intermediates` | done | see above |
| 142 | kernel-crates-high | Formulation with `assembles_global = true` | done | see above |
| 146 | kernel-crates-high | Single-symbol operator aliases such as the nabla sign | done | `[operators]`, for words and single signs |
| 160 | kernel-crates-high | Memory estimate in `fem check` | deviated | as Check 14; `plan.json` has it under `memory.estimate` |
| 161 | kernel-crates-high | Assembly block size from the memory budget | deviated | blocks stay at 256 cells and are computed in smaller pieces, see deviation 5 |
|  | kernel-crates-high | Buffer placement by consumer tier at plan time | deviated | objects for T1 modules are made in shared memory at once; inputs of point operators are still copied |
| 163 | kernel-crates-high | Leases on inputs taken in graph order | done | read leases through the arbiter for the length of a call |
| 167 | kernel-crates-high | run.json record per service call | done | see above |
| 58 | interfaces-and-services | `indicator` passed from postprocessor to mesh_transform | done | `[adapt]`; new capability `indicator` of postprocessors |
| 62 | interfaces-and-services | `polytopes`: module elements and quadrature on polygons | done | cell type `polygon<n>`, 3 to 32 sides, convex; polyhedra are a row in docs/deferred.md |
| 63 | interfaces-and-services | element `evaluate` operation | done | capability `evaluate`; asked for instead of the table when only values are needed |
| 66 | interfaces-and-services | cubic Hermite for `off_grid = "interpolate"` | done | cubic Hermite for every problem through the output.interpolate hook |
| 75 | interfaces-and-services | `core.nonlinear.solve` in transient problems | done | the module gives the terms of the implicit step (`terms`, `b`) |
| 76 | interfaces-and-services | element modules with more than one dof per face in 3D | done | matched by the points of the dofs, or by the new array `face_perms` |
| 113 | interfaces-and-services | polytope elements and quadrature in the suites | not done | owned by fix-up 6 (item 6 of its list); the element suite takes polygons, the quadrature suite does not yet |
| 114 | interfaces-and-services | SDK FakeKernel with the full fixture pack | done | both SDKs; `fixtures.cell_batch` refuses polygons |
| 115 | interfaces-and-services | replay of `--keep` failure files in FakeKernel | done | both SDKs |
| 118 | kernel-crates-high | Adaptive refinement loop | done | also in the plan graph |
| 138 | kernel-crates-high | Cubic Hermite interpolation of off-grid output | done | cubic Hermite for every problem through the output.interpolate hook |
| 162 | kernel-crates-high | Buffer placement by consumer tier at plan time | deviated | inputs of point operators are written once, straight into shared memory |
| 164 | kernel-crates-high | Solution transfer between meshes | done | the start value of the next solve |
| 165 | kernel-crates-high | Parent map returned by a mesh transform is kept | done | used by the transfer |
| 170 | kernel-crates-high | `mesh_transform` receives an error indicator | done |  |
| 209 | kernel-crates-low | Huge pages for large segments | done | shared segments too; "reserved" uses transparent pages for them, see deviation 5 |
| 210 | kernel-crates-low | Optional HDF5 compression | done | `[output] compression` |
| 211 | kernel-crates-low | A new node ordering is a data file | done | `[mesh] node_orderings` |
| 214 | kernel-crates-low | Topology declared by the chosen modules | done | capability `topology` of function_space modules; the tables also reach the module, see deviation 6 |
| 218 | kernel-crates-low | Plain summation as an option | done | `sum = "plain"` in `core.history.combine` |
| 219 | kernel-crates-low | LRU order when the next use is unknown | done |  |
| 240 | sdks-and-docs | `fem_sdk.testing.fixtures`, `fixtures.cell_batch` | done | also C++ |
| 243 | sdks-and-docs | `fem modules add` builds C++ source with CMake | done |  |
| 245 | sdks-and-docs | Hot-path rules of T2 formulations checked in dev mode | done | service calls, batches and `ctx.alloc`; in dev builds of C++ modules also `new` (D-146), see deviation 16 |
| 246 | sdks-and-docs | E15 adaptive L-shape with hanging nodes | done | Q1, P1, Q2 and a comparison with equal cells |
| 247 | sdks-and-docs | E16 Laplace-Beltrami on the sphere | done | P1 and P2, L2 and gradient orders |
| 256 | sdks-and-docs | Python FakeKernel: the three missing services | done | `core.assemble.term`, `core.form.eval`, `core.nonlinear.solve` |
| 257 | sdks-and-docs | C++ FakeKernel: the same | done |  |
| 258 | sdks-and-docs | `FakeKernel` with a module given by folder | done | both SDKs |
| 242, 259 | sdks-and-docs | Load `--keep` files into FakeKernel and replay | done | `fem/replay.hpp` needs HDF5 and is a header of its own |
| 260 | sdks-and-docs | T2 formulation evaluated by several threads at once | deviated | a copy of the module per thread; not for modules that ask for other services than memory, log and units |
|  | sdks-and-docs | C++: "too old" names the minimum SDK version | done |  |
| 263 | sdks-and-docs | `call` scalars carry units | deviated | `call.time_unit` and `call.quantity("dt")`; the numbers stay plain |
| 265 | sdks-and-docs | E3 reference value | done | a second paper has 7.769 for E = 250, which is 8.074 here (1/E), 0.02% from 8.075 |
| 266 | sdks-and-docs | E7 central difference: time order 2 | done | `central_difference_rate.toml`, 2.05 measured |
| 267 | sdks-and-docs | E8 rates on the smooth part of the layer solution | done | SUPG 2.01 and 1.00, DG 2.00 and 1.00; new key `where` in `[expect]` |
