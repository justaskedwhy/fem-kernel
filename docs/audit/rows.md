# What the audit of 2026-12-24 found

Every row of the audit of the design against the code that was missing, partial
or changed. A changed row with a decision was agreed on before and needs no
work. Every other row is named in the first column of a table of `fixup3.md`
to `fixup6.md`; `cargo xtask check` compares them, so that none is forgotten.

| Row | Part of the audit | What the design has | Found | Decision |
|---|---|---|---|---|
| 1 | cli-and-problem-file | `fem new problem` | missing |  |
| 2 | cli-and-problem-file | Check 5: each `params` table against the module's own parameter schema | missing |  |
| 3 | cli-and-problem-file | Time values in a related unit are scaled once at load (P-08) | missing |  |
| 4 | cli-and-problem-file | First run writes `modules.lock` | missing |  |
| 5 | cli-and-problem-file | `fem modules update` | missing |  |
| 6 | cli-and-problem-file | `fem modules info` with a module's `[[error]]` list | missing |  |
| 7 | cli-and-problem-file | Run report lists module hash changes since the last run | missing |  |
| 8 | cli-and-problem-file | `fem replay <run> --stage <id>` | missing |  |
| 9 | cli-and-problem-file | `keep_intermediates` and the `objects/` folder | missing |  |
| 10 | cli-and-problem-file | `--strict` on runs (re-check residuals, compare compiled kernels) | missing |  |
| 11 | cli-and-problem-file | `--validate off, basic or strict` on runs | missing |  |
| 12 | cli-and-problem-file | `fem bench` | missing |  |
| 13 | cli-and-problem-file | `fem services` | missing |  |
| 14 | cli-and-problem-file | `fem cache clear` | missing |  |
| 15 | cli-and-problem-file | `fem run --use slot=module` | missing |  |
| 16 | cli-and-problem-file | Warnings for deprecated keys and newer minor versions | missing |  |
| 17 | cli-and-problem-file | Warning when `allow_fd` makes the kernel use finite differences | missing |  |
| 18 | cli-and-problem-file | Expected `details` fields per code in the catalog | missing |  |
| 19 | cli-and-problem-file | Units of `[initial.*]` constants and expressions | partial |  |
| 20 | cli-and-problem-file | `[time]` values must be times | partial |  |
| 21 | cli-and-problem-file | `[units] check = "warn"` and `"off"` | partial |  |
| 22 | cli-and-problem-file | Check 8: boundary tags are checked by `fem check` | partial |  |
| 23 | cli-and-problem-file | Unknown `[[bc]] field` and wrong bc units are found by `fem check` | partial |  |
| 24 | cli-and-problem-file | Check 10: constraint values match the initial data at t = 0 | partial |  |
| 25 | cli-and-problem-file | `[geometry]` mistakes are found by `fem check` | partial |  |
| 26 | cli-and-problem-file | Check 14 and the memory estimate of `fem check` | partial |  |
| 27 | cli-and-problem-file | `fem report` | partial |  |
| 28 | cli-and-problem-file | Warnings raised during a run reach the console | partial |  |
| 29 | cli-and-problem-file | The console prints the chain of causes of an error | partial |  |
| 30 | cli-and-problem-file | Mistakes in `~/.fem/config.toml` are reported | partial |  |
| 31 | cli-and-problem-file | Includes inside an included file | partial |  |
| 32 | cli-and-problem-file | Call records in `run.json` | partial |  |
| 33 | cli-and-problem-file | Snapshot tests of `--help` and of every diagnostic format | partial |  |
| 34 | cli-and-problem-file | `assembly.scratch` | partial |  |
| 35 | cli-and-problem-file | `form.finite_difference` | missing |  |
| 36 | cli-and-problem-file | `mesh.bad_index` | partial |  |
| 37 | cli-and-problem-file | `mesh.cellmap_missing` | missing |  |
| 38 | cli-and-problem-file | `mesh.content_hash` | missing |  |
| 39 | cli-and-problem-file | `nonlinear.diverged` | missing |  |
| 40 | cli-and-problem-file | `plan.cycle` | missing |  |
| 41 | cli-and-problem-file | `plan.loop_control` | missing |  |
| 42 | cli-and-problem-file | `problem.scale_unrelated` | missing |  |
| 43 | cli-and-problem-file | `registry.hash_changed` | missing |  |
| 44 | cli-and-problem-file | `schema.deprecated` | missing |  |
| 45 | cli-and-problem-file | `schema.newer_minor` | missing |  |
| 46 | cli-and-problem-file | `topo.connectivity` | missing |  |
| 47 | cli-and-problem-file | `topo.facet_map` | missing |  |
| 48 | cli-and-problem-file | `topo.orientations` | missing |  |
| 49 | cli-and-problem-file | Same key in the main file and an include | changed |  |
| 50 | cli-and-problem-file | `[macros]` syntax | changed |  |
| 51 | cli-and-problem-file | `fem new --lang L TYPE ID` | changed | D-127 |
| 52 | cli-and-problem-file | `--dev` | changed |  |
| 53 | cli-and-problem-file | Run folder layout | changed |  |
| 54 | cli-and-problem-file | `[mesh] topology` | changed |  |
| 55 | cli-and-problem-file | `[failure] on_numerical` | changed |  |
| 56 | cli-and-problem-file | fem-cli depends on more crates than fem-plan | changed | D-129 |
| 57 | cli-and-problem-file | Older command names in the spec | changed |  |
| 58 | interfaces-and-services | `indicator` passed from postprocessor to mesh_transform (adaptive refinement loop) | missing |  |
| 59 | interfaces-and-services | mesh_transform output `parent` (required for refine and coarsen) | missing |  |
| 60 | interfaces-and-services | mesh_transform output `constraints` (hanging nodes) | missing |  |
| 61 | interfaces-and-services | mesh_transform capabilities `keeps_tags`, `makes_hanging` | missing |  |
| 62 | interfaces-and-services | `polytopes` capability: module elements and quadrature on polygons | missing |  |
| 63 | interfaces-and-services | element `evaluate` operation | missing |  |
| 64 | interfaces-and-services | formulation `assembles_global` | missing |  |
| 65 | interfaces-and-services | `prealloc` output-size hints | missing |  |
| 66 | interfaces-and-services | cubic Hermite interpolation for `off_grid = "interpolate"` | missing |  |
| 67 | interfaces-and-services | `initialize`: version negotiation and capability narrowing from the module's reply | missing |  |
| 68 | interfaces-and-services | check of manifest `interface.kernel_api` and `interface.pxf` ranges | missing |  |
| 69 | interfaces-and-services | deprecation warnings for old interface operations and fields | missing |  |
| 70 | interfaces-and-services | `fem replay`: rerun one recorded call | missing |  |
| 71 | interfaces-and-services | `fem services`: list the service table | missing |  |
| 72 | interfaces-and-services | `fem cache clear` | missing |  |
| 73 | interfaces-and-services | signed `attestation.json` | missing |  |
| 74 | interfaces-and-services | postprocessor `locations` and the stage 9 size check | missing |  |
| 75 | interfaces-and-services | `core.nonlinear.solve` in transient problems | partial |  |
| 76 | interfaces-and-services | element modules with more than one dof per face in 3D | partial |  |
| 77 | interfaces-and-services | plan-time pairing checks between modules (cell types, matrix kinds, degree) | partial |  |
| 78 | interfaces-and-services | integrator `accepts.densities` (separable or term) | partial |  |
| 79 | interfaces-and-services | linalg `reuses_setup` | partial |  |
| 80 | interfaces-and-services | writer receives postprocessor fields | partial |  |
| 81 | interfaces-and-services | writer capabilities `formats`, `time_series`, `links_run_file`, `node_ordering` | partial |  |
| 82 | interfaces-and-services | `max_cells` limit | partial |  |
| 83 | interfaces-and-services | `deadline_s` per call | partial |  |
| 84 | interfaces-and-services | `cores` in the run message = plan-time grant | partial |  |
| 85 | interfaces-and-services | `metrics` and `warnings` in a run result | partial |  |
| 86 | interfaces-and-services | output port checks: type, presence, units | partial |  |
| 87 | interfaces-and-services | error `recoverable` | partial |  |
| 88 | interfaces-and-services | service calls recorded in run.json | partial |  |
| 89 | interfaces-and-services | `[[provides.service]]` keys `pure`, `cost` | partial |  |
| 90 | interfaces-and-services | `[units] aliases` in a module manifest | partial |  |
| 91 | interfaces-and-services | `[[error]]` author codes | partial |  |
| 92 | interfaces-and-services | `[tests]` conformance and extra keys | partial |  |
| 93 | interfaces-and-services | capabilities `dtypes`, `max_threads` | partial |  |
| 94 | interfaces-and-services | operator `class` | partial |  |
| 95 | interfaces-and-services | informational capabilities never read: `adaptive_dt`; mesher `cell_types`, `max_order`; element `families`, `value_shapes`; `deterministic` | partial |  |
| 96 | interfaces-and-services | element `map_kind` values | partial |  |
| 97 | interfaces-and-services | nonlinear.solve options `line_search`, `jacobian_every`, `out` | partial |  |
| 98 | interfaces-and-services | `out` in linalg.solve, vector.combine, constraints.apply | partial |  |
| 99 | interfaces-and-services | `core.assemble.matrix` | partial |  |
| 100 | interfaces-and-services | `core.assemble.rhs` | partial |  |
| 101 | interfaces-and-services | `core.vector.norm` (wrms) | partial |  |
| 102 | interfaces-and-services | `core.form.eval` | partial |  |
| 103 | interfaces-and-services | `core.history.append` | partial |  |
| 104 | interfaces-and-services | `core.history.read` | partial |  |
| 105 | interfaces-and-services | `memory.alloc` | partial |  |
| 106 | interfaces-and-services | `log.message` | partial |  |
| 107 | interfaces-and-services | `core.linalg.matvec` | partial |  |
| 108 | interfaces-and-services | linalg.012: eigen shift-invert reuses the setup factorisation | partial |  |
| 109 | interfaces-and-services | form_compiler agreement on every fixture form and order | partial |  |
| 110 | interfaces-and-services | formulation.003 comparison with the reference | partial |  |
| 111 | interfaces-and-services | function_space.007 extraction | partial |  |
| 112 | interfaces-and-services | time_integrator.003 rejected step leaves nothing behind | partial |  |
| 113 | interfaces-and-services | polytope elements and quadrature in the suites | partial |  |
| 114 | interfaces-and-services | SDK FakeKernel with the full fixture pack | partial |  |
| 115 | interfaces-and-services | replay of `--keep` failure files in FakeKernel | partial |  |
| 116 | interfaces-and-services | macOS in the repository's own CI | partial |  |
| 117 | interfaces-and-services | `multi_block = false` gets a pipelined stream | changed |  |
| 118 | kernel-crates-high | Adaptive refinement loop (estimate, refine, back to stage 4) | missing |  |
| 119 | kernel-crates-high | Solver accepts the matrix kind, checked before the run | missing |  |
| 120 | kernel-crates-high | Quadrature weights sum to the reference cell measure (1e-12) | missing |  |
| 121 | kernel-crates-high | Positive Jacobian at every quadrature point | missing |  |
| 122 | kernel-crates-high | Validation levels: `--validate off\|basic\|strict` (spec), `--strict` (HLD) | missing |  |
| 123 | kernel-crates-high | Strict check: solver residual recomputed by the kernel in a run | missing |  |
| 124 | kernel-crates-high | Strict check: compiled kernels compared on sampled cells of the run mesh | missing |  |
| 125 | kernel-crates-high | `fem replay <run> --stage <id>` | missing |  |
| 126 | kernel-crates-high | `objects/` folder and `keep_intermediates` | missing |  |
| 127 | kernel-crates-high | Module `kernel_api` range checked against the kernel | missing |  |
| 128 | kernel-crates-high | Handshake reply negotiated: chosen versions, narrowed capabilities | missing |  |
| 129 | kernel-crates-high | `on_numerical = "retry_smaller_dt"` is acted on | missing |  |
| 130 | kernel-crates-high | Bad object saved for inspection on `invalid_output` | missing |  |
| 131 | kernel-crates-high | Peak memory per module call (T1) and bytes moved | missing |  |
| 132 | kernel-crates-high | Memory peak per stage in the report | missing |  |
| 133 | kernel-crates-high | Tracing span per stage, module call and service call | missing |  |
| 134 | kernel-crates-high | Run report flags non-deterministic modules | missing |  |
| 135 | kernel-crates-high | `pure` services cached automatically | missing |  |
| 136 | kernel-crates-high | Service `cost` hint used | missing |  |
| 137 | kernel-crates-high | Memory hints from manifests, with warning and budget reduction | missing |  |
| 138 | kernel-crates-high | Cubic Hermite interpolation of off-grid output | missing |  |
| 139 | kernel-crates-high | Newton option: line search | missing |  |
| 140 | kernel-crates-high | Newton option: Jacobian reuse every k | missing |  |
| 141 | kernel-crates-high | Newton divergence reported as `nonlinear.diverged` | missing |  |
| 142 | kernel-crates-high | Formulation with `assembles_global = true` | missing |  |
| 143 | kernel-crates-high | Warning when a Jacobian uses finite differences | missing |  |
| 144 | kernel-crates-high | Dev mode: module reload | missing |  |
| 145 | kernel-crates-high | Dev mode: full protocol trace | missing |  |
| 146 | kernel-crates-high | Single-symbol operator aliases such as the nabla sign | missing |  |
| 147 | kernel-crates-high | Golden plan (problem file to plan.json) for every example | missing |  |
| 148 | kernel-crates-high | 10M-cell assembly benchmark, time and memory per block size | missing |  |
| 149 | kernel-crates-high | Elasticity matrix against a serial reference, 1, 2, 16 threads | missing |  |
| 150 | kernel-crates-high | Weak-form parser fuzz target | missing |  |
| 151 | kernel-crates-high | Nightly CI: fuzzing, replay tests, large examples | missing |  |
| 152 | kernel-crates-high | Property tests on random forms | missing |  |
| 153 | kernel-crates-high | Dof renumbering (RCM) on by default, setting to turn it off | partial |  |
| 154 | kernel-crates-high | Output of a T1/T2 call passes its port check | partial |  |
| 155 | kernel-crates-high | Units of outputs checked against `[ports]` | partial |  |
| 156 | kernel-crates-high | PXF schema version of a port checked | partial |  |
| 157 | kernel-crates-high | Element supports the mesher's cell types, checked at plan time | partial |  |
| 158 | kernel-crates-high | Capabilities checked against the problem at plan time | partial |  |
| 159 | kernel-crates-high | `[runtime] max_service_depth` | partial |  |
| 160 | kernel-crates-high | Memory estimate in `fem check` | partial |  |
| 161 | kernel-crates-high | Assembly block size from the memory budget | partial |  |
| 162 | kernel-crates-high | Buffer placement by consumer tier at plan time | partial |  |
| 163 | kernel-crates-high | Leases on inputs taken in graph order | partial |  |
| 164 | kernel-crates-high | Solution transfer between meshes | partial |  |
| 165 | kernel-crates-high | Parent map returned by a mesh transform is kept | partial |  |
| 166 | kernel-crates-high | run.json record per call | partial |  |
| 167 | kernel-crates-high | run.json record per service call | partial |  |
| 168 | kernel-crates-high | Deadline of module calls in a run | partial |  |
| 169 | kernel-crates-high | Fallback module when the first one fails in the run | partial |  |
| 170 | kernel-crates-high | `mesh_transform` receives an error indicator | partial |  |
| 171 | kernel-crates-high | Constraint solve tests with hanging nodes | partial |  |
| 172 | kernel-crates-high | Fractional example against hand-computed element matrices | partial |  |
| 173 | kernel-crates-high | Manifest and problem-file fuzz targets | partial |  |
| 174 | kernel-crates-high | Every area-4 error code has a producer | partial |  |
| 175 | kernel-crates-high | `reduced_system` returns K_fc | changed |  |
| 176 | kernel-crates-high | Element matrices pass through ModuleHandle asynchronously | changed | D-123 |
| 177 | kernel-crates-high | T2 table | changed | D-123 |
| 178 | kernel-crates-high | Scheduler and tools inside fem-plan | changed | D-129 to D-131 |
| 179 | kernel-crates-high | TaskArbiter used by the scheduler | changed | D-132 |
| 180 | kernel-crates-high | Cores granted to a module call | changed | D-132 |
| 181 | kernel-crates-high | EndTime loop control | changed | D-132 |
| 182 | kernel-crates-high | Stored M, C, K instead of assembly at each step | changed | D-125 |
| 183 | kernel-crates-high | Eigen solver as its own type | changed | D-118 |
| 184 | kernel-crates-high | form_transform at run time | changed | D-134 |
| 185 | kernel-crates-high | Dirichlet value conflicts | changed |  |
| 186 | kernel-crates-high | `fem resume` command | changed |  |
| 187 | kernel-crates-high | Thread agreement of whole runs, 1 and 16 threads | changed |  |
| 188 | kernel-crates-low | Deprecated keys stay readable with warning `schema.deprecated` | missing |  |
| 189 | kernel-crates-low | Warning when a newer-minor message has fields this kernel ignores (`schema.newer_minor`) | missing |  |
| 190 | kernel-crates-low | Usage warning: a parameter given for a module the plan never runs | missing |  |
| 191 | kernel-crates-low | Optional timeout per module in the problem file | missing |  |
| 192 | kernel-crates-low | Loom model test of budget accounting | missing |  |
| 193 | kernel-crates-low | Golden PXF object files shared by the kernel, Python and C++ | missing |  |
| 194 | kernel-crates-low | Warning when reserved huge pages are not available | missing |  |
| 195 | kernel-crates-low | Unit aliases in a module manifest | partial |  |
| 196 | kernel-crates-low | A mismatch becomes an error or a warning as `[units] check` says | partial |  |
| 197 | kernel-crates-low | Mismatch hint gives the exact factor ("values differ by 2.54") | partial |  |
| 198 | kernel-crates-low | An alias keeps its own name in display and messages | partial |  |
| 199 | kernel-crates-low | `nondimensionalize_time` used for time quantities | partial |  |
| 200 | kernel-crates-low | `RunId` names the run folder and every checkpoint | partial |  |
| 201 | kernel-crates-low | `negotiate`: highest common version at the handshake | partial |  |
| 202 | kernel-crates-low | Readers for the current and the previous major version | partial |  |
| 203 | kernel-crates-low | Valid and invalid samples for every schema | partial |  |
| 204 | kernel-crates-low | Load diagnostics also written to the run log as JSON | partial |  |
| 205 | kernel-crates-low | Fuzz targets (units, schema, PXF header and bin, transport) | partial |  |
| 206 | kernel-crates-low | Tasks run single-threaded or parallel by mode | partial |  |
| 207 | kernel-crates-low | Lease registry in the run report | partial |  |
| 208 | kernel-crates-low | Reserved huge pages freed correctly | partial |  |
| 209 | kernel-crates-low | Huge pages for large segments | partial |  |
| 210 | kernel-crates-low | Optional HDF5 compression | partial |  |
| 211 | kernel-crates-low | A new node ordering is a data file and needs no code | partial |  |
| 212 | kernel-crates-low | `mesh.bad_index` | partial |  |
| 213 | kernel-crates-low | Inverted-cell diagnostic names each bad cell, its vertices, the signed volume and a hint | partial |  |
| 214 | kernel-crates-low | Topology declared by the chosen modules, built up front and budgeted | partial |  |
| 215 | kernel-crates-low | Hand-checked edges, faces and orientations in every built-in cell type | partial |  |
| 216 | kernel-crates-low | Warning when a module keeps growing across loop iterations | partial |  |
| 217 | kernel-crates-low | Warning when a module uses far more than its memory hint | partial |  |
| 218 | kernel-crates-low | Plain summation as an option | partial |  |
| 219 | kernel-crates-low | Least recently used order when there is no next-use hint | partial |  |
| 220 | kernel-crates-low | `transport.spawn` shows the manifest line | partial |  |
| 221 | kernel-crates-low | `tracing` spans named `<crate>.<op>` | partial |  |
| 222 | kernel-crates-low | Every error enum is `#[non_exhaustive]` | partial |  |
| 223 | kernel-crates-low | `#![forbid(unsafe_code)]` in every safe crate | partial |  |
| 224 | kernel-crates-low | Rules tested as exact for their degree on every cell | partial |  |
| 225 | kernel-crates-low | Error `units.time_scale_not_time` | partial |  |
| 226 | kernel-crates-low | Round trip pxf-1 to VTK and Gmsh for every order shipped | partial |  |
| 227 | kernel-crates-low | `IdGen<T: From<u64>>` | changed |  |
| 228 | kernel-crates-low | `mul`, `div`, `powi` return a plain Unit | changed |  |
| 229 | kernel-crates-low | Unit grammar | changed |  |
| 230 | kernel-crates-low | schemas/ layout and messages | changed | D-096 |
| 231 | kernel-crates-low | ErrorObject fields | changed | D-106 |
| 232 | kernel-crates-low | Refusal above the core budget is its own error | changed | D-120 |
| 233 | kernel-crates-low | Only fem-store calls `Allocator` | changed |  |
| 234 | kernel-crates-low | `PxfType` with typed `Meta` and generated `ArraySpec` | changed | D-121 |
| 235 | kernel-crates-low | One Segment per object | changed | D-075 |
| 236 | kernel-crates-low | Signatures of put, make_room, history and step staging | changed | D-121 |
| 237 | kernel-crates-low | StateSet hands out refs with leases | changed | D-125 |
| 238 | kernel-crates-low | Message ids are `CallId`, errors `ErrorObject` | changed | D-096 |
| 239 | kernel-crates-low | T0 outputs | changed |  |
| 240 | sdks-and-docs | `fem_sdk.testing.fixtures`: `fixtures.cell_batch("unit_square_tri", order=2)` | missing |  |
| 241 | sdks-and-docs | C++ library: load the pack meshes for unit tests | missing |  |
| 242 | sdks-and-docs | C++: load the files that `fem conform --keep` saves and replay them | missing |  |
| 243 | sdks-and-docs | `fem modules add` runs the CMake build of a C++ module given as source | missing |  |
| 244 | sdks-and-docs | C++ release archive per platform (headers, static libraries, CMake files) | missing |  |
| 245 | sdks-and-docs | Hot-path rules of T2 formulations checked in dev mode | missing |  |
| 246 | sdks-and-docs | E15 adaptive L-shape with hanging nodes | missing |  |
| 247 | sdks-and-docs | E16 Laplace-Beltrami on the sphere | missing |  |
| 248 | sdks-and-docs | `fem modules list` after building, run in the clone | partial |  |
| 249 | sdks-and-docs | "The new module passes all five [rungs] as it is" | partial |  |
| 250 | sdks-and-docs | `fem modules add` for a Python module | partial |  |
| 251 | sdks-and-docs | `--module-dir` with a relative folder | partial |  |
| 252 | sdks-and-docs | `pip install fem-sdk pytest` in the README of every new Python module | partial |  |
| 253 | sdks-and-docs | Laptop advice for `cargo test` (`FEM_SKIP_LARGE_TESTS=1`) | partial |  |
| 254 | sdks-and-docs | Python code samples: package names | partial |  |
| 255 | sdks-and-docs | "The same code works in all of" T0, T1 and T2 | partial |  |
| 256 | sdks-and-docs | Python FakeKernel answers `core.*` services from built-in versions | partial |  |
| 257 | sdks-and-docs | C++ FakeKernel answers `core.*` services from built-in versions | partial |  |
| 258 | sdks-and-docs | `FakeKernel(module="./my_diffusion")`: a module given by folder | partial |  |
| 259 | sdks-and-docs | Python: load `--keep` files into FakeKernel and replay | partial |  |
| 260 | sdks-and-docs | T2 formulation evaluated by several threads at once | partial |  |
| 261 | sdks-and-docs | Version negotiation: highest common version, both sides | partial |  |
| 262 | sdks-and-docs | C++: "too old" error names the minimum SDK version | partial |  |
| 263 | sdks-and-docs | `call` scalars carry units where the schema says so | partial |  |
| 264 | sdks-and-docs | Python wheels for macOS arm64 and x86_64 | partial |  |
| 265 | sdks-and-docs | E3 Cook's membrane reference value | partial |  |
| 266 | sdks-and-docs | E7 central difference: time order 2 | partial |  |
| 267 | sdks-and-docs | E8 rates on the smooth part of the boundary-layer solution | partial |  |
| 268 | sdks-and-docs | pydantic/JSON models by datamodel-code-generator and quicktype | changed | D-127 |
| 269 | sdks-and-docs | Operation names `setup`, `tabulate`, `eval_cells` ... | changed | D-127 |
| 270 | sdks-and-docs | T2 calls pass typed structs | changed | D-127 |
| 271 | sdks-and-docs | C++ step-size helpers | changed | D-127 |
| 272 | sdks-and-docs | `std::stop_token` in C++ | changed | D-127 |
| 273 | sdks-and-docs | Python class `FunctionSpace` in `fem_sdk.pxf` | changed |  |
| 274 | sdks-and-docs | Template CI installs a released kernel | changed | accepted with M6: no release exists |
