# Fix-up 3: correctness

What became of the rows of `rows.md` in pull request 11.

| Rows | Part of the audit | Item | Status | Notes |
|---|---|---|---|---|
| 2 | cli-and-problem-file | Check 5: each `params` table against the module's own parameter schema | done | `fem check` compares every `params` table with the manifest's `[parameters]`, with the line and "did you mean". A module without `[parameters]` gives a warning. |
| 17 | cli-and-problem-file | Warning when `allow_fd` makes the kernel use finite differences | done | warning `form.finite_difference`; test with a module operator |
| 19 | cli-and-problem-file | Units of `[initial.*]` constants and expressions | done | constants, expressions and files, against the field's unit (divided by time for `rate`) |
| 20 | cli-and-problem-file | `[time]` values must be times | done | every value of `[time]` and `[output]` must be a time |
| 21 | cli-and-problem-file | `[units] check = "warn"` and `"off"` | done | initial data, boundary values, `eigen.target`, `[expect]`, files, ports and bc modules follow `error`, `warn`, `off` |
| 22 | cli-and-problem-file | Check 8: boundary tags are checked by `fem check` | done | meshers say in `x-tags` of their `[geometry]` schema which tags they make; unknown when another module changes the mesh without `keeps_tags` |
| 23 | cli-and-problem-file | Unknown `[[bc]] field` and wrong bc units are found by `fem check` | done | found by `fem check`, with "did you mean" |
| 25 | cli-and-problem-file | `[geometry]` mistakes are found by `fem check` | done | manifest table `[geometry]` (schema 1.1), declared by box_mesher, gmsh and the mesher templates |
| 27 | cli-and-problem-file | `fem report` | done | kernel version, problem hash, settings, stage times, `[expect]` results and memory |
| 30 | cli-and-problem-file | Mistakes in `~/.fem/config.toml` are reported | done | file, line and "did you mean", as for a problem file |
| 34 | cli-and-problem-file | `assembly.scratch` | done | code retired: `mesh.inverted_cell` took its place |
| 35 | cli-and-problem-file | `form.finite_difference` | done | raised as a warning |
| 36 | cli-and-problem-file | `mesh.bad_index` | done | code retired: `pxf.index_range` finds a bad index first |
| 37 | cli-and-problem-file | `mesh.cellmap_missing` | done | raised when a refining or coarsening module changes the number of cells and returns no `parent` |
| 38 | cli-and-problem-file | `mesh.content_hash` | done | code retired: nothing in the design can give it |
| 39 | cli-and-problem-file | `nonlinear.diverged` | done | raised when the residual is not finite, or 1e10 times its smallest value |
| 40 | cli-and-problem-file | `plan.cycle` | done | code retired: the generated graph has no cycles |
| 41 | cli-and-problem-file | `plan.loop_control` | done | code retired: the generated graph has no such error |
|  | cli-and-problem-file | `problem.scale_unrelated` | deviated | kept with `planned = "fix-up 4"` in the catalog: P-08 is built there |
| 43 | cli-and-problem-file | `registry.hash_changed` | deviated | kept with `planned = "fix-up 6"`: the hash-change report is built there |
| 44 | cli-and-problem-file | `schema.deprecated` | deviated | kept with `planned = "fix-up 6"`: deprecation warnings are built there |
| 45 | cli-and-problem-file | `schema.newer_minor` | deviated | kept with `planned = "fix-up 6"`: newer-minor warnings are built there |
| 46 | cli-and-problem-file | `topo.connectivity` | done | code retired: topology tables cannot fail this way after the PXF check |
| 47 | cli-and-problem-file | `topo.facet_map` | done | code retired, same reason |
| 48 | cli-and-problem-file | `topo.orientations` | done | code retired, same reason |
| 54 | cli-and-problem-file | `[mesh] topology` | done | `declared` (default) and `on_demand` |
| 55 | cli-and-problem-file | `[failure] on_numerical` | done | `stop` (default) and `retry_smaller_dt` |
| 61 | interfaces-and-services | mesh_transform capabilities `keeps_tags`, `makes_hanging` | done | both are compared with the mesh the module returns |
|  | interfaces-and-services | formulation `assembles_global` | deviated | refused with `plan.not_supported` and a row in docs/deferred.md; the operation `assemble` comes with fix-up 5 (D-138) |
| 65 | interfaces-and-services | `prealloc` output-size hints | deviated | field removed from the envelope (D-138): the kernel cannot know the size before the module runs |
| 67 | interfaces-and-services | `initialize`: version negotiation and capability narrowing from the module's reply | done | highest common versions; the reply may narrow capabilities, never widen them |
| 68 | interfaces-and-services | check of manifest `interface.kernel_api` and `interface.pxf` ranges | done | checked while planning, `schema.unsupported_version` |
| 74 | interfaces-and-services | postprocessor `locations` and the stage 9 size check | done | locations, type and length of every field output |
| 77 | interfaces-and-services | plan-time pairing checks between modules (cell types, matrix kinds, degree) | done | cell types, matrix kinds, degree, order and node ordering |
| 78 | interfaces-and-services | integrator `accepts.densities` (separable or term) | done | boolean or list; separable and term densities apart |
| 79 | interfaces-and-services | linalg `reuses_setup` | done | `false` sets the solver up again for every solve |
| 80 | interfaces-and-services | writer receives postprocessor fields | done | optional input `fields` of `writer/1`; vtkhdf writes them (point and cell data) |
| 81 | interfaces-and-services | writer capabilities `formats`, `time_series`, `links_run_file`, `node_ordering` | done | one call per output or one for all, link to results.h5, ordering checked against `[output] node_ordering` |
|  | interfaces-and-services | `max_cells` limit | deviated | formulation, element, linalg and the other types; boundary points of a bc module are refused above the limit, not sent in parts |
| 84 | interfaces-and-services | `cores` in the run message = plan-time grant | done | the grant, and at most the module's `max_threads` |
| 85 | interfaces-and-services | `metrics` and `warnings` in a run result | done | warnings as `host.module_warning` in run.json and the report, metrics in the call record |
| 86 | interfaces-and-services | output port checks: type, presence, units | done | also for T1 and T2 |
| 87 | interfaces-and-services | error `recoverable` | done | decides whether a failed step is tried again; without it, numerical errors are |
| 90 | interfaces-and-services | `[units] aliases` in a module manifest | done | aliases count in ports, params and operators of that module |
| 93 | interfaces-and-services | capabilities `dtypes`, `max_threads` | deviated | `max_threads` limits the grant. `dtypes` is in no interface schema, so there is nothing to read. |
|  | interfaces-and-services | operator `class` | deviated | `space` is what the kernel does; `time` is removed from the manifest schema (D-138) |
| 95 | interfaces-and-services | informational capabilities never read: `adaptive_dt`; mesher `cell_types`, `max_order`; element `families`, `value_shapes`; `deterministic` | deviated | `cell_types`, `max_order` and `value_shapes` are checked. `families` and `adaptive_dt` only describe the module: nothing in a problem can disagree with them. The report on `deterministic` is in fix-up 6. |
| 96 | interfaces-and-services | element `map_kind` values | done | the names of the interface: `double_covariant_piola`, `double_contravariant_piola` |
| 97 | interfaces-and-services | nonlinear.solve options `line_search`, `jacobian_every`, `out` | done |  |
| 98 | interfaces-and-services | `out` in linalg.solve, vector.combine, constraints.apply | done | the answer takes the place of the object that `out` names |
| 99 | interfaces-and-services | `core.assemble.matrix` | done | `u` counts with and without constraints |
| 100 | interfaces-and-services | `core.assemble.rhs` | done |  |
| 101 | interfaces-and-services | `core.vector.norm` (wrms) | done | new `atol_dofs`, `rtol_dofs`: one value per dof |
| 102 | interfaces-and-services | `core.form.eval` | done | several variables (`vars`), coefficients of x stay refused, those of t take `t` |
| 103 | interfaces-and-services | `core.history.append` | done | `step`, `t` and several named vectors (`values`) |
| 104 | interfaces-and-services | `core.history.read` | done | ranges (`count`), `names`, stamps |
| 105 | interfaces-and-services | `memory.alloc` | done | size from `dtype` and `shape`; `tag` in messages |
| 106 | interfaces-and-services | `log.message` | done |  |
| 107 | interfaces-and-services | `core.linalg.matvec` | done | unit of the matrix times that of the vector |
| 190 | kernel-crates-low | Usage warning: a parameter given for a module the plan never runs | done | a warning for params of a slot that never runs |
| 194 | kernel-crates-low | Warning when reserved huge pages are not available | done | one warning in the log, with what to set |
| 195 | kernel-crates-low | Unit aliases in a module manifest | done |  |
| 196 | kernel-crates-low | A mismatch becomes an error or a warning as `[units] check` says | done |  |
| 197 | kernel-crates-low | Mismatch hint gives the exact factor ("values differ by 2.54") | done | in every unit mismatch the kernel reports |
| 201 | kernel-crates-low | `negotiate`: highest common version at the handshake | done |  |
| 208 | kernel-crates-low | Reserved huge pages freed correctly | done | unmapped with the whole huge pages; only read through and unit-tested, this machine has no reserved pages |
| 212 | kernel-crates-low | `mesh.bad_index` | done | code retired |
| 213 | kernel-crates-low | Inverted-cell diagnostic names each bad cell, its vertices, the signed volume and a hint | done | up to 20 cells, with vertices, signed volume and a hint; the total count |
| 216 | kernel-crates-low | Warning when a module keeps growing across loop iterations | done | after every step; the warning needs 10 growing steps in a row |
| 217 | kernel-crates-low | Warning when a module uses far more than its memory hint | done | manifest `[memory] hint` |
| 222 | kernel-crates-low | Every error enum is `#[non_exhaustive]` | done |  |
| 223 | kernel-crates-low | `#![forbid(unsafe_code)]` in every safe crate | done |  |
| 224 | kernel-crates-low | Rules tested as exact for their degree on every cell | done | monomials on every cell |
| 225 | kernel-crates-low | Error `units.time_scale_not_time` | done | raised while planning, with a test |
| 119 | kernel-crates-high | Solver accepts the matrix kind, checked before the run | done | at plan time from the form (symmetric or not); the solver gets the kind |
| 120 | kernel-crates-high | Quadrature weights sum to the reference cell measure (1e-12) | done | 1e-12, relative; the rule is kept in the run folder under bad/ |
| 121 | kernel-crates-high | Positive Jacobian at every quadrature point | done | `mesh.inverted_cell` for a determinant <= 0 at any quadrature point |
| 127 | kernel-crates-high | Module `kernel_api` range checked against the kernel | done |  |
| 128 | kernel-crates-high | Handshake reply negotiated: chosen versions, narrowed capabilities | done |  |
| 129 | kernel-crates-high | `on_numerical = "retry_smaller_dt"` is acted on | done | half the step, at most `max_rejects` in a row; the report counts them |
| 130 | kernel-crates-high | Bad object saved for inspection on `invalid_output` | done | folder `bad/` of the run |
| 137 | kernel-crates-high | Memory hints from manifests, with warning and budget reduction | deviated | hint, warning at twice the hint, leak warning. The budget is not reduced: by D-066 a hint reserves nothing. |
| 139 | kernel-crates-high | Newton option: line search | done |  |
| 140 | kernel-crates-high | Newton option: Jacobian reuse every k | done |  |
| 141 | kernel-crates-high | Newton divergence reported as `nonlinear.diverged` | done |  |
|  | kernel-crates-high | Formulation with `assembles_global = true` | deviated | refused, as in interfaces-and-services.md; built in fix-up 5 (D-138) |
| 143 | kernel-crates-high | Warning when a Jacobian uses finite differences | done |  |
| 153 | kernel-crates-high | Dof renumbering (RCM) on by default, setting to turn it off | done | on by default, `[space] renumber = false` turns it off |
| 154 | kernel-crates-high | Output of a T1/T2 call passes its port check | done |  |
| 155 | kernel-crates-high | Units of outputs checked against `[ports]` | done |  |
| 156 | kernel-crates-high | PXF schema version of a port checked | done | major version, for inputs and outputs |
| 157 | kernel-crates-high | Element supports the mesher's cell types, checked at plan time | done | when the mesher and the element have no cell type in common; the mesh itself is checked in the run |
| 158 | kernel-crates-high | Capabilities checked against the problem at plan time | done | see the pairing row above |
| 159 | kernel-crates-high | `[runtime] max_service_depth` | done | key in the problem file, as the hint says |
| 169 | kernel-crates-high | Fallback module when the first one fails in the run | deviated | every slot. Not for the `step` of an integrator that has started: the next module would not have its history. |
| 174 | kernel-crates-high | Every area-4 error code has a producer | done | raised or retired; `element.unsupported_degree` is for authors, the SDK templates raise it |
| 248 | sdks-and-docs | `fem modules list` after building, run in the clone | done | sources of the reference modules without a build are left out |
| 249 | sdks-and-docs | "The new module passes all five [rungs] as it is" | done | quadrature and mesh_transform now pass; `sdk/test-templates.sh` runs the examples with them in CI |
| 250 | sdks-and-docs | `fem modules add` for a Python module | done | the module folder goes into PYTHONPATH as an absolute path; run by hand with a new Python module |
| 261 | sdks-and-docs | Version negotiation: highest common version, both sides | done | both SDKs send what they have and take what the kernel chose |
| 262 | sdks-and-docs | C++: "too old" error names the minimum SDK version | done |  |
