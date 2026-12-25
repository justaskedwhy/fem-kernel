# Fix-up 6: tooling and tests

What became of the rows of `rows.md` in the pull request "Fix-up 6". Its
description lists the deviations in full.

| Rows | Part of the audit | Item | Status | Notes |
|---|---|---|---|---|
| 5 | cli-and-problem-file | `fem modules update` | done | also says which modules changed on disk, and asks nothing |
| 6 | cli-and-problem-file | `fem modules info` with a module's `[[error]]` list | done |  |
| 7 | cli-and-problem-file | Run report lists module hash changes since the last run | done | `changed` in report.json and `registry.hash_changed`, a warning that `--deny-warnings` does not count |
| 12 | cli-and-problem-file | `fem bench` | done | stage by stage, as it is and with your modules in it |
| 13 | cli-and-problem-file | `fem services` | done |  |
| 71 | interfaces-and-services | `fem services`: list the service table | done | see above |
| 14 | cli-and-problem-file | `fem cache clear` | done |  |
| 72 | interfaces-and-services | `fem cache clear` | done | see above |
| 16 | cli-and-problem-file | Warnings for deprecated keys and newer minor versions | done |  |
| 188 | kernel-crates-low | Deprecated keys stay readable with warning `schema.deprecated` | done | a key is marked `deprecated` in its schema |
| 189 | kernel-crates-low | Warning when a newer-minor message has fields this kernel ignores (`schema.newer_minor`) | done | files and messages |
| 69 | interfaces-and-services | deprecation warnings for old interface operations and fields | done | the same mark in the interface descriptors; none is old yet |
| 89 | interfaces-and-services | `[[provides.service]]` keys `pure`, `cost` | done | `pure` allows the cache, `cost` makes the kernel suggest it |
| 135 | kernel-crates-high | `pure` services cached automatically | done | opt-in by service, `cache = [...]` (D-137); off in development mode |
| 136 | kernel-crates-high | Service `cost` hint used | done | an info line in the log |
| 73 | interfaces-and-services | signed `attestation.json` | done | `fem modules attest`; trust is the file `~/.fem/trusted-signers.toml`, which the user edits |
| 92 | interfaces-and-services | `[tests]` conformance and extra keys | done | `conformance` must be an interface the module implements; `extra` runs with `fem test --conformance` |
| 108 | interfaces-and-services | linalg.012: eigen shift-invert reuses the setup factorisation | deviated | no output says how often a module factorised, so the test checks the results of repeated searches, another shift, and a solve in between |
| 109 | interfaces-and-services | form_compiler agreement on every fixture form and order | done | orders 1 and 2; form_transform too |
| 110 | interfaces-and-services | formulation.003 comparison with the reference | done | new key `form` in `[[conformance.cases]]` |
| 111 | interfaces-and-services | function_space.007 extraction | done | the global basis is independent, for up to 600 unknowns |
| 112 | interfaces-and-services | time_integrator.003 rejected step leaves nothing behind | deviated | the kernel itself discards history and qp_state of a rejected step (tested in fem-cli); the suite compares every step that follows |
| 131 | kernel-crates-high | Peak memory per module call (T1) and bytes moved | done |  |
| 132 | kernel-crates-high | Memory peak per stage in the report | done |  |
| 133 | kernel-crates-high | Tracing span per stage, module call and service call | done | `exec.stage`, `host.call`, `host.service` |
| 221 | kernel-crates-low | `tracing` spans named `<crate>.<op>` | deviated | tasks, stages, module calls and service calls; an allocation is an event, a span for each would cost more than it |
| 134 | kernel-crates-high | Run report flags non-deterministic modules | done |  |
| 207 | kernel-crates-low | Lease registry in the run report | done | leases of modules |
| 204 | kernel-crates-low | Load diagnostics also written to the run log as JSON | deviated | findings of a check or run are in log.jsonl; a file that cannot be read has no run folder yet, so those are on the console only (`--log json`) |
| 144 | kernel-crates-high | Dev mode: module reload | done |  |
| 145 | kernel-crates-high | Dev mode: full protocol trace | deviated | `protocol.jsonl` holds the messages; the frames that hand over shared memory are below that level and not in it |
| 198 | kernel-crates-low | An alias keeps its own name in display and messages | done | `degrees (10^-3*K)` in every message about units |
| 202 | kernel-crates-low | Readers for the current and the previous major version | not done | nothing to read until a 2.0 exists; proposal in the pull request |
| 203 | kernel-crates-low | Valid and invalid samples for every schema | done | `schemas/examples/pxf`, conformance records and attestations |
| 193 | kernel-crates-low | Golden PXF object files shared by the kernel, Python and C++ | done | 9 types; content hashes are compared by the kernel only |
| 147 | kernel-crates-high | Golden plan (problem file to plan.json) for every example | done |  |
| 148 | kernel-crates-high | 10M-cell assembly benchmark, time and memory per block size | done | `cargo bench -p fem-assembly` |
| 149 | kernel-crates-high | Elasticity matrix against a serial reference, 1, 2, 16 threads | done | the same bits |
| 150 | kernel-crates-high | Weak-form parser fuzz target | done | `weak_form` |
| 173 | kernel-crates-high | Manifest and problem-file fuzz targets | done | `manifest`, `problem_file` |
| 205 | kernel-crates-low | Fuzz targets (units, schema, PXF header and bin, transport) | done | CI builds them and runs each for 5 seconds |
| 151 | kernel-crates-high | Nightly CI: fuzzing, replay tests, large examples | done | .github/workflows/nightly.yml |
| 152 | kernel-crates-high | Property tests on random forms | done | text, JSON and derivative of random nonlinear forms |
| 171 | kernel-crates-high | Constraint solve tests with hanging nodes | done | orders 1 and 2, exact solutions |
| 172 | kernel-crates-high | Fractional example against hand-computed element matrices | done | and the tangent of the Neo-Hookean solid at rest |
| 187 | kernel-crates-high | Whole runs agree with 1 and 16 threads | done | 8 examples, every dataset of results.h5 bit by bit |
| 192 | kernel-crates-low | Loom model test of budget accounting | done |  |
| 215 | kernel-crates-low | Hand-checked edges, faces and orientations in every built-in cell type | done |  |
| 226 | kernel-crates-low | Round trip pxf-1 to VTK and Gmsh for every order shipped | done |  |
| 175 | kernel-crates-high | `reduced_system` returns K_fc: the comment | done | comment corrected (D-123) |
| 116 | interfaces-and-services | macOS in the repository's own CI | deferred | user decision of 2026-12-23; docs/deferred.md |
| 264 | sdks-and-docs | Python wheels for macOS arm64 and x86_64 | deferred | with macOS in CI; docs/deferred.md |
| 244 | sdks-and-docs | C++ release archive per platform (headers, static libraries, CMake files) | deferred | with release packaging; docs/deferred.md |
| 59 | interfaces-and-services | mesh_transform output `parent` (required for refine and coarsen) | done | built in fix-up 5 with the adaptive loop, found without a row by this check |
| 60 | interfaces-and-services | mesh_transform output `constraints` (hanging nodes) | done | built in fix-up 5 for unknowns at the mesh nodes, found without a row by this check; the rest is in docs/deferred.md |
| 241 | sdks-and-docs | C++ library: load the pack meshes for unit tests | done | built in fix-up 5 (`fem/testing` fixtures), found without a row by this check |

## Items without an audit row

| Source | Item | Status | Notes |
|---|---|---|---|
| D-147 | `fem new` template for provider modules | done | Python and C++, answers `output.interpolate` |
| D-148 | Hook kinds `answer` and `event`, `plan.hook_ambiguous` | done | `kind` in the hook descriptor, `use` takes a list for events, `fem keys hooks` shows the kind; a test hook checks the order of the calls and that each gets the same input |
| Fix-up 5 | Polygons in the quadrature suite | done | polygon3, 5 and 6 against exact moments |
| Fix-up 6, item 1 | Hash-change report (D-105) | done | see above |
| Fix-up 6, item 7 | Completeness check | done | `cargo xtask check` compares docs/audit/rows.md with the tables of fix-ups 3 to 6 |
