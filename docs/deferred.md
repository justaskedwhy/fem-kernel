# What the kernel refuses to run

Every feature of the design that this kernel answers with an error, with the
decision that defines it and the release that brings it. `cargo xtask check`
compares the first column with the sources: an error message with the words
"not run by this kernel build" or "not supported yet" must have a row here,
and a row must have its message.

"fix-up 2" is the pull request "Fix-up 2: complete the pipeline"; it comes
before the first release.

| Message | Feature | Decision | Release |
|---|---|---|---|
| `{what} are not run by this kernel build` | `[[form_transform]]`, `[form_compiler]`, `[monolithic]`, `[[span]]`, `[[cell_type]]`, `[[constraint]]`, `[[service_provider]]` | D-028, D-030, D-014, D-042, D-022, D-029 | v1 (fix-up 2: A3 to A8) |
| `function_space modules are not run by this kernel build; leave it out to use the kernel default` | function_space modules | D-043, D-060 | v1 (fix-up 2: A1) |
| `bc modules are not run by this kernel build; give a value for the kernel's Dirichlet default` | bc modules | D-097 | v1 (fix-up 2: A2) |
| `bc entries without a value (Dirichlet) are not run by this kernel build` | conditions only a bc module can give | D-097 | v1 (fix-up 2: A2) |
| `aux and qp_state fields are not run by this kernel build` | `kind = "aux"` and `kind = "qp_state"` fields | D-041 | v1 (fix-up 2: A9) |
| `mixed spaces are not run by this kernel build: give each unknown its own [fields.<name>] table (the spaces of the fields may differ, e.g. degree 2 and 1 for Taylor-Hood)` | `space = { mixed = [...] }` | D-104 | v1 (fix-up 2: A10) |
| `order-weight coefficients (of = "{of}") are not run by this kernel build` | distributed order | D-031, D-033 | v1 (fix-up 2: A11) |
| `values from files ({file}) are not run by this kernel build` | coefficients and initial values from PXF or HDF5 files | D-036, D-104 | v1 (fix-up 2: A12) |
| `resuming a convergence study is not supported yet: a checkpoint holds one of its levels` | `--resume` with `[expect.convergence]` | D-102 | open: proposed v1.1 |
| `functionals (scalar output) are not supported yet by the reference evaluator` | scalar forms; no problem file asks for one, a caller of fem-form can | D-086 | open: proposed v1.1 |
| `serendipity cells are not supported yet; use quad9 or hex27` | quad8 and hex20 meshes | D-017 | open: proposed v1.1 |
