# What the kernel refuses to run

Every feature of the design that this kernel answers with an error, with the
decision that defines it and the release that brings it. `cargo xtask check`
compares the first column with the sources: a message with the error code
`plan.not_supported` must have a row here, and a row must have its message.

"fix-up 2" is the pull request "Fix-up 2: complete the pipeline"; it comes
before the first release.

| Message | Feature | Decision | Release |
|---|---|---|---|
| `[[constraint]] tables of kind {kind} are not supported yet: a bc module can give such rows` | `kind = "multipoint"` and `kind = "linear"`; proposed keys: `terms = [{ field, at = [x, y], component, factor }]` and `value` | D-022 | v1.1 (D-134) |
| `rational (NURBS) weights of a function_space module are not supported yet` | NURBS weights in SpaceParts: basis, derivatives and geometry become rational | D-083 | v1.1 (D-134) |
| `resuming a convergence study is not supported yet: a checkpoint holds one of its levels` | `--resume` with `[expect.convergence]` | D-102 | v1.1 (D-133) |
| `functionals (scalar output) are not supported yet by the reference evaluator` | scalar forms; no problem file asks for one, a caller of fem-form can | D-086 | v1.1 (D-133) |
| `serendipity cells are not supported yet; use quad9 or hex27` | quad8 and hex20 meshes | D-017 | v1.1 (D-133) |
| `{family} elements with vector values or the {map} map are not supported yet by the assembly` | element modules for H(div) and H(curl): Piola maps in the assembly, signs of shared dofs | D-024, D-043 | v1.1 (D-135) |
| `{} assembles the global system itself (capability assembles_global), which is not supported yet: formulation/1 has no operation for it` | formulations that assemble the global system themselves; the interface needs an operation for it, proposed in the pull request of fix-up 3 | D-136 | v1.0, after the interface is decided |
| `the operator {name} acts on time (class = "time" in its manifest), which is not supported yet: no service gives it earlier states` | module operators on time, such as another fractional derivative; proposed in the pull request of fix-up 3 | D-032, D-136 | v1.0, after the interface is decided |
| `matrix-free solves are not supported yet: the kernel always sends the matrix` | an `Operator` instead of the matrix for modules with `accepts_operator` | D-089 | v1.1 (D-135) |

Also for v1.1 (D-135), a clean-up without a message: fem-exec still reads some tables
of the problem document itself (`bc`, `constraint`, `eigen`, `geometry`, `initial`,
`output`, `time`, `units`); the plan should hand them over.
