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
| `constraints between mesh nodes are not supported yet for a field whose unknowns are elsewhere: the mesh transform can set hanging_faces instead` | the output `constraints` of a mesh transform for fields of another degree than the mesh, when the mesh does not mark its hanging faces | D-097 | v1.1 (proposed) |
| `rational (NURBS) weights of a function_space module are not supported yet` | NURBS weights in SpaceParts: basis, derivatives and geometry become rational | D-083 | v1.1 (D-134) |
| `resuming a convergence study or an adaptive run is not supported yet: a checkpoint holds one of its levels` | `--resume` with `[expect.convergence]` or `[adapt]` | D-102 | v1.1 (D-133) |
| `functionals (scalar output) are not supported yet by the reference evaluator` | scalar forms; no problem file asks for one, a caller of fem-form can | D-086 | v1.1 (D-133) |
| `serendipity cells are not supported yet; use quad9 or hex27` | quad8 and hex20 meshes | D-017 | v1.1 (D-133) |
| `fields on polyhedra, and on polygons with more than 32 sides, are not supported yet` | a basis on polyhedra needs the cell itself, which element/1 does not pass on: a new operation of element modules | D-021 | v1.1 (proposed) |
| `{family} elements with vector values or the {map} map are not supported yet by the assembly` | element modules for H(div) and H(curl): Piola maps in the assembly, signs of shared dofs | D-024, D-043 | v1.1 (D-135) |
| `matrix-free solves are not supported yet: the kernel always sends the matrix` | an `Operator` instead of the matrix for modules with `accepts_operator` | D-089 | v1.1 (D-135) |

Without a message, because nothing asks for them yet:

| Feature | Decision | Release |
|---|---|---|
| Splitting single cells with curved sides (geometry of order > 1) in `fem.ref.refine`, for `[adapt]`: the nodes of a curved hanging face must stay on the coarse one. The module refuses it; refining every cell works | D-078, D-144 | v1.1 |
| The manifest capability `dtypes`, for modules that compute in `f32` or on a GPU; every array of values is `f64` until then | D-007, D-139 | v2 |
| Checks on macOS in CI, and Python wheels for it | the user's decision of 2026-12-23 | before the first release |
| A C++ archive for each platform with headers, static libraries and CMake files; until then `cmake --install` from source | CP-07 | with the release packaging |
| Reading files and messages of the previous major version | D-070 | with the first schema 2.0, when there is something to read |

Also for v1.1 (D-135), a clean-up without a message: fem-exec still reads some tables
of the problem document itself (`bc`, `constraint`, `eigen`, `geometry`, `initial`,
`output`, `time`, `units`); the plan should hand them over.
