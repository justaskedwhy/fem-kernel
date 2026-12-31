# modules/

The reference modules, one folder each with its own `fem-module.toml`. Each
is a library behind the C ABI in `fem_module.h` (tier T2); what they share is
in `crates/fem-module-rt`. All are Apache-2.0.

| Module | Type | What it does |
|---|---|---|
| `fem.ref.box_mesher` | mesher | squares, rectangles, cubes and boxes; tri, quad, tet, hex; order 1 and 2 |
| `fem.ref.gmsh` | mesher | reads Gmsh files (.msh 4.1, text or binary); physical groups become tags |
| `fem.ref.refine` | mesh_transform | splits every cell, or those with the largest errors; gives a parent map |
| `fem.ref.gauss` | quadrature | the kernel's default Gauss rules as a module |
| `fem.ref.lagrange_dg` | element | discontinuous Lagrange elements of order 0 to 4 |
| `fem.ref.direct` | linalg | sparse LU and Cholesky (faer) |
| `fem.ref.cg_amg` | linalg | CG and GMRES with Jacobi, ILU(0) or algebraic multigrid |
| `fem.ref.eigen` | linalg | shift-invert Lanczos for K φ = λ M φ, symmetric |
| `fem.ref.bdf` | time_integrator | backward Euler and BDF2, fixed or adaptive steps; BDF2 unless asked |
| `fem.ref.newmark` | time_integrator | Newmark, and explicit central differences with a lumped mass |
| `fem.ref.probe` | postprocessor | field values at points |
| `fem.ref.zz` | postprocessor | an error estimate per cell, of the gradient or the strain, for `[adapt]` |
| `fem.ref.interp` | provider | the solution between two steps, for `off_grid = "interpolate"` (hook `output.interpolate`) |
| `fem.ref.vtkhdf` | writer | VTKHDF files for ParaView, linked to results.h5 |

The parameters of a module and their defaults are in its `fem-module.toml`.
Continuous Lagrange elements and the default function space are part of the
kernel (`fem-space`).

`cargo xtask modules` builds them all and puts them in
`target/share/fem/modules`, where a `fem` binary built in `target/` finds
them.
