# modules/

The reference modules, one folder each with its own `fem-module.toml`. Each
is a library behind the C ABI in `fem_module.h` (tier T2); what they share is
in `crates/fem-module-rt`. All are Apache-2.0.

| Module | Type | What it does |
|---|---|---|
| `fem.ref.box_mesher` | mesher | squares, rectangles, cubes and boxes; tri, quad, tet, hex; order 1 and 2 |
| `fem.ref.refine` | mesh_transform | uniform refinement with a parent map |
| `fem.ref.direct` | linalg | sparse LU and Cholesky (faer) |

`cargo xtask modules` builds them all and puts them in
`target/share/fem/modules`, where a `fem` binary built in `target/` finds
them.
