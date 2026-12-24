# E15: adaptive refinement on an L-shaped domain

Δu = 0 on (−1, 1)² without its lower right quarter, with the boundary values
of u = r^(2/3) sin(2θ/3), where θ is the angle from one side of the inner
corner. The gradient grows without bound at that corner.

`[adapt]` solves, asks `fem.ref.zz` for the error of every cell, has
`fem.ref.refine` split the worst ones, moves the solution to the new mesh and
goes on. A cell next to a finer one keeps its size: the nodes in the middle of
its sides are hanging nodes, which the kernel ties to the ends of the side.

| File | What it runs |
|---|---|
| `problem.toml` | Q1 on quadrilaterals, 17 meshes |
| `p1_tri.toml` | P1 on triangles, 17 meshes |
| `p2_quad.toml` | Q2 on quadrilaterals, 20 meshes |
| `uniform.toml` | Q1 with every cell split, for comparison |

**Check.** With h = N^(−1/2) for N cells, the H1 error falls with h for Q1 and
P1 and with h² for Q2, as if the solution were smooth, within 0.1. With equal
cells it falls with h^(2/3), whatever the element. The first meshes are left
out of the fit (`skip`): there the corner alone decides the error.

**Source.** The solution is the standard one for a corner of 270 degrees, in
W. F. Mitchell, "A collection of 2D elliptic problems for testing adaptive
grid refinement algorithms", *Applied Mathematics and Computation* 220 (2013),
350–364. The estimator is from O. C. Zienkiewicz and J. Z. Zhu,
"A simple error estimator and adaptive procedure for practical engineering
analysis", *International Journal for Numerical Methods in Engineering* 24
(1987), 337–357. The two small meshes were written by hand in the format of
Gmsh.
