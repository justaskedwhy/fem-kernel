# E16: the Laplace–Beltrami operator on the unit sphere

−Δu + u = f on the surface of the unit sphere, where Δ takes the derivatives
along the surface. The cells are triangles in space: they have two directions
and three coordinates.

| File | What it runs |
|---|---|
| `problem.toml` | P1 on flat triangles |
| `p2.toml` | P2 on curved triangles, with six points of each on the sphere |

The mesh files have the 20 triangles of an icosahedron. `fem.ref.refine` splits
them, and its param `sphere` moves the new points out to the sphere; without
it the meshes would become finer icosahedra. The term u is there because Δ
alone leaves a constant open on a closed surface.

**Check.** The solution is u = z + xy. The L2 error falls with order p + 1 and
the error of the gradient along the surface with order p, within 0.1, on four
meshes. The error of the geometry is in these numbers: the cells only come
close to the sphere, with order 2 when flat and 3 when curved.

**Source.** G. Dziuk and C. M. Elliott, *Finite element methods for surface
PDEs*, Acta Numerica 22 (2013) 289–396, for the method and the orders. z and xy
are spherical harmonics of degree 1 and 2, whose Laplacians are −2z and −6xy.
