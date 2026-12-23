# E3: Cook's membrane

A tapered plate with the corners (0, 0), (48, 44), (48, 60) and (0, 44),
clamped at the left edge and loaded by a uniform shear traction at the right
edge. Bending, shear and distorted cells act together, so elements that lock
give a tip displacement that is far too small.

The mesh `cook.msh` was made by Gmsh from `cook.geo` (`gmsh -2 -format msh41
cook.geo`). It has 701 triangles and is finer at the upper left corner, where
the stress is singular.

| File | What it runs |
|---|---|
| `problem.toml` | Plane stress, E = 1, ν = 1/3, total load 1, P2 displacements |
| `nearly_incompressible.toml` | Plane strain, E = 240.565, ν = 0.4999, traction 6.25, displacement P2 and pressure P1 |

**Check.** The vertical displacement at one point of the loaded edge is within
1 % of a published value. Compressible: 23.91 at the middle (48, 52); this
mesh gives 23.97 and a four times finer one 23.97. Nearly incompressible:
8.075 at the top corner (48, 60); this mesh gives 8.04 and the finer one 8.07,
so there is no locking.

**Source.** The problem is from R. D. Cook, *Improved two-dimensional finite
element*, Journal of the Structural Division 100 (1974). The value 23.91 is
quoted with that reference in J. Appl. Comput. Mech. 6(SI) (2020) 1335–1347,
section 3.1
(https://jacm.scu.ac.ir/article_15705_3292c5c2ca71351a9406a9614e147ad3.pdf).
The value 8.075 and its parameters are from *Vanquishing volumetric locking in
quadratic NURBS-based discretizations of nearly-incompressible linear
elasticity: CAS elements*, section 5.1 (https://arxiv.org/abs/2311.02259).

A second paper has the same problem: T. Elguedj, Y. Bazilevs, V. M. Calo,
T. J. R. Hughes, *B-bar and F-bar projection methods for nearly incompressible
linear and nonlinear elasticity and plasticity using higher-order NURBS
elements*, section 3.5.1
(https://www.ices.utexas.edu/media/reports/2007/0726.pdf). It confirms the
setup (plane strain, E = 240.565, ν = 0.4999, a load of 100 along the 16 long
edge, which is the traction 6.25) and that the value belongs to the top right
corner. It gives its converged value only as a curve, at about 8. We found no
second paper that prints the number, so 8.075 rests on one source. The 1 %
tolerance stays: it covers the 0.4 % that this mesh is below its own finer
one, and an element that locks misses it by far.
