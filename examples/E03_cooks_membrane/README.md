# E3: Cook's membrane

A tapered plate with the corners (0, 0), (48, 44), (48, 60) and (0, 44),
clamped at the left edge and loaded by a uniform shear traction at the right
edge. Bending, shear and distorted cells act together, so elements that lock
give a tip displacement that is far too small.

The mesh `cook.msh` was made by Gmsh from `cook.geo` (`gmsh -2 -format msh41
cook.geo`). It has 701 triangles and is finer at the upper left corner, where
the stress is singular. `cook_coarse.msh` is the same with cells three times as
large, 100 triangles (`-setnumber Mesh.MeshSizeFactor 3`).

| File | What it runs |
|---|---|
| `problem.toml` | Plane stress, E = 1, ν = 1/3, total load 1, P2 displacements |
| `nearly_incompressible.toml` | Plane strain, E = 240.565, ν = 0.4999, traction 6.25, displacement P2 and pressure P1 |
| `nearly_incompressible_coarse.toml` | The same on the coarse mesh |

**Check.** The vertical displacement at one point of the loaded edge is within
1 % of a published value. Compressible: 23.91 at the middle (48, 52); this
mesh gives 23.97 and a four times finer one 23.97. Nearly incompressible:
8.075 at the top corner (48, 60); this mesh gives 8.04 and the finer one 8.07.

**What it says about locking.** Displacements alone, without a pressure field,
are too stiff when the material hardly changes its volume. P1 locks: it gives
6.15 on the finer of these two meshes. P2 suffers much less: 7.995 is within the
1 % too, so that check does not tell it from the mixed form. On the coarse mesh
the two are apart: the mixed form gives 7.97, 1.3 % below the published value,
and P2 alone 7.87, 2.6 % below. The coarse check allows 2 %.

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
corner. It gives its converged value only as a curve, at about 8.

The number has a second source with another Young's modulus: A. Chen and
N. Sukumar, *Stress-hybrid virtual element method on quadrilateral meshes for
compressible and nearly-incompressible linear elasticity*, section 5.4
(https://arxiv.org/abs/2304.04941), has the value 7.769 for E = 250 and
ν = 0.4999999 with the same traction, from K. Park, H. Chi and G. H. Paulino,
*B-bar virtual element method for nearly incompressible and compressible
materials*, Meccanica (2020). With a given load the displacement goes with
1/E, so that is 7.769 · 250/240.565 = 8.074 here, 0.02 % from 8.075. The 1 %
tolerance covers the 0.4 % that this mesh is below its own finer one.
