# Using Gmsh

[Gmsh](https://gmsh.info) makes meshes of any shape. The module `fem.ref.gmsh` reads its files. This page
meshes a quarter of a steel plate with a hole that has a strip of aluminium at its side, and pulls at it.

## The geometry

`plate.geo`, in millimetres:

<!-- gen: file docs/book/code/plate.geo -->

```text
// A quarter of a steel plate with a hole, and an aluminium strip on its right. In mm.
SetFactory("OpenCASCADE");
Rectangle(1) = {0, 0, 0, 100, 100};
Disk(2) = {0, 0, 0, 20};
BooleanDifference{ Surface{1}; Delete; }{ Surface{2}; Delete; }
Rectangle(3) = {100, 0, 0, 40, 100};
Coherence;  // one line of nodes where the two parts meet

Mesh.MeshSizeFromCurvature = 12;  // elements on a full circle
Mesh.MeshSizeMax = 20;
Mesh.ElementOrder = 2;            // curved edges at the hole
Mesh.MshFileVersion = 4.1;

// A group is a list of curves (sides) or of surfaces (materials). Box: xmin, ymin,
// zmin, xmax, ymax, zmax.
Physical Curve("left") = Curve In BoundingBox{-1, 10, -1, 1, 101, 1};
Physical Curve("bottom") = Curve In BoundingBox{10, -1, -1, 141, 1, 1};
Physical Curve("right") = Curve In BoundingBox{139, -1, -1, 141, 101, 1};
Physical Surface("steel") = Surface In BoundingBox{-1, -1, -1, 101, 101, 1};
Physical Surface("aluminium") = Surface In BoundingBox{99, -1, -1, 141, 101, 1};
```

<!-- /gen -->

The **physical groups** at the end are what a problem file can name. Give one to

- everything that is to be meshed: `Physical Surface` in 2D, `Physical Volume` in 3D. Once a model has a
  group, Gmsh saves only what is in one, so without this the file has no cells;
- every side that a condition or a load is on: `Physical Curve` in 2D, `Physical Surface` in 3D.

```text
gmsh -2 plate.geo                    # -3 for a solid; writes plate.msh
gmsh -2 -format msh41 plate.geo      # the same, when the .geo does not set the format
```

The formats 4.1 and 4.2 are read, as text or binary. Older ones, such as 2.2, are not.

## The problem file

<!-- gen: file docs/book/code/plate.toml -->

```toml
schema = "fem.problem/1.0"

[geometry]
files = ["plate.msh"]
unit = "mm"                   # of the numbers in the file

[mesher]
use = "fem.ref.gmsh@^1"

[fields.u]
space = { degree = 2, components = 2 }
units = "m"

# Plane stress: lambda = E nu/(1 - nu^2).
[coefficients]
mu_st = "80.8 GPa"            # steel, E = 210 GPa, nu = 0.3
lam_st = "69.2 GPa"
mu_al = "26.3 GPa"            # aluminium, E = 70 GPa, nu = 0.33
lam_al = "25.9 GPa"
g = ["100 MPa", "0 MPa"]      # the pull at the right side

[macros]
"stress(u, mu, lam)" = "2*mu*sym(grad(u)) + lam*div(u)*Identity(2)"

[equations]
weak_form = """
inner(stress(u, mu_st, lam_st), sym(grad(v)))*dx("steel")
  + inner(stress(u, mu_al, lam_al), sym(grad(v)))*dx("aluminium")
  = dot(g, v)*ds("right")
"""

# A quarter of the plate: nothing crosses the two planes of symmetry.
[[bc]]
field = "u"
on = "left"
value = "0 m"
params = { component = 0 }

[[bc]]
field = "u"
on = "bottom"
value = "0 m"
params = { component = 1 }

[linalg.default]
use = "fem.ref.direct@^1"

[[postprocessor]]
use = "fem.ref.probe@^1"
params = { points = [["140 mm", "0 mm"], ["0 mm", "20 mm"]] }
```

<!-- /gen -->

```sh
fem check plate.toml      # finds a wrong name of a group, too
fem run plate.toml
```

prints how far the right side moves and how the hole gets flatter, in metres:

```text
probe.u[0][0] = 1.074460e-4 m
probe.u[1][1] = -1.046495e-5 m
```

On a mesh four times finer in each direction the two are 1.075e-4 m and -1.045e-5 m.

## Units

`unit` says what the numbers in the file mean: `"mm"` here, and `"m"` when it is left out. The kernel scales
the mesh once to the unit of length of the problem. In a problem with
`system = "nondimensional"` leave `unit` out. A wrong `unit` is not found by any check, so look at a
length you know, such as with `fem view`.

## Materials

A group of cells goes into the brackets of `dx`, and each material gets its own term, as above.
`dx("steel", "aluminium")` is over both, and `dx` over everything. A group without a name is
used by its number: `dx(4)`, `ds(3)`, `on = 1`.

A cell that is in no term has no stiffness, and the matrix is singular. Check that the terms cover all
groups of cells.

## Rules for groups

| Rule | What happens otherwise |
|---|---|
| A curve or surface is in **one** group only | only the first group counts, with a warning that names both. For a load on all sides write `ds("left", "right")` instead of a second group for the whole boundary |
| Parts that touch share their nodes (`Coherence;`, or `BooleanFragments`) | they are not connected, and the matrix is singular. The mesher warns when points lie on each other |
| `ds` and `[[bc]]` name sides on the boundary | a line inside the domain is an error. Integrate over it with [`dS`](equations.md#parts-of-the-domain-and-materials) |
| The outline of a surface goes round counterclockwise | its cells are inverted: `mesh.inverted_cell`. Turn the `Curve Loop` round |
| Points have no groups here, and neither have curves in a mesh of volumes | a `Physical Point` is skipped, and `fem check` says so when a problem names it |

## Which cells are read

| Gmsh | Here | Order |
|---|---|---|
| line, triangle, quadrangle, tetrahedron, hexahedron, prism, pyramid | `line`, `tri`, `quad`, `tet`, `hex`, `wedge`, `pyramid` | 1 to 8 |
| 8-node quadrangle, 20-node hexahedron and other incomplete elements (`Mesh.SecondOrderIncomplete = 1`) | not read: set it to 0 | |

A file may mix them. For quadrilaterals add `Mesh.RecombineAll = 1;` to the `.geo` file.

## Order of the mesh and degree of the field

They are two choices. `Mesh.ElementOrder` is how well the cells follow a curved side. `degree` in
`[fields.u] space` is how well the solution is approximated. Any pair works.

- Straight sides: order 1 is exact, whatever the degree.
- Curved sides with `degree = 2` or more: take `Mesh.ElementOrder = 2`, or the error of the
  polygon in place of the circle decides, and the solution does not get the order you expect.

[E3](../examples/E03_cooks_membrane.md) and [E16](../examples/E16_sphere.md) also run on Gmsh meshes, E16
on a curved surface in space.
