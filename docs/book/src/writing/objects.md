# What a module receives

An operation gets objects: a `Mesh`, a `DofMap`, a `CellBatch`. Each is a set of named arrays and
a small table called `meta`. This page says what is in them, in which order the numbers stand, and
in which unit. [Module types](../types/index.md) says which operation gets which.

In Python an array is read by its name, `mesh["points"]`, or as an attribute, `mesh.points`, and
`mesh.meta` is a dict. In C++ each has a function, such as `mesh.points()`, and `mesh.meta()`
is JSON. Inputs are read-only and valid during the call; copy what you keep.

> **Unknowns are not numbered like mesh nodes.** The kernel numbers the unknowns in an order of its
> own, which keeps the matrix narrow, also with linear elements, where there are as many as nodes.
> `solution.values[i]` is **not** the value at `mesh.points[i]`. Nothing fails when you mix the two up;
> the numbers are just wrong. Go through the `DofMap`, or use the points in `node_coords`.

Everything is in the units of the problem: metres in an SI problem, millimetres with
`system = { length = "mm", ... }`. `mesh.units["points"]` has the unit as text. In a problem without
units it is `"1"`.

## Mesh

<!-- gen: arrays Mesh -->

| Array | Numbers | Shape | |
|---|---|---|---|
| `points` | `f64` | `(N, 3)` | The nodes. Always three columns; in 2D the last is 0 |
| `blocks/*/connectivity` (optional) | `i32` | `(C*, k*)` | The nodes of each cell of the block |
| `blocks/*/offsets` (optional) | `i64` | `(C*+1)` | Polytopal cells: where the vertices of each cell begin |
| `blocks/*/vertices` (optional) | `i32` | `(V*)` | Polytopal cells: the vertices of cell c are vertices[offsets[c]..offsets[c+1]] |
| `blocks/*/cell_faces` (optional) | `i64` | `(C*+1)` | Polyhedra: cell c owns face rows cell_faces[c]..cell_faces[c+1] of face_offsets |
| `blocks/*/face_offsets` (optional) | `i64` | `(G*+1)` | Polyhedra: one row per face, CSR into faces |
| `blocks/*/faces` (optional) | `i32` | `(P*)` | Polyhedra: each face's points as a ring, counter-clockwise seen from outside the cell |
| `blocks/*/cell_tags` (optional) | `i32` | `(C*)` | The tag of each cell, 0 for none |
| `facets/*/connectivity` (optional) | `i32` | `(F*, kf*)` | The nodes of each tagged facet. Facets without a tag are not listed |
| `facets/*/tags` (optional) | `i32` | `(F*)` | The tag of each of them |
| `partition` (optional) | `i32` | `(Ctot)` | The part of the mesh each cell belongs to |

<!-- /gen -->

`N` is the number of nodes, `C*` that of the cells in the block and `k*` that of the nodes of one cell.
A block holds the cells of one type; a mesh of quadrilaterals and triangles has two. The nodes of a cell
come in the order pxf-1: for linear cells the vertices of the [reference cell](reference-cells.md), for
cells of higher order the table of [the element page](../types/element.md#the-order-of-the-dofs). A
quadrilateral is 0, 1, 3, 2 when you walk around it.

`meta`:

<!-- gen: meta Mesh -->

| Key | Value | Default | |
|---|---|---|---|
| `dim` (required) | whole number | | Topological dimension |
| `gdim` (required) | whole number | | Real coordinates per point; points are padded to 3 |
| `cell_blocks` (required) | list of `{ cell_type, order }` | | One entry per block of cells, in the order of blocks/0, blocks/1, ...: { cell_type = "quad", order = 1 }. order is that of the geometry |
| `facet_blocks` | list of `{ cell_type, order }` | | The same for the tagged facets in facets/0, facets/1, ... |
| `facet_tag_names` | table of text | | Names of the tags of facets whose number is also that of a tag of cells with another name, as physical groups of Gmsh are numbered. A facet tag that is not here has its name in tag_names. |
| `tag_names` | table of text | | Names of the tags of cells and facets, by their number. |
| `node_ordering` (required) | text | | The order of the nodes in a cell. A module always gets pxf-1 |
| `hanging_faces` | `true` or `false` | `false` | Cells of different size may meet at an edge or face, so that nodes hang on it |

<!-- /gen -->

In Python `mesh.blocks` and `mesh.facets` are lists with `cell_type`, `order`, `connectivity` and
`tags` of each block. This adds up the length of a tagged side, in the unit of the points:

```python
import numpy as np
from fem_sdk.testing import fixtures


def length(mesh, name):
    """The length of the side `name` of a 2D mesh with straight edges."""
    tag = next(int(t) for t, n in mesh.meta["tag_names"].items() if n == name)
    total = 0.0
    for block in mesh.facets:
        ends = mesh.points[block.connectivity[block.tags == tag]]  # (edges, 2, 3)
        total += np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1).sum()
    return total


assert np.isclose(length(fixtures.mesh("square_tri"), "left"), 1.0)
```

To make a mesh, in a mesher or for a test, there is `Mesh.build`. `points` has two or three columns,
the unit comes next, and then the blocks:

```python
from fem_sdk import pxf

# Two quadrilaterals side by side, 2 m by 1 m, the right one of another material.
two = pxf.Mesh.build(
    [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]],
    "m",
    [("quad", [[0, 1, 3, 4], [1, 2, 4, 5]])],
    cell_tags=[0, 7],  # 0 is no tag
    facet_tags=[("line", [[0, 3], [2, 5]], [1, 2])],
    tag_names={1: "left", 2: "right", 7: "steel"},
)
assert two.blocks[0].connectivity.shape == (2, 4)
assert length(two, "right") == 1.0
```

A problem file then has `on = "left"`, `ds("right")` and `dx("steel")`.

## DofMap

Which unknowns each cell has. A postprocessor gets it with `needs_space = true` in its
`[capabilities]`.

<!-- gen: arrays DofMap -->

| Array | Numbers | Shape | |
|---|---|---|---|
| `cell_nodes` (optional) | `i32` | `(C, L)` | The nodes of each cell, in the order of the element. The unknowns of node n are n * block_size + component |
| `offsets` (optional) | `i64` | `(C+1)` | In place of cell_nodes when the cells have different numbers of nodes: those of cell c are nodes[offsets[c]..offsets[c+1]] |
| `nodes` (optional) | `i32` | `(M)` | See offsets |
| `node_coords` (optional) | `f64` | `(N, 3)` | Where each node sits, one row per node whatever block_size is. Absent when the element has no points |

<!-- /gen -->

<!-- gen: meta DofMap -->

| Key | Value | |
|---|---|---|
| `num_nodes` (required) | whole number | How many nodes the field has. A node is a place that holds one unknown per component |
| `num_dofs` (required) | whole number | How many unknowns the field has, all components counted: num_nodes * block_size |
| `block_size` (required) | whole number | Unknowns at one node: the components of the field |

<!-- /gen -->

`C` is the number of cells, over all blocks, and `L` that of the nodes in one cell. `cell_nodes` counts
**nodes**, not unknowns. A node is where the unknowns of all components sit together. With quadratic
elements there are more of them than mesh nodes, on the edges too.

## Solution

<!-- gen: arrays Solution -->

| Array | Numbers | Shape | |
|---|---|---|---|
| `values` | `f64` | `(D, ...)` | The unknowns of one field, numbered as its DofMap says. Vector fields are interleaved: u_x and u_y of the first node, then of the second |

<!-- /gen -->

The values are in the unit of the field, `solution.units["values"]`. With the `DofMap` they become a table
with one row for each node:

```python
def largest(solution, space):
    """The largest displacement and where it is."""
    n = space.meta["block_size"]
    u = solution.values.reshape(-1, n)  # (nodes, components)
    x = space.node_coords  # (nodes, 3)
    size = np.linalg.norm(u, axis=1)
    i = size.argmax()
    return size[i], x[i]


def corners(solution, space, cell):
    """The values in one cell, in the order of the element."""
    n = space.meta["block_size"]
    return solution.values.reshape(-1, n)[space.cell_nodes[cell]]


# One linear cell. The kernel numbered the nodes from right to left.
space = pxf.DofMap(
    {
        "cell_nodes": [[1, 0, 3, 2]],
        "node_coords": [[1.0, 0, 0], [0, 0, 0], [1, 1, 0], [0, 1, 0]],
    },
    {"num_nodes": 4, "num_dofs": 8, "block_size": 2},
    "m",
)
u = pxf.Solution({"values": [0.3, 0.4, 0, 0, 0.1, 0, 0, 0]}, {"time": 0.0, "step": 0}, "m")

size, where = largest(u, space)
assert np.isclose(size, 0.5) and where.tolist() == [1, 0, 0]
assert corners(u, space, 0).tolist() == [[0, 0], [0.3, 0.4], [0, 0], [0.1, 0]]
```

## CellBatch

What a formulation gets: some cells at once, with everything at their quadrature points.
`local_facets` gets a `FacetBatch`, with the same arrays and `normal`, the outer normal.

<!-- gen: arrays CellBatch -->

| Array | Numbers | Shape | |
|---|---|---|---|
| `cells` | `i32` | `(C)` | The numbers of the cells |
| `weights` | `f64` | `(Q)` | Quadrature weights on the reference cell |
| `x` | `f64` | `(C, Q, gdim)` | The quadrature points |
| `detj` | `f64` | `(C, Q)` | Volume of the real cell per volume of the reference cell. weights * detj is dx |
| `jinv` | `f64` | `(C, Q, dim, gdim)` | Derivatives of the reference coordinates by the real ones |
| `basis/*/values` (optional) | `f64` | `(Q, L*)` | The scalar basis functions of a field |
| `basis/*/derivs` (optional) | `f64` | `(Q, L*, dim)` | Their derivatives on the reference cell. Times jinv they are gradients |
| `coefficients/*/values` (optional) | `f64` | `(C, Q, ...)` | An unknown at the state that is asked for, or a coefficient. No last axis for a scalar |
| `coefficients/*/grads` (optional) | `f64` | `(C, Q, ...)` | du_i/dx_j as (cells, points, i, j), without i for a scalar |
| `j` (optional) | `f64` | `(C, Q, gdim, dim)` | Derivatives of the real coordinates by the reference ones |
| `qp_state/*` (optional) | `f64` | `(C, Q, ...)` | The state of the material at the last accepted solution, by the names in [[storage]] |

<!-- /gen -->

`C` is the number of cells in the batch, `Q` that of the quadrature points in a cell, `L*` that of the
basis functions of the field and `dim` that of the axes. With units, `x` is a length, `detj` a
length to the power `dim`, `jinv` one over a length and `weights` a plain number.

`block.meta`:

<!-- gen: meta CellBatch -->

| Key | Value | |
|---|---|---|
| `cell_block` (required) | whole number | The number of the block of the mesh |
| `cell_type` | text | Such as tri |
| `dim` (required) | whole number | Dimension of the cells |
| `gdim` (required) | whole number | Dimension of the space they lie in |
| `time` | number | The time t of the solution and the coefficients in the block |
| `dt` | number | The time from the last accepted solution, whose values qp_state has, to this one: the size of the step, or its part up to a stage. Where time is still that of the accepted solution, the size the integrator was given. Absent in a problem without [time] |
| `step` | whole number | The number of the step, from 0; a step that is tried again keeps it. Absent in a problem without [time] |
| `arguments` | list of `{ block_size, field, role }` | The test field, and for a matrix the trial field: { field = "u", role = "test", block_size = 2 }. block_size is the number of components |
| `coefficients` | list of text | The names under coefficients/, without the unknowns |
| `term` | `"dt2"`, `"dt"`, `"linear"`, `"rest"` | Which term of the equation the kernel wants |
| `out` | `"matrix"`, `"vector"`, `"qp_state"` | What the kernel wants of it; matrix and vector when absent. qp_state: once for each accepted solution, the new values of the fields the module declares in [[storage]] |

<!-- /gen -->

`time`, `dt` and `step` are what a material needs that depends on the rate. `dt` counts from the last
accepted solution, the one whose state is in `qp_state/`. In a problem without `[time]`, and in the
conformance tests, `dt` and `step` are missing: use `block.meta.get("dt", 0.0)`.

### Vectors in a formulation

The basis functions are scalar, also for a displacement. The rows and columns of an element matrix go
node by node, with all components of one node together:

```text
u_x of node 0, u_y of node 0, u_x of node 1, u_y of node 1, ...
```

so an element with `L` functions and 2 components has matrices of `2 L` by `2 L`, and basis function
`i` with component `a` is row `2 i + a`. `coefficients/u/grads` is du_i/dx_j, component before
direction. The stiffness of linear elasticity, as an example:

```python
def stiffness(b, mu, lam):
    w = b.weights * b.detj  # (cells, points): dx
    # The gradients of the basis functions: (cells, points, functions, directions).
    g = np.einsum("qir,cqrg->cqig", b["basis/u/derivs"], b.jinv)
    n = g.shape[-1]
    # 2 mu eps(u) : eps(v) + lam div(u) div(v), rows (i, a) and columns (j, b).
    k = mu * np.einsum("cq,cqik,cqjk,ab->ciajb", w, g, g, np.eye(n), optimize=True)
    k += mu * np.einsum("cq,cqib,cqja->ciajb", w, g, g, optimize=True)
    k += lam * np.einsum("cq,cqia,cqjb->ciajb", w, g, g, optimize=True)
    return k.reshape(len(w), n * g.shape[2], -1)  # (cells, 2 L, 2 L)


b = fixtures.cell_batch("square_tri", order=2, block_size=2)
k = stiffness(b, mu=1.0, lam=1.0)
assert k.shape == (18, 12, 12)
# Moving the whole cell to the right costs nothing.
assert np.allclose(k @ np.tile([1.0, 0.0], 6), 0)
```

[`standard_solid`](https://github.com/justaskedwhy/fem-kernel/tree/main/sdk/python/examples/standard_solid)
is a complete module for a material with memory.

## ElementSpec

What an element module returns from `describe`.

<!-- gen: meta ElementSpec -->

| Key | Value | Default | |
|---|---|---|---|
| `family` (required) | text | | A name, such as Lagrange |
| `order` (required) | whole number | | Polynomials up to this order are in the element; the order that was asked for |
| `highest_degree` | whole number | | The degree of the highest polynomial in the element, when it is above order: 3 for linear functions with a cubic bubble. The kernel chooses the quadrature by it; without it, by order |
| `cell_type` (required) | text | | line, tri, quad, tet, hex, wedge, pyramid |
| `value_shape` (required) | list of whole number | | [] for a scalar element, [2] for one whose functions are vectors in 2D |
| `dofs_per_entity` (required) | `{ cell, edge, face, vertex }` | | How many dofs sit on each vertex, each edge, each face and inside: { vertex = 1, edge = 1, face = 0, cell = 0 }. In 2D the inside is cell, and face is 0. On a wedge or a pyramid face may be { tri = 0, quad = 1 } |
| `continuity` (required) | `"H1"`, `"Hcurl"`, `"Hdiv"`, `"L2"` | | What neighbours share. H1: the values. L2: nothing |
| `mapping` | `"identity"`, `"covariant_piola"`, `"contravariant_piola"`, `"double_covariant_piola"`, `"double_contravariant_piola"` | `"identity"` | How the functions go from the reference cell to the real one. identity: the values stay |

<!-- /gen -->

<!-- gen: arrays ElementSpec -->

| Array | Numbers | Shape | |
|---|---|---|---|
| `ref_dof_points` (optional) | `f64` | `(L, dim)` | The point of each dof on the reference cell, for an element whose dofs are values at points |
| `to_pxf1` (optional) | `i32` | `(L)` | For an element whose own order of the dofs is not pxf-1: entry i is the number in pxf-1 of the element's dof i. ref_dof_points, the tables and evaluate stay in the element's own order; the kernel puts them in pxf-1, which is all that others see. Without it the element's order is pxf-1. |
| `face_perms` (optional) | `i32` | `(F, 8, K)` | For elements in 3D with K > 1 dofs per face; without it their order follows from ref_dof_points. Of face f seen with orientation code c, the face's own dof (0 to K - 1, counted in the order of pxf-1) that is the j-th one in the canonical orientation. A code is 2 r + s: r is the place of the lowest global vertex walking around the face, s is 1 when the next vertex is higher than the previous one. Triangles have codes 0 to 5. |

<!-- /gen -->

[Element](../types/element.md) says what the order of the dofs is, and what it means that an element is
nodal.

## TimeSystem

What a time integrator gets in `init`. It has no arrays, only `meta`:

<!-- gen: meta TimeSystem -->

| Key | Value | |
|---|---|---|
| `atoms` (required) | list of `{ form, matrix, order }` | Point orders, highest first; order 0 is the linear stiffness |
| `densities` (required) | list of `{ form, matrix, range, term, weight }` | Order ranges with a weight |
| `force` | `{ form, nonlinear }` | F(t, u), which core.assemble.force gives: sources, nonlinear terms and terms with t; absent when there are none |
| `classical` (required) | `true` or `false` | Only M, C and K: M u'' + C u' + K u = F(t, u) |
| `max_order` (required) | number | The highest time derivative in the equation |
| `initial` | whole number | How many state vectors there are: u, u', ... up to ceil(max_order) - 1 |
| `field_split` | list of `{ block_size, degree, field, size, start, units }` | The fields of the state vector |
| `cell_types` | list of text | The kinds of cell in the mesh, such as tri or quad |
| `constraints` | `{ constrained, time_varying }` | How many unknowns have a prescribed value, and whether these values change in time |

<!-- /gen -->

The matrices are made by [services](../reference/services.md), which take their names. For a vibrating
solid with damping, whose load depends on `t`, `meta` has:

```python
meta = {
    "atoms": [
        {"order": 2, "matrix": "M"},
        {"order": 1, "matrix": "C"},
        {"order": 0, "matrix": "K"},
    ],
    "classical": True,
    "max_order": 2,
    "initial": 2,  # the state is u and u'
    "force": {"nonlinear": False},
    "field_split": [{"field": "u", "start": 0, "size": 810, "block_size": 2, "units": "m"}],
    "constraints": {"constrained": 10, "time_varying": False},
}
assert "C" in [a["matrix"] for a in meta["atoms"]]  # there is damping
```

The state has the unknowns of all fields one after the other. `field_split` says where each begins;
inside, they are numbered as in the `DofMap` of the field. What goes into M, C, K and F is on
[the page of the time integrator](../types/time_integrator.md#what-m-c-k-and-f-contain).

## The others

The schemas of all objects are in
[`schemas/pxf`](https://github.com/justaskedwhy/fem-kernel/tree/main/schemas/pxf). To see what your
module really gets, print it: what a module prints is in the [log of the run](../reference/run-folder.md).

```python
for name, a in b.arrays.items():
    print(name, a.shape, a.dtype, b.units.get(name))
print(b.meta)
```
