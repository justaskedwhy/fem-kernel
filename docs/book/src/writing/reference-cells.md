# Reference cells

Every cell of a mesh is the image of a reference cell. This page has the numbers of its vertices, edges
and faces. You need them to write an element, a quadrature rule or a mesher. The coordinates have no
unit.

## Vertices

They count from 0, in this order. Edges have length 1 along the axes, so the measure of a cell is
1 for `line`, `quad` and `hex`, 1/2 for `tri` and `wedge`, 1/6 for `tet` and 1/3 for `pyramid`.

| Cell | Vertices 0, 1, 2, ... |
|---|---|
| `line` | (0), (1) |
| `tri` | (0, 0), (1, 0), (0, 1) |
| `quad` | (0, 0), (1, 0), (0, 1), (1, 1) |
| `tet` | (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1) |
| `hex` | (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1) |
| `wedge` | (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1) |
| `pyramid` | (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1) |

```text
                                              6-------7
2                2-------3                   /|      /|
|\               |       |                  4-------5 |
| \              |       |                  | 2-----|-3
|  \             |       |                  |/      |/
0---1            0-------1                  0-------1
 tri               quad                        hex
```

In the first two, x goes to the right and y up. In the last one x goes to the right, y to the back and z up.

A `quad` goes row by row and not around the cell. Many programs, Gmsh and VTK among them, go around: their
quadrilateral 0, 1, 2, 3 is 0, 1, 3, 2 here. A mesher can leave its nodes in the order of Gmsh or VTK and
say so with `node_ordering = "gmsh"` or `"vtk"` in its [capabilities](../types/mesher.md#capabilities).

## Edges

Edges are pairs of vertices, sorted. `13` is the edge from vertex 1 to vertex 3.

| Cell | Edges 0, 1, 2, ... |
|---|---|
| `tri` | 01, 02, 12 |
| `quad` | 01, 02, 13, 23 |
| `tet` | 01, 02, 03, 12, 13, 23 |
| `hex` | 01, 02, 04, 13, 15, 23, 26, 37, 45, 46, 57, 67 |
| `wedge` | 01, 02, 03, 12, 14, 25, 34, 35, 45 |
| `pyramid` | 01, 02, 04, 13, 14, 23, 24, 34 |

In the cell, an edge runs from its lower to its higher vertex, and the dofs on it count in that direction.

## Faces

Faces are sorted too. A face with four vertices is written row by row like the `quad`: `0145` is the
quadrilateral whose sides are 01, 04, 15 and 45.

| Cell | Faces 0, 1, 2, ... |
|---|---|
| `tet` | 012, 013, 023, 123 |
| `hex` | 0123, 0145, 0246, 1357, 2367, 4567 |
| `wedge` | 012, 0134, 0235, 1245, 345 |
| `pyramid` | 0123, 014, 024, 134, 234 |

## Where two cells meet

Two cells may see their common edge from opposite ends. The mesh has one direction for it: from the
vertex with the lower number in the mesh to that with the higher number. In a cell that sees it the other
way round, the kernel takes the dofs of the edge **in reverse**. It changes **no sign**.

- With one dof on an edge, as in order 2, there is nothing to do.
- With more, the dofs of an edge must be symmetric: seen from the other end, dof 0 is the last one. Values
  at points such as 1/3 and 2/3 are. The coefficients of a hierarchical basis are not, because its odd
  functions change their sign, and such an element does not fit together across cells.

Faces in 3D can also be turned. The kernel works out the new order from `ref_dof_points`. An element
without them that has more than one dof on a face gives `face_perms` in its
[spec](objects.md#elementspec), with one row for each code `2 r + s`: `r` is the place of the lowest vertex
of the mesh when you walk around the face, and `s` is 1 when the vertex after it is higher than the
one before it.

`fem conform` checks both: `conform.element.003` and `conform.element.007` put cells together in every way.

## From vertices, edges, faces, inside to the order of the kernel

The kernel counts the dofs of `line`, `quad` and `hex` along the grid, x fastest: see
[the order of the dofs](../types/element.md#the-order-of-the-dofs). An element that counts entity by entity,
in the order of the tables above, gives this `to_pxf1`:

| Cell | Order | `to_pxf1` |
|---|---|---|
| `line` | `2` | 0, 2, 1 |
| `line` | `3` | 0, 3, 1, 2 |
| `quad` | `2` | 0, 2, 6, 8, 1, 3, 5, 7, 4 |
| `quad` | `3` | 0, 3, 12, 15, 1, 2, 4, 8, 7, 11, 13, 14, 5, 6, 9, 10 |
| `hex` | `2` | 0, 2, 6, 8, 18, 20, 24, 26, 1, 3, 9, 5, 11, 7, 15, 17, 19, 21, 23, 25, 4, 10, 12, 14, 16, 22, 13 |

`tri` and `tet` need none: there the order of the kernel is vertices, edges, faces, inside.

You need not copy the table, because the numbers follow from the points of the dofs. For order 2 on a
`quad`:

```python
import numpy as np

VERTICES = np.array([(0, 0), (1, 0), (0, 1), (1, 1)], float)
EDGES = [(0, 1), (0, 2), (1, 3), (2, 3)]

p = 2
points = np.array([*VERTICES, *[(VERTICES[a] + VERTICES[b]) / 2 for a, b in EDGES], (0.5, 0.5)])
to_pxf1 = np.rint(p * points @ [1, p + 1]).astype(np.int32)
assert to_pxf1.tolist() == [0, 2, 6, 8, 1, 3, 5, 7, 4]
```

The example
[`quadratic`](https://github.com/justaskedwhy/fem-kernel/tree/main/sdk/python/examples/quadratic) is a
whole element that does this. An element with the wrong order is refused, because the dof of a corner
then has its point somewhere else.
