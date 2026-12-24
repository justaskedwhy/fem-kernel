#!/usr/bin/env python3
"""Writes the meshes `fem conform` tests fem.ref.gmsh with.

    python3 tools/fixtures/gmsh_cases.py modules/gmsh/conformance

plate.msh: a plate of 2 by 1 of second order triangles and quads, tagged.
cube.msh:  the unit cube of second order tetrahedra.
"""

import sys
from itertools import permutations
from pathlib import Path

# Corner pairs of the edges in Gmsh's order of the mid-side nodes.
EDGES = {
    8: [(0, 1)],
    9: [(0, 1), (1, 2), (2, 0)],
    10: [(0, 1), (1, 2), (2, 3), (3, 0)],
    11: [(0, 1), (1, 2), (2, 0), (3, 0), (2, 3), (1, 3)],
}
DIMS = {8: 1, 9: 2, 10: 2, 11: 3}


class Mesh:
    def __init__(self):
        self.nodes, self.cells = {}, []

    def node(self, x):
        return self.nodes.setdefault(tuple(x), len(self.nodes) + 1)

    def cell(self, kind, tag, corners):
        def mean(points):
            return tuple(sum(c) / len(points) for c in zip(*points))

        points = list(corners)
        points += [mean((corners[a], corners[b])) for a, b in EDGES[kind]]
        if kind == 10:
            points.append(mean(corners))
        self.cells.append((kind, tag, [self.node(p) for p in points]))

    def write(self, path, names):
        """MSH 4.1; every name is one entity with one physical group."""
        entities = [[e for e in names if e[0] == dim] for dim in range(4)]
        out = ["$MeshFormat", "4.1 0 8", "$EndMeshFormat", "$PhysicalNames", str(len(names))]
        out += [f'{dim} {tag} "{name}"' for dim, tag, name in names]
        out += ["$EndPhysicalNames", "$Entities", " ".join(str(len(e)) for e in entities)]
        out += [f"{tag} 0 0 0 2 1 1 1 {tag} 0" for e in entities for _, tag, _ in e]
        dim, tag, _ = max(names)
        n = len(self.nodes)
        out += ["$EndEntities", "$Nodes", f"1 {n} 1 {n}", f"{dim} {tag} 0 {n}"]
        out += [str(i) for i in self.nodes.values()]
        out += [f"{x:g} {y:g} {z:g}" for x, y, z in self.nodes]
        blocks = {}
        for kind, tag, nodes in self.cells:
            blocks.setdefault((kind, tag), []).append(nodes)
        n = len(self.cells)
        out += ["$EndNodes", "$Elements", f"{len(blocks)} {n} 1 {n}"]
        i = 0
        for (kind, tag), cells in blocks.items():
            out.append(f"{DIMS[kind]} {tag} {kind} {len(cells)}")
            for nodes in cells:
                i += 1
                out.append(f"{i} {' '.join(map(str, nodes))}")
        path.write_text("\n".join([*out, "$EndElements", ""]))


def plate(path):
    m, h = Mesh(), 0.5
    for j in range(2):
        for i in range(4):
            a, b = (i * h, j * h, 0.0), ((i + 1) * h, j * h, 0.0)
            c, d = ((i + 1) * h, (j + 1) * h, 0.0), (i * h, (j + 1) * h, 0.0)
            if i < 2:
                m.cell(10, 1, [a, b, c, d])
            else:
                m.cell(9, 1, [a, b, c])
                m.cell(9, 1, [a, c, d])
    for j in range(2):
        m.cell(8, 2, [(0.0, (j + 1) * h, 0.0), (0.0, j * h, 0.0)])
        m.cell(8, 3, [(2.0, j * h, 0.0), (2.0, (j + 1) * h, 0.0)])
    m.write(path, [(1, 2, "left"), (1, 3, "right"), (2, 1, "plate")])


def cube(path):
    m = Mesh()
    for i, j, k in [(i, j, k) for k in range(2) for j in range(2) for i in range(2)]:
        # The six tetrahedra around the diagonal of the small cube.
        for order in permutations(range(3)):
            at, corners = [i / 2, j / 2, k / 2], []
            corners.append(tuple(at))
            for axis in order:
                at[axis] += 0.5
                corners.append(tuple(at))
            if order in [(0, 2, 1), (1, 0, 2), (2, 1, 0)]:
                corners[1], corners[2] = corners[2], corners[1]
            m.cell(11, 1, corners)
    m.write(path, [(3, 1, "cube")])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    plate(folder / "plate.msh")
    cube(folder / "cube.msh")
