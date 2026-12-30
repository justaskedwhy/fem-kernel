# example.quadratic

An element beyond P1 in Python: Lagrange functions of order 1 and 2 on triangles (3 and 6 dofs)
and quadrilaterals (4 and 9 dofs).

| What it shows | Where in `quadratic/__init__.py` |
| --- | --- |
| The corners and edges of the reference cells in the kernel's numbering | `CORNERS`, `EDGES` |
| Basis functions from the points of the dofs, with no formulas by hand | `coefficients` |
| An own order of the dofs, translated for the kernel by `to_pxf1` | `describe` |
| Refusing cells and orders that the element does not have | `check` |

On a triangle, corners first and then the middles of the edges is the order of the kernel. On a
quadrilateral the kernel counts row by row, so the module says which number each of its dofs has
there. Leave `to_pxf1` out and the kernel refuses the element, because a corner has its point in
another place.

`problem.toml` (quadrilaterals) and `triangles.toml` solve Poisson's equation with order 2 and
check the rates: 3 for the error of the values and 2 for that of the gradient. Their numbers are
dimensionless.

With the kernel and the reference modules built as in `../scipy_direct/README.md`:

```sh
export FEM_BUILTIN_MODULES=$PWD/target/modules
target/release/fem run sdk/python/examples/quadratic/problem.toml \
    --dev --module-dir $PWD/sdk/python/examples
target/release/fem conform sdk/python/examples/quadratic
```

Its tests need no kernel:

```sh
cd sdk/python/examples/quadratic && pytest
```
