# E14: Poisson with discontinuous elements

The problem of E1 with the symmetric interior penalty method. The functions
jump between cells; the weak form has integrals over the inner facets (`dS`)
and sets the boundary value by the penalty as well.

| File | What it runs |
|---|---|
| `problem.toml` | P1 on triangles |
| `p2.toml` | P2 on triangles |

**Check.** The L2 error falls with order p + 1, within 0.1.

**Source.** D. N. Arnold, F. Brezzi, B. Cockburn and L. D. Marini, *Unified
analysis of discontinuous Galerkin methods for elliptic problems*, SIAM J.
Numer. Anal. 39 (2002) 1749–1779.
