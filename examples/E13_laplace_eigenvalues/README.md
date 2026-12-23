# E13: eigenvalues of the Laplacian

−Δu = λ u on the unit square with u = 0 on the boundary. The eigenvalues are
π² (m² + n²) for m, n = 1, 2, …; the first ten are π² times 2, 5, 5, 8, 10,
10, 13, 13, 17, 17, so several are double.

The table `[eigen]` states K x = λ M x: `a` is the bilinear form of K, `b`
that of M, and `nev` the number of eigenvalues wanted. The module in the slot
`[linalg.eigen]` solves it. Every mode is an output, with its eigenvalue in
place of the time.

| File | What it runs |
|---|---|
| `problem.toml` | Q2 on quadrilaterals |
| `p1_tri.toml` | P1 on triangles |

**Check.** The error of the first ten eigenvalues falls with order 2p, within
0.1: 4 for Q2 and 2 for P1.

**Source.** D. Boffi, *Finite element approximation of eigenvalue problems*,
Acta Numerica 19 (2010) 1–120. The eigenvalues are separation of variables.
The Maxwell part of E13 needs Nédélec elements and is not here.
