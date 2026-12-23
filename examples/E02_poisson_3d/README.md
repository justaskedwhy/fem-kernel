# E2: Poisson on the unit cube

E1 in three dimensions: −Δu = f, u = 0 on the boundary, with the load made so
that u = sin(πx) sin(πy) sin(πz).

| File | What it runs |
|---|---|
| `problem.toml` | Q2 on hexahedra, conjugate gradients with algebraic multigrid |
| `p2_tet.toml` | P2 on tetrahedra |

**Check.** On three meshes, each split from the one before, the error falls
with order 3 in the L2 norm and order 2 in the gradient, within 0.1.

**Source.** The a priori estimates of S. C. Brenner and L. R. Scott, *The
Mathematical Theory of Finite Element Methods*, 3rd ed., Springer, 2008,
chapter 5. The exact solution is manufactured.
