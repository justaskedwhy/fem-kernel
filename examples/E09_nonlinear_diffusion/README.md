# E9: nonlinear diffusion

−div((1 + u²) ∇u) = f with u = 0 on the boundary and the load made so that u =
sin(πx) sin(πy). The problem file gives only the weak form; the kernel derives
the Jacobian for Newton's method.

| File | What it runs |
|---|---|
| `problem.toml` | Q2 on quadrilaterals |
| `p1.toml` | P1 on triangles |

**Check.** The rates of E1 within 0.1, and at most 6 Newton iterations on
every mesh.

**Source.** The rates are those of the linear problem, S. C. Brenner and L. R.
Scott, *The Mathematical Theory of Finite Element Methods*, 3rd ed., Springer,
2008, chapter 5. The exact solution is manufactured.
