# E11: thermo-elasticity

Heat conduction and linear elasticity in one system: −ΔT = q and −div(σ(u) − β
T I) = f, with μ = 1, λ = 2 and β = 3. The loads are made so that T = sin(πx)
sin(πy) and both components of u are the same function.

| File | What it runs |
|---|---|
| `problem.toml` | Q2 for both fields |

**Check.** For the temperature and the displacement, the error falls with
order 3 in the L2 norm and order 2 in the gradient, within 0.1.

**Source.** The a priori estimates of S. C. Brenner and L. R. Scott, *The
Mathematical Theory of Finite Element Methods*, 3rd ed., Springer, 2008,
chapters 5 and 11. The exact solution is manufactured.
