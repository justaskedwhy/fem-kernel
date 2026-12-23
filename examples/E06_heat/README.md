# E6: heat equation

∂u/∂t − Δu = 0 with u = 0 on the boundary and u = sin(πx) sin(πy) at t = 0, so
u = exp(−2π²t) sin(πx) sin(πy). Elements of degree 4 make the error in space
negligible.

The run writes a VTKHDF file every 0.025 (`fem view <run folder>` opens them
in ParaView) and records the value at the centre.

| File | What it runs |
|---|---|
| `problem.toml` | Backward Euler |
| `bdf2.toml` | BDF2 |

**Check.** With the time step halved three times, the L2 error at t = 0.1
falls with order 1 for backward Euler and order 2 for BDF2, within 0.1.

**Source.** E. Hairer, S. P. Nørsett and G. Wanner, *Solving Ordinary
Differential Equations I*, 2nd ed., Springer, 1993, chapter III, for the
orders of the BDF methods. The exact solution is separation of variables.
