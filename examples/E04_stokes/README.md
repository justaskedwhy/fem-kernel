# E4: Stokes flow

−Δu + ∇p = f and div u = 0, with u = π (sin(πx) cos(πy), −cos(πx) sin(πy)) and
p = 20 cos(πx) sin(πy). The velocity is given on three sides. The traction
∂u/∂n − p n is given on the right side, which also fixes the level of the
pressure.

| File | What it runs |
|---|---|
| `problem.toml` | Taylor–Hood: P2 velocity, P1 pressure |

**Check.** The L2 error falls with order 3 for the velocity and order 2 for
the pressure, within 0.1. The pressure is scaled by 20 because with a small
one its error is ruled by the velocity on coarse meshes and falls faster than
order 2.

**Source.** D. Boffi, F. Brezzi and M. Fortin, *Mixed Finite Element Methods
and Applications*, Springer, 2013, chapter 8, for the Taylor–Hood element. The
exact solution is manufactured.
