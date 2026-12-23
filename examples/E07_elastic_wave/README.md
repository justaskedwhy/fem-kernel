# E7: elastic standing wave

ρ ∂²u/∂t² = div σ(u) with ρ = λ = μ = 1 on the unit square. The walls let the
solid slide but not leave: the normal displacement is 0 and the tangential
traction is free. The divergence-free field u = cos(√2 π t) (sin(πx) cos(πy),
−cos(πx) sin(πy)) solves it.

| File | What it runs |
|---|---|
| `problem.toml` | Newmark with average acceleration, β = 1/4 and γ = 1/2 |
| `central_difference.toml` | Central differences with a lumped mass matrix, explicit |

**Check.** Newmark: the L2 error at t = 0.5 falls with order 2 in the time
step, and the energy changes by less than 1e-6 of its value. Central
differences: the L2 error at t = 0.5 is below 1e-3, with a step below the
stability limit.

**Source.** T. J. R. Hughes, *The Finite Element Method*, Dover, 2000, chapter
9, for the order, the energy and the stability of the Newmark family. The
exact solution is a shear mode of the square, checked by substitution.
