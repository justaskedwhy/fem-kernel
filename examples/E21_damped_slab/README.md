# E21: a damped oscillation

A concrete slab of 500 kg/m² lies on ground that pushes back with 20 MN/m³ and
damps with 10 kN s/m³, 5 % of the critical damping. Let go 2 mm above its rest,
it swings as a whole: u'' + 20 u' + 200² u = 0 at every point, with time in
seconds.

| File | What it runs |
|---|---|
| `problem.toml` | Newmark with average acceleration, β = 1/4 and γ = 1/2 |
| `central_difference.toml` | Central differences with a lumped mass matrix, explicit |

**Check.** u = 2 mm · e^(−10 t) (cos ωt + 10/ω sin ωt) with ω² = 200² − 10². The
displacement is the same everywhere, so the mesh makes no error, and the L2
error at t = 50 ms falls with order 2 in the time step.

A time integrator that leaves out the damping matrix, or takes the velocity
for it at the wrong time, loses its order here. So does a module that takes
seconds for milliseconds.

**Source.** A. K. Chopra, *Dynamics of Structures*, Pearson, chapter 2, for free
vibration with viscous damping. The solution is checked by substitution.
