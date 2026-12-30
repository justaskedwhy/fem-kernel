# E19: a vibrating cantilever

A steel beam, 1 m long and 5 cm high, clamped at the left. A traction at the
tip pushes it down for 12 ms, as half a sine with a peak of 0.1 MPa, and then
it swings with a little damping. Everything has units (SI). It is the example
to copy for a solid that moves:

| Part | In the file |
|---|---|
| inertia ρ ∂²u/∂t² | `rho*dot(dt2(u), v)*dx` |
| damping c ρ ∂u/∂t, with c in 1/s | `c*rho*dot(dt(u), v)*dx`; leave it out for none |
| clamp | `[[bc]]` with `value = ["0 m", "0 m"]` |
| a traction that changes in time | a coefficient with `t` in its `expr`, times `v` over `ds("right")` |
| the start | `[initial.u]` with `value` in m and `rate`, the velocity, in m/s |
| the tip over time | `fem.ref.probe`; the numbers are in `report.json` |

| File | What it runs |
|---|---|
| `problem.toml` | Q2, 40 × 2 cells, average-acceleration Newmark with 300 steps |

**Check.** The displacement of the tip at t = 60 ms, two and a half periods
after the start, is within 2 % of −0.6817 mm. A wrong frequency, a wrong
damping or a wrong sign of the load all change it.

**Source.** Euler–Bernoulli beam theory: the first five modes of a clamped-free
beam, with the frequencies ω = β² √(EI/(ρA L⁴)), cos β cosh β = −1, and each
mode as a damped oscillator under the load (R. W. Clough and J. Penzien,
*Dynamics of Structures*, 2nd ed., McGraw-Hill, 1993, chapters 18 and 19). The
theory leaves out shear, which makes a beam this slender about 0.2 % slower.
