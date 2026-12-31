# E10: Neo-Hookean solid

Finite-strain elasticity with P = μ (F − F⁻ᵀ) + λ ln(J) F⁻ᵀ, F = I + ∇u and J
= det F, for μ = 1 and λ = 2. The body force is made so that u = t (0.1, 0.05)
sin(πx) sin(πy), with strains of up to about 30 %. The load grows with t in
four steps up to t = 1, and Newton's method starts each step from the last
one.

| File | What it runs |
|---|---|
| `problem.toml` | Q2 on quadrilaterals |

**Check.** At t = 1 the error falls with order 3 in the L2 norm and order 2 in
the gradient, within 0.1. Newton's method needs at most 6 iterations in a load
step (the exact tangent takes 4): with a tangent that is a little wrong, the
answer is still right and only this number shows it.

**Source.** J. Bonet and R. D. Wood, *Nonlinear Continuum Mechanics for Finite
Element Analysis*, 2nd ed., Cambridge University Press, 2008, for the
material. The exact solution is manufactured; the force uses div(J F⁻ᵀ) = 0.
