# E18: flux, Robin and free sides

Diffusion with a different condition on every side. `problem.toml` solves −Δu =
f on the rectangle (0, 2) × (0, 1), without units:

| Side | Condition | In the file |
|---|---|---|
| left | u = cos(y) (Dirichlet) | `[[bc]]` |
| right | ∂u/∂n = g (Neumann) | `+ g*v*ds("right")` on the right of `=` |
| top | ∂u/∂n + αu = r (Robin) | `+ alpha*u*v*ds("top")` on the left of `=`, `+ r*v*ds("top")` on the right |
| bottom | ∂u/∂n = 0 | nothing |

`wall.toml` has the same two terms in SI units: heat flows into a wall with q =
120 W/m² and leaves it to the air with h = 10 W/(m² K).
[Equations](../../docs/book/src/problem/equations.md#conditions-on-the-boundary)
says where the signs come from.

| File | What it runs |
|---|---|
| `problem.toml` | Q1 on four meshes, nondimensional |
| `wall.toml` | One mesh, in metres, watts and kelvin |

**Check.** `problem.toml`: the error falls with order 2 in the L2 norm and
order 1 in the gradient, within 0.1. `wall.toml`: 335 K on the hot side and 305
K on the cool one, to nine digits, because linear elements hold the solution
exactly.

**Source.** u = cos(x) cos(y) + x is a manufactured solution. The wall is one
layer in series with a surface resistance: T = T_air + q/h + q (L − x)/k.
