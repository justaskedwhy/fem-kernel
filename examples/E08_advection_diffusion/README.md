# E8: advection-dominated flow

−ε Δu + b·∇u = f with ε = 1e-4 and b = (1, 0), a Péclet number of 1e4. With f
= 1 and u = 0 at the left and right sides the solution is x with a layer of
width ε at the right side, much thinner than a cell. Plain Galerkin oscillates
over the whole domain there.

| File | What it runs |
|---|---|
| `problem.toml` | The layer with SUPG, Q1 |
| `dg.toml` | The layer with upwind discontinuous Galerkin, P1 |
| `supg_rate.toml` | SUPG for the smooth solution sin(πx) sin(πy) |
| `dg_rate.toml` | Upwind DG for the same smooth solution |

**Check.** With the layer, the solution stays between −0.01 and 1.01, so the
overshoot is below 1 %. For the smooth solution the error falls with order 2
in the L2 norm and order 1 in the gradient, within 0.1.

**Source.** A. N. Brooks and T. J. R. Hughes, *Streamline
upwind/Petrov–Galerkin formulations for convection dominated flows*, Comput.
Methods Appl. Mech. Eng. 32 (1982) 199–259; D. A. Di Pietro and A. Ern,
*Mathematical Aspects of Discontinuous Galerkin Methods*, Springer, 2012. The
proven L2 order of both is p + 1/2; on uniform meshes such as these p + 1 is
seen.
