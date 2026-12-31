# examples/

The standard examples, one folder each: problem files whose `[expect]` table
`fem run` checks after the run, and a README that says where the known answer
comes from. A run ends with exit code 0 when every check holds and 5 when one
does not. `cargo test -p fem-cli --test examples` runs them all, and
`fem test --examples <module folder>` runs them with a module of yours in its slot.

They use the reference modules in `modules/`. Build those once, next to the
`fem` binary:

```text
cargo build --release -p fem-cli
cargo xtask modules --release
target/release/fem run examples/E01_poisson/problem.toml
```

| Example | Problem |
|---|---|
| [E1](E01_poisson/README.md) | Poisson on the unit square |
| [E2](E02_poisson_3d/README.md) | Poisson on the unit cube |
| [E3](E03_cooks_membrane/README.md) | Cook's membrane, compressible and nearly incompressible |
| [E4](E04_stokes/README.md) | Stokes flow with Taylor–Hood elements |
| [E6](E06_heat/README.md) | Heat equation, backward Euler and BDF2 |
| [E7](E07_elastic_wave/README.md) | Elastic wave, Newmark and central differences |
| [E8](E08_advection_diffusion/README.md) | Advection-dominated flow, SUPG and upwind DG |
| [E9](E09_nonlinear_diffusion/README.md) | Nonlinear diffusion with Newton |
| [E10](E10_neo_hookean/README.md) | Neo-Hookean solid with load steps |
| [E11](E11_thermoelasticity/README.md) | Thermo-elasticity, two fields |
| [E13](E13_laplace_eigenvalues/README.md) | Eigenvalues of the Laplacian |
| [E14](E14_dg_poisson/README.md) | Poisson with interior penalty DG |
| [E15](E15_adaptive_l_shape/README.md) | Adaptive refinement on an L-shaped domain |
| [E16](E16_sphere/README.md) | Laplace–Beltrami on the unit sphere |
| [E18](E18_flux_and_robin/README.md) | Diffusion with flux, Robin and free sides, also in SI units |
| [E19](E19_vibrating_cantilever/README.md) | Vibrating steel cantilever in SI units, with damping |
| [E20](E20_layered_wall/README.md) | Heat through a wall of two materials, in SI units |
| [E21](E21_damped_slab/README.md) | Damped oscillation of a slab, in SI units |

The [user guide](../docs/book/src/examples/index.md) has a page on each.
E5, E12, E17 and the Maxwell part of E13 need modules that are not there yet.
