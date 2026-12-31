<!-- SUMMARY.md is made from docs/book/SUMMARY.in.md by `cargo xtask gen`. -->

# Summary

[Introduction](index.md)

# Using the kernel

- [Installing](start/install.md)
- [A first run](start/first-run.md)
- [Your first problem](start/first-problem.md)
- [Completion in your editor](start/editor.md)
- [Problem files](problem/overview.md)
  - [Values and units](problem/values.md)
  - [Equations](problem/equations.md)
  - [Time, eigenvalues and Newton](problem/time.md)
  - [Solids at large strain](problem/large-strain.md)
  - [Using Gmsh](problem/gmsh.md)
  - [Checking the answer](problem/expect.md)
  - [All keys](problem/reference.md)

# Writing a module

- [Five rungs](writing/ladder.md)
- [With Python](writing/python.md)
- [With C++](writing/cpp.md)
- [What a module receives](writing/objects.md)
- [Reference cells](writing/reference-cells.md)
- [Testing a module](writing/testing.md)
- [Publishing a module](writing/publishing.md)
- [The manifest](writing/manifest.md)
- [Module types](types/index.md)
  - [Mesher](types/mesher.md)
  - [Mesh transform](types/mesh_transform.md)
  - [Element](types/element.md)
  - [Quadrature](types/quadrature.md)
  - [Function space](types/function_space.md)
  - [Formulation](types/formulation.md)
  - [Form transform](types/form_transform.md)
  - [Form compiler](types/form_compiler.md)
  - [Boundary condition](types/bc.md)
  - [Linear algebra](types/linalg.md)
  - [Time integrator](types/time_integrator.md)
  - [Postprocessor](types/postprocessor.md)
  - [Writer](types/writer.md)
  - [Monolithic](types/monolithic.md)

# Standard examples

- [Standard examples](examples/index.md)
  - [E1: Poisson on the unit square](examples/E01_poisson.md)
  - [E2: Poisson on the unit cube](examples/E02_poisson_3d.md)
  - [E3: Cook's membrane](examples/E03_cooks_membrane.md)
  - [E4: Stokes flow](examples/E04_stokes.md)
  - [E6: heat equation](examples/E06_heat.md)
  - [E7: elastic standing wave](examples/E07_elastic_wave.md)
  - [E8: advection-dominated flow](examples/E08_advection_diffusion.md)
  - [E9: nonlinear diffusion](examples/E09_nonlinear_diffusion.md)
  - [E10: Neo-Hookean solid](examples/E10_neo_hookean.md)
  - [E11: thermo-elasticity](examples/E11_thermoelasticity.md)
  - [E13: eigenvalues of the Laplacian](examples/E13_laplace_eigenvalues.md)
  - [E14: Poisson with discontinuous elements](examples/E14_dg_poisson.md)
  - [E15: adaptive refinement on an L-shaped domain](examples/E15_adaptive_l_shape.md)
  - [E16: the Laplace–Beltrami operator on the unit sphere](examples/E16_sphere.md)
  - [E18: flux, Robin and free sides](examples/E18_flux_and_robin.md)
  - [E19: a vibrating cantilever](examples/E19_vibrating_cantilever.md)
  - [E20: a wall of two materials](examples/E20_layered_wall.md)
  - [E21: a damped oscillation](examples/E21_damped_slab.md)

# Reference

- [Commands and exit codes](reference/cli.md)
- [Settings](reference/settings.md)
- [The run folder](reference/run-folder.md)
- [Memory](reference/memory.md)
- [When a run fails](reference/diagnosis.md)
- [Hooks](reference/hooks.md)
- [Services](reference/services.md)
- [Error codes](reference/errors.md)
