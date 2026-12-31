# Checking the answer

`[expect]` says what the answer should be. `fem run` checks it at the end and stops with
exit code 5 when something is off, so an example is also a test.

## Single values

```toml
[expect]
"max.T" = { value = "500 K", rtol = 1e-2 }
"probe.T[0]" = { value = "412.3 K", rtol = 1e-3, at = "600 s" }
```

| Quantity | |
|---|---|
| `max.<field>`, `min.<field>` | largest and smallest value of a scalar field, such as `max.T` |
| `max.<field>[k]`, `min.<field>[k]` | the same for one component of a vector field: `max.u[0]` is the largest u_x |
| `max.abs.<field>` | largest size: the length of a vector, or the absolute value of a scalar |
| `error.l2.<field>`, `error.grad.<field>` | how far the solution, or its gradient, is from `[expect.exact]` |
| `<module>.<scalar>` | what a postprocessor returns, such as `probe.u[0]` |
| `newton.iterations` | the most that any solve took |
| `energy.drift` | how much the energy changes over a run, relative to its start |
| `eigen.value[k]`, `error.eigen` | an eigenvalue, and the largest relative error of those in `[expect.exact]` |

`energy.drift` is for problems without a load and without damping, such as a free vibration: only there
does the energy stay the same. It needs a start that has some energy; one at rest is refused. After `--resume` it
is still measured from the very start.

`max` and `min` look at the points where the field has its unknowns, which are the mesh nodes and, with
quadratic elements, points in between. A peak between them is missed. For an element whose unknowns are
not values at points, they look at the points of a quadrature rule instead.

With one field its name can be left out: `max`, `max[1]`, `max.abs`. A value passes when it is within `rtol` times the
expected one, or within `atol`.

Both `value` and `atol` have the unit of the quantity, and another kind of unit is an error in
the plan. `max.T` is in the unit of `T`. An error is an integral over the mesh, so its unit is that of the
field times a power of length: in 2D `error.l2.T` is in `K*m`, and `error.grad.T` in `K`.

In a study such as those below, single values are those of the finest mesh, or of the smallest step. The result says so:
`level 4 of 4, the finest mesh`.

## Rates

An error alone says little; how fast it falls says that the method works. This runs the
problem on four meshes, each twice as fine as the last:

```toml
[expect.exact]
u = { expr = "sin(pi*x)*sin(pi*y)" }

[expect.convergence]
quantity = "error.l2"
vary = "mesh.refine"        # or "time.dt0", which halves the time step
levels = 4
rate = { value = 2.0, tol = 0.1 }

[expect.convergence.gradient]
quantity = "error.grad"
rate = { value = 1.0, tol = 0.1 }
```

`mesh.refine` splits every cell along its own sides, which does not improve a curved boundary: where the
errors stop falling on a round shape, see [Curved boundaries](overview.md#curved-boundaries).

The meshes of [`[adapt]`](overview.md#a-finer-mesh-where-it-matters) can be measured too, with
`vary = "adapt"`. A step there does not halve the cells, so the size of a cell is taken from
their number: `h = N^(-1/dim)`. `skip = 5` leaves the first five meshes out of the rate, which
are often too coarse to show it. [E15](../examples/E15_adaptive_l_shape.md) does this.

A layer that no mesh resolves, or a corner where the solution is known to be rough, hides how
well the rest converges. `where` leaves it out: the errors count only the points where it is
positive.

```toml
[expect]
where = { expr = "0.75 - x" }
```

[E8](../examples/E08_advection_diffusion.md) measures its orders next to a layer this way. On a
surface or a wire in space, the error of the gradient is that along the cells, as in
[E16](../examples/E16_sphere.md).

To find an exact solution, choose one and compute the load from it (the method of
manufactured solutions). The [standard examples](../examples/index.md) do this.
