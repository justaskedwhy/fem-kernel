# Values and units

Wherever a problem file takes a value, it can be

```toml
[coefficients]
a = 2.5                                              # a number without a unit
k = "45 W*m^-1*K^-1"                                 # a number and its unit
E = { value = 200e9, units = "Pa" }                  # the same, longer
g = ["0 N/m^3", "-76.5e3 N/m^3"]                     # a vector, one value per component
K = [[2.0, 0.5], [0.5, 1.0]]                         # a matrix, a list of rows
q = { expr = "1e5*exp(-x*x - y*y)", units = "W*m^-3" }  # an expression
w = { expr = ["-y", "x"] }                           # one per component
c = { file = "data.h5", dataset = "c", units = "1" } # numbers from an HDF5 file
```

A file of your own has one row for every node of the mesh, or one for every cell, in the order of the mesh. The number of
rows tells which; `location = "node"` or `location = "cell"` says it, and is needed when the mesh has as many nodes as
cells. The log of the run says what was assumed.

The file can also be the `results.h5` of an earlier run on the same mesh, with `dataset = "objects/u_000004"`. That has a value for
every dof, in an order that only the kernel knows, and says so itself. In a file of your own such values are read as those of
nodes when there are as many, which gives a wrong field: write `location = "dof"` if you copied them from a `results.h5`.

## Expressions

An expression in quotes under `expr` may use the point (`x`, `y`, `z`, or `x[0]`, `x[1]`,
`x[2]`), the time `t`, `pi`, the signs `+ - * / ^` and the functions `exp`, `log`, `sqrt`,
`sin`, `cos`, `atan2(y, x)`, `abs`, `min`, `max`, `pow` and `ifelse(c, a, b)`, which is `a`
where `c > 0` and `b` elsewhere. Coordinates and time count in the units of the mesh and the run, and the
result has the unit in `units`.

## Units

Every number has a unit. When the file is loaded, each value is brought into the units of the
problem, once and exactly; nothing is converted while the run goes. So `"210 GPa"` next to a
length of `"50 mm"` is fine, and both may stand beside `"1 m"`. The units of the problem are
those of SI, unless you choose a set:

```toml
[units]
system = { length = "mm", stress = "MPa" }
```

What is left out is that of SI, here the second and the kelvin. A `stress` or a `force` says what
the unit of mass is, here the tonne, or give `mass` itself. All results, reports and files of the run are in the units of the
problem, and so are the plain numbers in an expression: with the set above, `x` is in millimetres
and `t` in seconds. A mesh file may be in another unit of length than the problem, and is
scaled once too; `unit = "mm"` in `[geometry]` says which one `fem.ref.gmsh` reads.

`fem run` prints the value of a probe with its unit. The name of a set may be written in capitals too:
`system = "SI"` is `"si"`.

A zero needs its unit as well, `"0 K"` or `"0 m"`: without one it is a number, and `fem check` says so. There is
no `degC` and no `degF`, because their zero is elsewhere and the kernel only multiplies: write
temperatures in kelvin, 20 °C as `"293.15 K"`. A difference of temperatures is the same in both.

A quantity in `[geometry]` or in the params of a module, such as `radius = "3 cm"`, reaches the
module in the units of the problem as well.

A value of the wrong kind is an error: a length where a time belongs. The weak form is checked too, which finds
wrong formulas, not only wrong numbers. Here the density is missing in the first term:

```text
error[form.units]: 1:17: this term is in kg*m*s^-3 but the first term is in m^4*s^-3
  cp*dt(T)*v*dx + k*inner(grad(T), grad(v))*dx = flux*v*ds("right")
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
```

A unit is made of names, `*`, `/` and whole powers: `J*kg^-1*K^-1`, `N/m^2`. SI prefixes
work (`kPa`, `mm`). Give your own names in

```toml
[units]
aliases = { ksi = "1000 lbf/in^2" }
```

For problems without units, say

```toml
[units]
system = "nondimensional"
```

and every plain number, the coordinates and the time are dimensionless. `check = "warn"` or
`"off"` turns the errors into warnings, or off.
