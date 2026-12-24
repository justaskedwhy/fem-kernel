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

A file has one row for every mesh node, cell or dof. It can be the `results.h5` of an
earlier run, with `dataset = "objects/u_000004"`.

## Expressions

An expression in quotes under `expr` may use the point (`x`, `y`, `z`, or `x[0]`, `x[1]`,
`x[2]`), the time `t`, `pi`, the signs `+ - * / ^` and the functions `exp`, `log`, `sqrt`,
`sin`, `cos`, `atan2(y, x)`, `abs`, `min`, `max`, `pow` and `ifelse(c, a, b)`, which is `a`
where `c > 0` and `b` elsewhere. Coordinates and time count in the units of the mesh and the run, and the
result has the unit in `units`.

## Units

Every number has a unit. The kernel compares units and never converts a value, except for the
[times](time.md#time-steps): adding
`"1 mm"` to `"1 m"` is an error, not 1.001 m. This finds wrong formulas, not only wrong
numbers, since the weak form is checked too. Here the density is missing in the first term:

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
