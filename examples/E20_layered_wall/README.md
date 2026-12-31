# E20: a wall of two materials

Steady heat flow through 0.2 m of brick (k = 0.8 W/(m K)) and 0.1 m of mineral
wool (k = 0.04 W/(m K)), with 293.15 K inside and 263.15 K outside. In SI
units: every value in the file has its unit, and the mesh is in metres.

The mesh `wall.msh` was made by Gmsh from `wall.geo` (`gmsh -2 -format msh41
wall.geo`). Its two physical surfaces, `brick` and `wool`, are what
`dx("brick")` and `dx("wool")` in the weak form name.

| File | What it runs |
|---|---|
| `problem.toml` | Linear elements on 14 quadrilaterals |

**Check.** The same heat goes through both layers, so the flux is ΔT divided by
the sum of thickness over conductivity: 30 K / (0.25 + 2.5) m² K/W = 10.9 W/m².
The temperature falls by 2.7 K in the brick and by 27.3 K in the wool, each
time along a straight line. Linear elements hold that exactly: the L2 error is
zero up to rounding, and the temperature between the layers is 290.42 K.

A module that mixes the two materials up, takes one of them everywhere, or
gives its numbers another unit does not pass.

**Source.** F. P. Incropera and D. P. DeWitt, *Fundamentals of Heat and Mass
Transfer*, Wiley, chapter 3, for the composite wall and its thermal
resistances. The solution is checked by substitution.
