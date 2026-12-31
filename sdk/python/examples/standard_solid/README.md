# example.standard_solid

A material with memory in Python: a viscoelastic solid in plane strain (the standard linear
solid, a spring with a spring and a damper beside it). It is a `formulation` module, so it stands
in the problem file in place of the weak form.

```text
sigma = lambda tr(eps) I + 2 mu eps + 2 mu1 (eps - ev),      ev' = (eps - ev) / tau
```

The viscous strain `ev` is what the material remembers.

| What it shows | Where |
| --- | --- |
| Declaring what to remember, at every quadrature point | `[[storage]]` in `fem-module.toml` |
| Reading the values of the last accepted solution | `b["qp_state/ev"]` in `standard_solid/__init__.py` |
| The size of the step | `b.meta["dt"]` |
| Returning the new values, once the solution is accepted | `out == "qp_state"` |
| The exact derivative of the stress for Newton's method | `out == "matrix"` |
| A start value other than 0 | `[initial.ev]` in `prestrained.toml` |
| Comparing with a weak form | `[[conformance.cases]]` and `conformance/problem.toml` |

`problem.toml` stretches a square by 1 percent, holds it, and compares the displacement with the
exact solution for smaller and smaller steps. The rate must be 1, that of backward Euler.
Every number is dimensionless; in a problem with units, `lambda`, `mu` and `mu1` are stresses and
`tau` is a time.

With the kernel and the reference modules built as in `../scipy_direct/README.md`:

```sh
export FEM_BUILTIN_MODULES=$PWD/target/modules
target/release/fem run sdk/python/examples/standard_solid/problem.toml \
    --dev --module-dir $PWD/sdk/python/examples
target/release/fem conform sdk/python/examples/standard_solid
```

The conformance tests call the module with a step of 0.1. `dt_name = "step"` in the case gives
that step a name, so that the weak form and the new `ev` can be written with it. `problem.toml`,
`prestrained.toml` and the module's own tests, which need no kernel, check many steps:

```sh
cd sdk/python/examples/standard_solid && pytest
```
