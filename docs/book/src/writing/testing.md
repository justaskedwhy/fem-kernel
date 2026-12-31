# Testing a module

## fem conform

```sh
fem conform .                    # basic
fem conform . --level strict
```

runs the module with the real kernel, over its real tier. Ten tests are the same for every
module: does it answer, refuse what it does not know, give errors from the catalog, stop when
asked, give back its memory, give the same bytes twice, and find the known answer of the problem
in its case. The others depend on the type:
a quadrature rule must be exact up to its degree, a solver must find the known solutions, an
integrator must show the order it claims, also with a load and with boundary values that change in
time.

What a module does not claim is not tested: a test whose capability is not in the manifest is
skipped, and says why with `-v`.

| Option | |
|---|---|
| `--explain conform.linalg.005` | what a test does, and why it usually fails |
| `--only conform.linalg.005` | runs one test |
| `--keep` | saves the inputs and outputs of failed tests in `.fem/conformance/failures/` |
| `--perf` | measures the usual calls too |
| `--list` | every test |

The report is in `.fem/conformance/<id>@<version>.json`.

## A test that fails

```sh
fem conform . --only conform.linalg.005 --keep
```

keeps every call of the test, with its inputs and what came back. A test of your own can make
them again, without the kernel and with a debugger:

```python
from fem_sdk.testing import FakeKernel

for made in FakeKernel(".").replay(".fem/conformance/failures/conform.linalg.005"):
    print(made.name, made.error, made.kept_error)
```

`result` and `error` are what the module gives now, `kept` and `kept_error` what it gave then.
With C++ it is `fem::testing::replay(k, folder)`.

## What the manifest tells the tests

The tests need to know what to expect:

```toml
[conformance.tolerances]
"conform.mesher.007" = 1e-3        # curved cells

[[conformance.cases]]              # an integrator: its order with these params
params = { order = 2 }
order = 2
a_stable = true

[[conformance.cases]]              # a formulation: a problem with the same equation
params = { k = 2.0 }
problem = "conformance/problem.toml"

[conformance.not_for]              # standard examples it does not claim to solve
E04_stokes = "needs a matrix without zeros on the diagonal"
```

A test takes a looser tolerance only up to a limit of its own: 0.5 for an order of convergence, for
most others 100 times the usual one. `fem conform --explain` names the tests, and one that runs into
its limit says so. The last line, `modules.lock` and an attestation count them: "strict, 2 tolerances
loosened".

Every case is tested on its own. When its `problem` has an `[expect]`, the strict tests run it with the
module in its slot and check the answer. That works for every type; a problem that has no slot for
the module is refused. For a formulation module, the weak form in `problem` is what
its matrices and vectors are compared with, entry by entry. When the module computes one of the
common equations, `form = "laplace"` instead of a problem compares it on triangles, quadrilaterals,
tetrahedra and hexahedra; `mass`, `elasticity`, `advection`, `neo_hookean`, `fractional` and `load_in_time` are the
others. [The manifest](manifest.md) lists
all keys. A formulation with memory adds `qp_state` to its case, and `dt_name` when it uses the time step; [its page](../types/formulation.md#its-conformance-case) shows how.

Tests of your own can run with them: `extra` in [`[tests]`](manifest.md#tests) names programs that
`fem test --conformance` starts after the suite.

## While you write a module

```sh
fem run problem.toml --dev --module-dir ..
```

`--dev` runs modules that are not in `modules.lock` or have not passed any tests, and:

- starts a module again when its files change during the run. The next call goes to the new code; a
  solver is set up again first. `ctx.state` and the params are put back, and the kernel compares the
  operations, params and keys of the state of both. It is silent when all match, and names what it
  could not put back: a value that cannot be saved, or the state of a C++ module without
  [`checkpoint` and `restore`](python.md#checkpoints).
- writes every message to `protocol.jsonl` in the run folder: who sent it, the call it belongs to and
  its content. Of an array it has the type and shape, not the numbers.
- asks a cached service each time.

`[dev] enabled = true` in the problem file does the same. The results are marked as unverified.

Without `--dev`, a module that is not in `modules.lock` is refused. Install it with
`fem modules add <folder>`, which runs the basic tests and pins it. After a change to an installed
module, `fem conform <folder or id>` does the same for what is there now.

## The standard examples

```sh
fem test --examples .
```

puts the module into its slot in every [standard example](../examples/index.md) and runs it.
Each example knows its answer. An example is skipped when it has no such slot, or when the
module says that it cannot do this one: an element without quadratic order, an integrator for
first-order systems only. A module says so in its `[capabilities]`, or with the right error:
[`element.unsupported_degree`](../types/element.md#what-the-element-cannot-do) for an element or a quadrature rule,
[`plan.time_system`](../types/time_integrator.md#equations-that-the-scheme-does-not-fit) for an integrator. Look at the list once, so that nothing is skipped that you thought
was tested. No standard example has a `bc`, `formulation` or `monolithic` module: test those with a
problem of your own.

It is not a pass when nothing ran, or when E1 was skipped although it has a slot for the module.
The summary says why, and the exit code is 3. An example that a module cannot do for a good
reason belongs in `[conformance.not_for]`; then it is not missed.

A param that the example sets for its mesher, such as `cell = "tri"`, says which mesh the example
is about, so a mesher that does not know it fails there. When the manifest of a mesher or an element
names its `cell_types`, the examples with other cells are skipped, and the line says so. A solver or a time integrator has
params of its own: those of the one it replaces are left out, and the line says which.

The numbers of a postprocessor are compared where the example has a reference under the same
name: E3 knows what `probe.u[0][1]` is, so a module `mylab.my_probe` that returns `u[0][1]` must
return the same. In the other examples the line says that its numbers were not compared, and a
pass only means that the module ran.

## Why the kernel asks for it

`fem run` refuses a module that has not passed at least `basic` with exactly this content,
unless you say `--dev`. `fem modules add` runs these tests when it installs one. So whoever
gets results from a module knows that it passed, and which version it was.
