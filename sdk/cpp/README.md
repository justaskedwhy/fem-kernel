# The C++ SDK

Write modules for the FEM kernel in C++20. A module is a class with a few functions;
its inputs and outputs are views of the kernel's memory, so nothing is copied on the
way. The same class builds as a library that the kernel loads (tier T2) or as a
program that it starts (tier T1).

Compilers: GCC 10.4, Clang 14 or Apple Clang 15, and newer. CMake 3.24.

## Starting a module

```sh
fem new --lang cpp linalg mylab.my_solver
```

makes the folder `mylab.my_solver` with a manifest, a small working solver, a test and a
README. Any of the 14 module types can stand in the place of `linalg`, and
`provider` for a module that only answers [hooks](../../docs/book/src/reference/hooks.md).

## A complete module

Element matrices and residual vectors of `-div(k0 grad u)`:

```cpp
#include <fem/sdk.hpp>

struct Diffusion : fem::Formulation {
    double k0 = 1.0;

    void configure(fem::Ctx&, const fem::Params& p) override { k0 = p.get<double>("k0", 1.0); }

    // The kernel may call this from several threads at once, which is why it is const.
    void eval_cells(fem::Ctx&, const fem::CellBatch& b, fem::LocalOut& out) const override {
        const auto dphi = b.grad_basis();
        const auto wdet = b.weights_detj();
        if (!out.wants_matrices()) {  // the residual at the state u
            const auto du = b.grad_coefficient(b.test_field());
            auto R = out.vectors();
            for (std::size_t c = 0; c < b.ncells(); ++c)
                for (std::size_t q = 0; q < b.nqp(); ++q)
                    for (std::size_t i = 0; i < b.nbasis(); ++i)
                        for (std::size_t d = 0; d < b.gdim(); ++d)
                            R(c, i) += k0 * wdet(c, q) * dphi(c, q, i, d) * du(c, q, 0, d);
            return;
        }
        auto K = out.matrices();
        for (std::size_t c = 0; c < b.ncells(); ++c)
            for (std::size_t q = 0; q < b.nqp(); ++q)
                for (std::size_t i = 0; i < b.nbasis(); ++i)
                    for (std::size_t j = 0; j < b.nbasis(); ++j) {
                        double dot = 0.0;
                        for (std::size_t d = 0; d < b.gdim(); ++d) dot += dphi(c, q, i, d) * dphi(c, q, j, d);
                        K(c, i, j) += k0 * wdet(c, q) * dot;
                    }
    }
};

FEM_MODULE(Diffusion)
```

```cmake
cmake_minimum_required(VERSION 3.24)
project(diffusion LANGUAGES CXX)
find_package(FemSDK 1.0 REQUIRED)
fem_add_module(diffusion SOURCES src/diffusion.cpp TIER T2)

enable_testing()
fem_add_module_test(test_diffusion SOURCES test/test_diffusion.cpp MODULE diffusion)
fem_add_conformance_tests()
```

`fem-module.toml` next to it gives the module its id, version, params and the path of
the library. The whole folder is [`examples/diffusion`](examples/diffusion). For a new
one, run `fem new --lang cpp <type> <publisher>.<name>`.

## What a function gets

| | |
|---|---|
| `in.<port>()`, `in.<param>()` | the inputs, such as `in.matrix()`, `in.t()`. Read-only, and valid until the call ends; `Array::copy()` keeps one longer |
| `out.<port>()` | a vector port: zeroed kernel memory to fill in place |
| `out.<port>(object)` | any other port, and a vector you already have |
| `ctx.core().<object>.<verb>(...)` | the kernel's services, such as `ctx.core().linalg.solve(A, b)`. The manifest lists those the module uses in `[requires.services]` |
| `ctx.batch(...)` | several services in one round trip; see below |
| `ctx.alloc<double>({n, 3}, "K")` | memory shared with the kernel |
| `ctx.scratch<double>(n)` | working memory that is reused from call to call |
| `ctx.progress(0.5, "half way")`, `ctx.info(...)` | what the user sees |
| `ctx.check_cancel()` | in long loops of your own: ends the call when the user stopped the run or its time is over. Nothing else can stop a T2 module |

Arrays are `std::mdspan`-style views: `x(c, q, d)`.

Throw `fem::Error(code, message, details)` for what goes wrong. `fem::codes` has the
standard codes; a code of your own starts with your module's id and names its category.
Other exceptions are caught too, and reach the user as an unhandled exception.

## Services in a batch

Each call returns a `Pending`, which can be the argument of a later one:

```cpp
// u with the prescribed values of the new time
const fem::Vector x = ctx.core().constraints.apply(u, t + dt);
ctx.batch([&](fem::Batch& b) {
    auto core = b.core();
    auto A = core.assemble.combination({{1.0 / dt, "M"}, {1.0, "K"}});
    auto stiff = core.assemble.combination_action({{1.0 / dt, "M"}, {1.0, "K"}}, x);
    auto mass = core.assemble.combination_action({{1.0 / dt, "M"}}, u);
    auto rhs = core.vector.combine({{-1.0, stiff}, {1.0, mass}, {1.0, core.assemble.force(t + dt)}});
    auto d = core.linalg.solve(A, rhs);
    core.vector.combine({{1.0, x}, {1.0, d}}, out.u_new());
});
return fem::accept({.dt_taken = dt, .dt_next = in.dt()});
```

This is a step of backward Euler. It solves for the change `d = u_new - x`, which is zero where
values are prescribed: there the matrices have rows of the identity and the vectors zeros.

A `Pending` has a `value()` when the batch is over, which is also when `out.u_new()` is filled. A call of
`ctx.core()` itself inside the batch is an error: it would run before everything that waits. For a result that a later call of
the batch uses, ask for that with `b.keep(...)`.
[`examples/backward_euler`](examples/backward_euler) is a complete time integrator.

## Eigen and PETSc

`#include <fem/eigen.hpp>` for Eigen 3.4 or 5:

```cpp
auto A = fem::eigen::to_sparse(in.matrix());       // by columns, for the direct solvers
auto x = fem::eigen::map(out.solution());          // writes into the kernel's memory
x = lu.solve(fem::eigen::map(in.rhs()));
```

`fem::eigen::map(in.matrix())` is a row-major sparse matrix over the kernel's memory;
only its row starts are copied. `map(out.matrices(), c)` is the matrix of cell `c`.
[`examples/eigen_direct`](examples/eigen_direct) is a complete solver.

`#include <fem/petsc.hpp>` wraps the same memory as `Mat` and `Vec`, with a PETSc of
real, double scalars, 3.17 or newer.

## Tests without the kernel

`FakeKernel` loads the built module as the kernel does, checks every message against
the kernel's schemas and has small versions of the services:

```cpp
#include <fem/testing.hpp>
using namespace fem::testing;

FEM_TEST(agrees_with_the_weak_form) {
    FakeKernel k(FEM_MODULE_FILE);
    const auto batch = random_batch("tri", 4, /*seed=*/1);
    near(k.eval_cells(batch, {{"k0", 2.5}}), reference("2.5*inner(grad(u), grad(v))*dx", batch), 1e-13);
}

FEM_TEST_MAIN
```

`reference` asks the kernel's own evaluator for the element matrices of a weak form.
For one operation there is `k.call("solve", {{"rhs", b}}).vector("solution")`; for a
time integrator, set `k.system = systems::scalar_decay()` and use `k.integrate(...)`.
The checks throw, so they also work inside GoogleTest or Catch2.

`FakeKernel` also takes the folder of a module. `fixtures::mesh(name)` and
`fixtures::cell_batch(name)` have the meshes of the kernel's own tests. With
`#include <fem/replay.hpp>`, `replay(k, folder)` makes the calls again that
`fem conform --keep` kept; that header needs the C library of HDF5.

## Tests with the kernel

`fem conform . --level strict` tests a module with the real kernel, and
`fem test --examples .` runs the standard examples with it. In CMake,

```cmake
fem_add_conformance_tests()
```

adds both to `ctest` when `fem` is found; the examples have the label `examples`, so
`ctest -LE examples` leaves them out. Inside a test, `fem::testing::conformance(".",
"strict")` does the first. A module from `fem new` has these tests, and a GitHub workflow
that runs them. [Testing a module](../../docs/book/src/writing/testing.md) says more.

## Installing

It is not in any package manager yet. From a clone, with a Rust toolchain:

```sh
cmake -S sdk/cpp -B target/cpp -DCMAKE_INSTALL_PREFIX=$PWD/target/fem-sdk
cmake --build target/cpp -j && ctest --test-dir target/cpp
cmake --install target/cpp
cmake -S my-module -B my-module/build -DCMAKE_PREFIX_PATH=$PWD/target/fem-sdk
```

A module contains the SDK. On Linux it also contains the C++ runtime, so it runs next
to modules from other compilers; on macOS it uses the system's.

## Working on the SDK

The files in `include/fem/msg/`, `include/fem/interfaces/`, `src/gen/`, and
`codes.hpp`, `pxf.hpp`, `services.hpp` and `interfaces.hpp` are generated from
`schemas/` by `cargo xtask gen`. `third_party/` holds mdspan 0.6.0 (Apache-2.0 with
LLVM exception) and nlohmann/json 3.12.0 (MIT).
