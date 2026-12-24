# With C++

Install the SDK as described in [Installing](../start/install.md#the-c-sdk), then:

```sh
fem new --lang cpp formulation mylab.diffusion
cd mylab.diffusion
cmake -S . -B build && cmake --build build && ctest --test-dir build
```

A module is a class with one function per operation:

```cpp
#include <fem/sdk.hpp>

// Divides by the diagonal: exact for diagonal matrices, a start for others.
class Diagonal : public fem::Linalg {
public:
    void setup(fem::Ctx&, const fem::linalg::SetupIn& in, fem::linalg::SetupOut&) override {
        const fem::CsrMatrix a(in.matrix());
        diagonal_.assign(a.rows(), 0.0);
        for (std::size_t i = 0; i < a.rows(); ++i)
            for (auto k = a.indptr()[i]; k < a.indptr()[i + 1]; ++k)
                if (static_cast<std::size_t>(a.indices()[k]) == i) diagonal_[i] += a.data()[k];
    }

    void solve(fem::Ctx&, const fem::linalg::SolveIn& in, fem::linalg::SolveOut& out) override {
        const fem::Vector rhs = in.rhs();
        const auto x = out.solution();  // the kernel's memory
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = rhs.values()[i] / diagonal_[i];
        out.report(fem::LinalgReport::with_meta({{"converged", true}, {"iterations", 1}}));
    }

private:
    std::vector<double> diagonal_;
};

FEM_MODULE(Diagonal)
```

and a few lines of CMake:

```cmake
find_package(FemSDK 1.0 REQUIRED)
fem_add_module(diagonal SOURCES src/diagonal.cpp TIER T2)

enable_testing()
fem_add_module_test(test_diagonal SOURCES test/test_diagonal.cpp MODULE diagonal)
fem_add_conformance_tests()
```

`TIER T2` makes a library that the kernel loads, `TIER T1` a program that it starts. The
code is the same. A crash in T2 takes the kernel down, so T1 is a good choice while you
develop.

| | |
|---|---|
| `in.<port>()`, `in.<param>()` | the inputs. Read-only, and valid during the call only |
| `out.<port>()` | memory to fill; `out.<port>(object)` takes an object that you made |
| `ctx.core().<object>.<verb>(...)` | the kernel's [services](../reference/services.md) |
| `ctx.batch(...)` | several services in one message |
| `ctx.check_cancel()` | for long loops: throws when the user stops the run. Nothing else can stop a T2 module |
| `throw fem::Error(fem::codes::linalg::singular, "...")` | what went wrong, with a [code](../reference/errors.md) |

`in.dt()` and other times are plain numbers; `in.time_unit()` is their unit.

A function that the kernel calls for every block of cells, such as `eval_cells`, runs thousands
of times. With `--dev` the kernel warns once when it asks for a service, starts a batch or takes
memory with `ctx.alloc` there. Do that in `setup` instead.

`fem/eigen.hpp` and `fem/petsc.hpp` show the kernel's vectors and matrices to Eigen and PETSc
without copies.

## Testing without the kernel

```cpp
#include <fem/testing.hpp>
using namespace fem::testing;

FEM_TEST(agrees_with_the_weak_form) {
    FakeKernel k(FEM_MODULE_FILE);
    const auto batch = random_batch("tri", 4, /*seed=*/1);
    near(k.eval_cells(batch, {{"k", 2.5}}), reference("2.5*inner(grad(u), grad(v))*dx", batch), 1e-13);
}

FEM_TEST_MAIN
```

`reference` asks the kernel's own evaluator. `fixtures::cell_batch("cube_hex")` gives the cells
of a mesh of the kernel's own tests instead of random ones, and `fixtures::names()` lists the
meshes. `FakeKernel` also takes the folder of a module, and then reads its manifest and finds the
library. `#include <fem/replay.hpp>` makes the calls of a
[failed test](testing.md#a-test-that-fails) again, under a debugger if you like; that header needs
HDF5. `fem_add_conformance_tests()` adds `fem conform`
and the standard examples to `ctest` when `fem` is on the PATH, and
`fem::testing::conformance(folder, "strict")` does the first inside a test.

The [README of the SDK](https://github.com/justaskedwhy/fem-kernel/tree/main/sdk/cpp) has the
rest. Its `examples/` hold a formulation, a solver with Eigen and an adaptive time
integrator.
