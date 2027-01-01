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

### T1 or T2

`TIER T2` makes a library that the kernel loads, `TIER T1` a program that it starts. The
code is the same. A crash in T2 takes the kernel down, so T1 is a good choice while you
develop.

### When to build again

- After every change to the code, with `cmake --build build`: the kernel loads the library, not the source. With `--dev`
  a run that is going on takes the new one over.
- After an update of the kernel, for T2, when the line `t2 abi` of `fem version` has another number than before. It counts
  the versions of the interface for libraries, `fem_module.h`. A library for another number is refused with `host.abi_version`: install the
  SDK of the new kernel, delete `build/` and build again. With the same number the old library goes on working. A T1 module speaks
  through messages and has no such number.

### The parts of the interface

| | |
|---|---|
| `in.<port>()`, `in.<param>()` | the inputs. Read-only, and valid during the call only; `.copy()` gives one to keep |
| `p.get<double>("k", 1.0)` | a param in `configure`, with its default. A value that does not fit the type, such as 2.5 for an `int` or -1 for a `std::size_t`, throws `schema.invalid` |
| `out.<port>()` | memory to fill; `out.<port>(object)` takes an object that you made |
| `ctx.core().<object>.<verb>(...)` | the kernel's [services](../reference/services.md) |
| `ctx.batch(...)` | several services in one message; its arrays are filled when it returns. A call of `ctx.core()` inside of it is an error |
| `ctx.check_cancel()` | for long loops: throws when the user stops the run. Nothing else can stop a T2 module |
| `throw fem::Error(fem::codes::linalg::singular, "...")` | what went wrong, with a [code](../reference/errors.md) |

Three rules about memory and threads:

- An input, or the result of a service, ends with its call. `matrix_ = in.matrix()` does not copy it, and
  reading `matrix_` in a later call throws `module.ended_input`. Write `matrix_ = in.matrix().copy()`. A `std::span` or a view
  that you keep cannot be checked.
- An output belongs to the kernel once the call has returned. Writing to it later ends a T1 module; for a T2 module,
  `--dev` and `--validate strict` find it at its next call (`host.output_modified`).
- Only the thread that runs the call may ask the kernel for something: `ctx.alloc`, `ctx.log`, `ctx.core()`, `ctx.batch`.
  Threads of your own, OpenMP's too, compute only. In T2 the call fails with `host.wrong_thread` otherwise.
  `ctx.check_cancel()` is safe from any thread.

A `Debug` build checks the indices of views: `K(c, i, j)` with a wrong one throws `pxf.index_range`, "index 3 on
axis 1, which has 2 entries". Other builds do not check.

What a T1 or T2 module keeps in its members is gone when a run goes on from a checkpoint. Override
`json checkpoint(fem::Ctx&)`, which returns what to keep, and `void restore(fem::Ctx&, const json&)`,
which gets it back after `init`. The kernel cannot see the members, so it cannot warn of what is missing.

`ctx.core().cache` and [cached services](manifest.md#service) are found again by the version of the module. After a
change of the code, raise the version or run `fem cache clear`. With `--dev` the files of the module
count as well.

`in.dt()` and other times are plain numbers; `in.time_unit()` is their unit.

A function that the kernel calls for every block of cells, such as `eval_cells`, runs thousands
of times. With `--dev` the kernel warns once when it asks for a service, starts a batch or takes
memory with `ctx.alloc` there. Do that in `configure` instead. The warning is in the run's
`log.jsonl`, and with `-v` on the console.

A dev build also finds memory from the heap: `new`, or a `std::vector` that grows. Configure with
`-DCMAKE_BUILD_TYPE=RelWithDebInfo`, or `Debug`, and `--dev` warns once for each place, with the
number of allocations in one batch and a command that shows the line. A compiler that copies
a line, as when it unrolls a loop, makes several places of it. Take such memory with
`ctx.scratch<double>(n)`, which is reused from batch to batch. In an optimised build the line is
that of your code; a `Debug` build often names the inside of the standard library.

The count comes from an `operator new` and `delete` that `fem_add_module` puts into dev builds of
the module, for it alone. Three things to know:

- `malloc` in C code, such as a library that you link, does **not** go through them and is not
  seen. Neither are allocations in threads that `eval_cells` starts.
- A module that replaces `operator new` itself keeps its own and builds as before, but its memory
  is not counted. `-DFEM_SDK_COUNT_ALLOCS=OFF` leaves the counter out altogether.
- A `Release` build, as `fem modules add` makes it, never has the counter.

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
and the standard examples to `ctest`. It needs `fem` on the PATH while `cmake -S . -B build` runs, and says so when there is none;
then run that command again later. Build in the folder `build` of the module, where the manifest looks for the library.
[`diffusion`](https://github.com/justaskedwhy/fem-kernel/tree/main/sdk/cpp/examples/diffusion) shows all of this with a formulation.
In place of that function,
`fem::testing::conformance(folder, "strict")` does the first inside a test.

The [README of the SDK](https://github.com/justaskedwhy/fem-kernel/tree/main/sdk/cpp) has the
rest. Its `examples/` hold a formulation, a solver with Eigen and an adaptive time
integrator.
