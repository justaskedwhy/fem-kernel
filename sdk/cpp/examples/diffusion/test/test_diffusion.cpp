#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(unit_square) {
    FakeKernel k(FEM_MODULE_FILE);
    near(k.eval_cells(unit_square_p1_batch(), {{"k0", 1.0}}), laplace_p1_reference(), 1e-14);
}

// The kernel's reference evaluator computes the same from the weak form.
FEM_TEST(agrees_with_the_weak_form) {
    FakeKernel k(FEM_MODULE_FILE);
    for (const char* cell : {"triangle", "quad", "tet", "hex"})
        for (unsigned seed = 0; seed < 5; ++seed) {
            const auto batch = random_batch(cell, 4, seed);
            near(k.eval_cells(batch, {{"k0", 2.5}}), reference("2.5*inner(grad(u), grad(v))*dx", batch), 1e-13);
        }
}

FEM_TEST_MAIN
