#include <fem/codes.hpp>
#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(unit_square) {
    FakeKernel k(FEM_MODULE_FILE);
    near(k.eval_cells(unit_square_p1_batch()), laplace_p1_reference(), 1e-14);
}

// The kernel's own evaluator computes the same from the weak form.
FEM_TEST(agrees_with_the_weak_form) {
    FakeKernel k(FEM_MODULE_FILE);
    for (const char* cell : {"tri", "quad", "tet", "hex"}) {
        const auto batch = random_batch(cell, 4, /*seed=*/1);
        near(k.eval_cells(batch, {{"k", 2.5}}), reference("2.5*inner(grad(u), grad(v))*dx", batch), 1e-13);
    }
}

// Until eval_cells fills the rows of every component.
FEM_TEST(refuses_a_vector_field) {
    FakeKernel k(FEM_MODULE_FILE);
    const auto batch = random_batch("tri", 2, /*seed=*/1, {}, /*block_size=*/2);
    FEM_CHECK_ERROR(k.eval_cells(batch), fem::codes::module::not_implemented);
}

FEM_TEST_MAIN
