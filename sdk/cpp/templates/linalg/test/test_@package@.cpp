#include <fem/codes.hpp>
#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(solves) {
    const Matrix a{{0, 1, 0}, {1, 3, 1}, {0, 1, 2}};
    FakeKernel k(FEM_MODULE_FILE);
    k.call("setup", {{"matrix", a.csr()}});
    const auto r = k.call("solve", {{"rhs", std::vector<double>{1, 2, 3}}});
    near(a.times(r.vector("solution")), {1, 2, 3}, 1e-13);
    FEM_CHECK(r.object("report").meta()["converged"] == true);
}

FEM_TEST(singular_matrices_have_their_own_code) {
    FakeKernel k(FEM_MODULE_FILE);
    k.call("setup", {{"matrix", Matrix(2).csr()}});
    FEM_CHECK_ERROR(k.call("solve", {{"rhs", std::vector<double>{1, 2}}}), fem::codes::linalg::singular);
}

FEM_TEST_MAIN
