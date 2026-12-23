#include <fem/codes.hpp>
#include <fem/testing.hpp>

using fem::testing::FakeKernel, fem::testing::Matrix, fem::testing::near;

FEM_TEST(solves_with_both_methods) {
    const Matrix a{{4, 1, 0}, {1, 3, 1}, {0, 1, 2}};
    for (const char* method : {"lu", "ldlt"}) {
        FakeKernel k(FEM_MODULE_FILE, {{"method", method}});
        k.call("setup", {{"matrix", a.csr("N/m")}});
        const auto r = k.call("solve", {{"rhs", fem::Vector(std::vector<double>{1, 2, 3}, "N")}});
        near(a.times(r.vector("solution")), {1, 2, 3}, 1e-14);
        FEM_CHECK(r.object("report").meta()["converged"] == true);
    }
}

FEM_TEST(solves_again_without_a_new_setup) {
    FakeKernel k(FEM_MODULE_FILE);
    k.call("setup", {{"matrix", Matrix::identity(2).csr()}});
    for (double x : {1.0, 2.0}) near(k.call("solve", {{"rhs", std::vector<double>{x, 3.0}}}).vector("solution"), {x, 3.0}, 0.0);
}

FEM_TEST(a_singular_matrix_has_its_own_code) {
    FakeKernel k(FEM_MODULE_FILE);
    FEM_CHECK_ERROR(k.call("setup", {{"matrix", Matrix{{1, 0}, {0, 0}}.csr()}}), fem::codes::linalg::singular);
}

FEM_TEST_MAIN
