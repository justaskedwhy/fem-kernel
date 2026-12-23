// The PETSc adapter: a solve on kernel memory.
#include <fem/petsc.hpp>
#include <fem/testing.hpp>

FEM_TEST(solves_in_place) {
    using namespace fem::petsc;
    initialize();
    initialize();
    const fem::testing::Matrix dense{{4, 1, 0}, {1, 3, 1}, {0, 1, 2}};
    const auto a = dense.csr("N/m");
    const std::vector<double> rhs{1, 2, 3};
    std::vector<double> x(3);
    {
        const Matrix A(a);
        const Vector b{std::span<const double>(rhs)}, y{std::span<double>(x)};
        KSP ksp = nullptr;
        check(KSPCreate(PETSC_COMM_SELF, &ksp));
        check(KSPSetOperators(ksp, A, A));
        check(KSPSetTolerances(ksp, 1e-14, PETSC_DEFAULT, PETSC_DEFAULT, PETSC_DEFAULT));
        check(KSPSolve(ksp, b, y));
        check(KSPDestroy(&ksp));
    }
    fem::testing::near(dense.times(x), rhs, 1e-12);
}

FEM_TEST(errors_have_a_code) {
    fem::petsc::initialize();
    fem::petsc::check(PetscPushErrorHandler(PetscIgnoreErrorHandler, nullptr));
    FEM_CHECK_ERROR(fem::petsc::check(PETSC_ERR_ARG_OUTOFRANGE), fem::codes::module::unhandled_exception);
}

FEM_TEST_MAIN
