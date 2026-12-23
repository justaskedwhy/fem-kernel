#include <algorithm>
#include <cmath>

#include <fem/testing.hpp>

using namespace fem::testing;

namespace {
double error(double rtol) {
    FakeKernel k(FEM_MODULE_FILE, {{"rtol", rtol}});
    k.system = systems::scalar_decay(2.0);
    const Run run = k.integrate(1.0, 0.1, {1.0}, {}, 0.0, {0.5});
    FEM_CHECK(std::ranges::count(run.t, 0.5) == 1);
    FEM_CHECK(run.rejects <= 5);
    return std::abs(run.u.back()[0] - std::exp(-2.0));
}
}  // namespace

FEM_TEST(tighter_tolerances_give_better_solutions) {
    const double loose = error(1e-3), tight = error(1e-5);
    FEM_CHECK(tight < 3e-3);
    FEM_CHECK(tight < 0.3 * loose);
}

// u' = 1 with u(t) = t given on one side: both dofs follow it.
FEM_TEST(moving_boundary_value) {
    FakeKernel k(FEM_MODULE_FILE);
    k.system = System{.matrices = {{1, Matrix::identity(2)}, {0, Matrix(2)}},
                      .rhs = [](double, const auto&) { return std::vector<double>{-1.0, -1.0}; },
                      .constraints = {{0, [](double t) { return t; }}}};
    near(k.integrate(1.0, 0.1, {0.0, 0.0}).u.back(), {1.0, 1.0}, 1e-12);
}

FEM_TEST_MAIN
