#include <algorithm>
#include <cmath>

#include <fem/testing.hpp>

using namespace fem::testing;

namespace {
double error(double dt) {
    FakeKernel k(FEM_MODULE_FILE);
    k.system = systems::scalar_decay(/*rate=*/2.0);
    const Run run = k.integrate(/*t_end=*/1.0, dt, /*u0=*/{1.0}, /*v0=*/{}, /*t0=*/0.0, /*outputs=*/{0.55});
    FEM_CHECK(std::ranges::any_of(run.t, [](double t) { return std::abs(t - 0.55) < 1e-12; }));
    return std::abs(run.u.back()[0] - std::exp(-2.0));
}
}  // namespace

FEM_TEST(first_order) {
    const double ratio = error(0.01) / error(0.005);
    FEM_CHECK(1.8 < ratio && ratio < 2.2);
}

FEM_TEST_MAIN
