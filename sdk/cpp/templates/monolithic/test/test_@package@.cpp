#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(exact_at_the_nodes) {
    FakeKernel k(FEM_MODULE_FILE);
    const auto r = k.call("run", {{"params", fem::json{{"cells", 10}}}});
    const fem::Mesh mesh(r.object("mesh"));
    std::vector<double> exact;
    for (std::size_t i = 0; i < 11; ++i) {
        const double x = mesh.points()(i, 0);
        exact.push_back(x * (1 - x) / 2);
    }
    near(r.vector("solution"), exact, 1e-13);
}

FEM_TEST_MAIN
