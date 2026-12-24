#include <cmath>

#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(exact_for_the_degree) {
    // The integral of x^2 y^3: the last coordinate of the point is y.
    struct Case {
        const char* cell;
        double size, integral;
    };
    FakeKernel k(FEM_MODULE_FILE);
    for (const Case& c : {Case{"tri", 1.0 / 2, 1.0 / 420}, Case{"quad", 1.0, 1.0 / 12}}) {
        const fem::QuadratureRule rule(k.call("rule", {{"cell_type", c.cell}, {"degree", 5}}).object("rule"));
        double size = 0, sum = 0;
        for (std::size_t q = 0; q < rule.weights().size(); ++q) {
            const double x = rule.points()(q, 0), y = rule.points()(q, 1);
            size += rule.weights()[q];
            sum += rule.weights()[q] * x * x * y * y * y;
        }
        near(size, c.size, 1e-14);
        near(sum, c.integral, 1e-14);
    }
}

FEM_TEST_MAIN
