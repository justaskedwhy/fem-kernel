#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(exact_for_degree_1) {
    struct Case {
        const char* cell;
        double size, integral_of_x;
    };
    FakeKernel k(FEM_MODULE_FILE);
    for (const Case& c : {Case{"tri", 1.0 / 2, 1.0 / 6}, Case{"hex", 1.0, 1.0 / 2}}) {
        const fem::QuadratureRule rule(k.call("rule", {{"cell_type", c.cell}, {"degree", 1}}).object("rule"));
        double size = 0, of_x = 0;
        for (std::size_t q = 0; q < rule.weights().size(); ++q) {
            size += rule.weights()[q];
            of_x += rule.weights()[q] * rule.points()(q, 0);
        }
        near(size, c.size, 1e-14);
        near(of_x, c.integral_of_x, 1e-14);
    }
}

FEM_TEST_MAIN
