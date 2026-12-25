#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(exact_for_a_line) {
    const auto solution = [](double t) { return std::vector<double>{2.0, 1 - 3 * t}; };
    FakeKernel k(FEM_MODULE_FILE);
    for (const double t : {0.7, 0.85, 1.0}) {
        std::vector<fem::Vector> values;
        values.emplace_back(solution(1.0), "1");
        values.emplace_back(solution(0.7), "1");
        const auto u = k.call("output.interpolate", {{"t", t},
                                                     {"times", fem::json{1.0, 0.7}},
                                                     {"dt", fem::json{1.0 - 0.7}},
                                                     {"valid", 2},
                                                     {"values", values}})
                           .vector("u");
        near(u[0], solution(t)[0], 1e-14);
        near(u[1], solution(t)[1], 1e-14);
    }
}

FEM_TEST_MAIN
