#include <fem/testing.hpp>

using namespace fem::testing;

namespace {
std::vector<fem::Vector> list(std::vector<std::vector<double>> v) {
    std::vector<fem::Vector> out;
    for (auto& x : v) out.emplace_back(std::move(x), "m");
    return out;
}

/// Newest first, as the kernel gives them.
Inputs given() {
    return {{"t", 0.75},
            {"times", fem::json{1.0, 0.5, 0.0}},
            {"dt", fem::json{0.5, 0.5}},
            {"valid", 3},
            {"values", list({{1.0, 4.0}, {0.5, 2.0}, {0.0, 0.0}})}};
}
}  // namespace

FEM_TEST(a_provider_answers_a_hook) {
    FakeKernel k(FEM_MODULE_FILE);
    const Outcome r = k.call("output.interpolate", given());
    near(r.vector("u")[0], 0.75, 1e-14);
    near(r.vector("u")[1], 3.0, 1e-14);
    FEM_CHECK(fem::Vector(r.object("u")).unit() == "m");
}

FEM_TEST(rates_are_there_when_the_state_has_them) {
    FakeKernel k(FEM_MODULE_FILE);
    Inputs in = given();
    in.emplace("rates", list({{10.0, 20.0}, {0.0, 0.0}, {0.0, 0.0}}));
    near(k.call("output.interpolate", in).vector("u")[1], 23.0, 1e-14);
}

FEM_TEST_MAIN
