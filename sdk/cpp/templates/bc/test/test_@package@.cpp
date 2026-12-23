#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(the_value_grows_with_time) {
    FakeKernel k(FEM_MODULE_FILE, {{"rate", 2.0}});
    const auto r = k.call("values", {{"t", 3.0},
                                     {"points", fem::Array(std::vector<double>(8), "m", {4, 2})},
                                     {"tags", fem::Array(std::vector<std::int32_t>(4, 1))}});
    near(r.vector("values"), {6, 6, 6, 6}, 1e-14);
}

FEM_TEST_MAIN
