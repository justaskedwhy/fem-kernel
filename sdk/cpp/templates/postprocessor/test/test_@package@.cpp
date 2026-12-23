#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(scalars_and_fields) {
    const auto mesh = fem::Mesh::build(2, {0, 0, 1, 0, 0, 1}, "m", {{"tri", 3, {0, 1, 2}}});
    FakeKernel k(FEM_MODULE_FILE);
    const auto r = k.call("run", {{"solution", fem::Solution(fem::Array({1.0, -2.0, 4.0}, "1"))}, {"mesh", mesh}});
    FEM_CHECK(r.values["scalars"] == fem::json({{"min", -2.0}, {"max", 4.0}}));
    FEM_CHECK(r.object("fields").meta()["location"] == "cell" && r.vector("fields").size() == 1);
}

FEM_TEST_MAIN
