#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(the_mesh) {
    FakeKernel k(FEM_MODULE_FILE, {{"cells", 3}});
    const fem::Mesh mesh(k.call("generate", {{"geometry", fem::json::object()}}).object("mesh"));
    FEM_CHECK(mesh.points().extent(0) == 16);
    FEM_CHECK(mesh.blocks_connectivity(0).extent(0) == 9);
    const auto left = mesh.facets_connectivity(0);
    for (std::size_t i = 0; i < 3; ++i) FEM_CHECK(mesh.points()(left(i, 0), 0) == 0.0);
}

FEM_TEST(sizes_have_the_units_of_the_problem) {
    FakeKernel k(FEM_MODULE_FILE, {{"cells", {2, 1}}});
    const auto width = [&](const fem::json& size, const std::string& unit) {
        const fem::json g = {{"shape", "rectangle"}, {"size", size}};
        const fem::Mesh mesh(k.call("generate", {{"geometry", g}, {"length_unit", unit}}).object("mesh"));
        FEM_CHECK(mesh.at("points").unit() == unit);
        return mesh.points()(2, 0);
    };
    // Text with a unit, and a number in the unit of the problem.
    near(width({"2 mm", "1 mm"}, "mm"), 2.0, 1e-14);
    near(width({2, 1}, "mm"), 2.0, 1e-14);
    near(width({2, 1}, "1"), 2.0, 1e-14);
}

FEM_TEST_MAIN
