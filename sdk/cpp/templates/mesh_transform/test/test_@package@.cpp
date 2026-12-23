#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(the_points_move) {
    const auto mesh = fem::Mesh::build(2, {0, 0, 1, 0, 0, 1}, "m", {{"tri", 3, {0, 1, 2}, {7}}});
    FakeKernel k(FEM_MODULE_FILE, {{"factor", 2.0}});
    const fem::Mesh moved(k.call("apply", {{"mesh", mesh}}).object("mesh"));
    FEM_CHECK(moved.points()(1, 0) == 2.0 && moved.points()(2, 1) == 1.0);
    FEM_CHECK(moved.blocks_connectivity(0)(0, 2) == 2 && moved.blocks_cell_tags(0)[0] == 7);
}

FEM_TEST_MAIN
