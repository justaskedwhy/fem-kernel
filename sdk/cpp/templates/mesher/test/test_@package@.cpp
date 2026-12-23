#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(the_mesh) {
    FakeKernel k(FEM_MODULE_FILE, {{"cells", 3}});
    const fem::Mesh mesh(k.call("generate", {{"geometry", fem::json::object()}}).object("mesh"));
    FEM_CHECK(mesh.points().extent(0) == 16);
    FEM_CHECK(mesh.blocks_connectivity(0).extent(0) == 9);
    const auto left = mesh.facets_connectivity(0);
    for (std::size_t i = 0; i < left.extent(0); ++i) FEM_CHECK(mesh.points()(left(i, 0), 0) == 0.0);
}

FEM_TEST_MAIN
