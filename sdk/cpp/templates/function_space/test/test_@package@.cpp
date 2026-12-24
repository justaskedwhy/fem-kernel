#include <set>

#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(neighbours_share_their_dofs) {
    const auto mesh = fem::Mesh::build(2, {0, 0, 1, 0, 0, 1, 1, 1}, "m", {{"tri", 3, {0, 1, 2, 3, 2, 1}}});
    const auto linear = fem::ElementSpec::with_meta(
        {{"family", "Lagrange"}, {"order", 1}, {"cell_type", "tri"}, {"value_shape", fem::json::array()},
         {"dofs_per_entity", {{"vertex", 1}, {"edge", 0}, {"face", 0}, {"cell", 0}}}, {"continuity", "H1"}});
    FakeKernel k(FEM_MODULE_FILE);
    const auto r = k.call("build", {{"components", 1}, {"mesh", mesh}, {"elements", std::vector<fem::ElementSpec>{linear}}});
    FEM_CHECK(r.object("parts").meta()["num_dofs"] == 4);
    const auto dofs = r.object("parts").at("cell_dofs").span<std::int32_t>();
    FEM_CHECK(std::set<int>(dofs.begin(), dofs.end()).size() == 4 && dofs.size() == 6);
}

FEM_TEST_MAIN
