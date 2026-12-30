#include <fem/testing.hpp>

using namespace fem::testing;

// TODO: the elements you have, as {cell type, order}.
static const std::vector<std::pair<std::string, int>> elements = {{"tri", 1}, {"quad", 1}};

// A basis whose functions add up to 1 has a constant: true for nodal elements, and for others
// only if they are built that way.
FEM_TEST(constants) {
    FakeKernel k(FEM_MODULE_FILE);
    const fem::Array points({0.2, 0.3, 0.5, 0.1}, "1", {2, 2});
    for (const auto& [cell, order] : elements) {
        const auto table = k.call("tabulate", {{"cell_type", cell}, {"order", order}, {"nderiv", 1}, {"points", points}})
                               .object("table");
        const auto v = table.at("values").view<double, 2>();
        const auto d = table.at("derivs").view<double, 3>();
        for (std::size_t q = 0; q < v.extent(0); ++q) {
            double one = 0.0, dx = 0.0, dy = 0.0;
            for (std::size_t i = 0; i < v.extent(1); ++i) one += v(q, i), dx += d(q, i, 0), dy += d(q, i, 1);
            near(one, 1.0, 1e-14);
            near(dx, 0.0, 1e-14);
            near(dy, 0.0, 1e-14);
        }
    }
}

FEM_TEST(basis_functions_are_1_at_their_own_dof) {
    FakeKernel k(FEM_MODULE_FILE);
    for (const auto& [cell, order] : elements) {
        const auto spec = k.call("describe", {{"cell_type", cell}, {"order", order}}).object("spec");
        if (!spec.has("ref_dof_points")) continue;  // not nodal: its dofs are no values at points
        const auto table = k.call("tabulate", {{"cell_type", cell}, {"order", order}, {"nderiv", 0},
                                               {"points", spec.at("ref_dof_points")}}).object("table");
        near(table.at("values"), Matrix::identity(table.at("values").view<double, 2>().extent(1)).a, 1e-14);
    }
}

FEM_TEST_MAIN
