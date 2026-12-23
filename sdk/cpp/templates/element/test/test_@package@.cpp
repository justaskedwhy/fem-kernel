#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(basis_functions_are_1_at_their_own_dof) {
    FakeKernel k(FEM_MODULE_FILE);
    const auto spec = k.call("describe", {{"cell_type", "tri"}, {"order", 1}}).object("spec");
    const auto table = k.call("tabulate", {{"cell_type", "tri"}, {"order", 1}, {"nderiv", 1},
                                           {"points", spec.at("ref_dof_points")}}).object("table");
    near(table.at("values"), Matrix::identity(3).a, 1e-14);
    const auto d = table.at("derivs").view<double, 3>();
    for (std::size_t q = 0; q < 3; ++q)  // because the basis sums to 1
        for (std::size_t r = 0; r < 2; ++r) near(d(q, 0, r) + d(q, 1, r) + d(q, 2, r), 0.0, 1e-14);
}

FEM_TEST_MAIN
