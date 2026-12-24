#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(new_values_at_the_quadrature_points) {
    fem::CellBatch b = random_batch("tri", 3, /*seed=*/1);
    const std::size_t C = b.ncells(), Q = b.nqp();
    b.set("qp_state/n", fem::Array(std::vector<double>(C * Q, 4.0), "1", {C, Q}));
    b.set("qp_state/last", fem::Array(std::vector<double>(C * Q * 2, 1.0), "Pa", {C, Q, 2}));

    FakeKernel k(FEM_MODULE_FILE);
    b.edit_meta()["out"] = "vector";
    const Outcome none = k.call("local", {{"block", b}});
    FEM_CHECK(none.has("vectors") && !none.has("qp_state"));

    b.edit_meta()["out"] = "qp_state";
    const Outcome r = k.call("local", {{"block", b}});
    FEM_CHECK(!r.has("matrices") && !r.has("vectors"));
    for (const char* port : {"qp_state", "qp_state[1]"}) {
        const fem::Object& o = r.object(port);
        const auto& a = o.at("values");
        const auto v = a.span<double>();
        FEM_CHECK(o.meta().at("location") == "qp");
        if (o.meta().at("name") == "n") {
            FEM_CHECK(a.unit() == "1" && v.size() == C * Q);
            for (double x : v) FEM_CHECK(x == 5.0);
        } else {
            FEM_CHECK(a.unit() == "Pa" && v.size() == C * Q * 2);
            for (std::size_t i = 0; i < v.size(); ++i) FEM_CHECK(v[i] == (i % 2 == 0 ? 1.5 : 1.0));
        }
    }
}

FEM_TEST_MAIN
