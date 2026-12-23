#include <fem/codes.hpp>
#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(forms_it_cannot_do_are_refused) {
    const auto form = fem::WeakForm::with_meta({{"trial", {"u"}}, {"test", {"v"}}, {"terms", fem::json::array()}});
    const auto linear = fem::ElementSpec::with_meta(
        {{"family", "Lagrange"}, {"order", 1}, {"cell_type", "tri"}, {"value_shape", fem::json::array()},
         {"dofs_per_entity", {{"vertex", 1}, {"edge", 0}, {"face", 0}, {"cell", 0}}}, {"continuity", "H1"}});
    auto rule = fem::QuadratureRule::with_meta({{"cell_type", "tri"}, {"degree", 1}});
    rule.set("points", fem::Array({1.0 / 3, 1.0 / 3}, "1", {1, 2}));
    rule.set("weights", fem::Array({0.5}, "1"));
    FakeKernel k(FEM_MODULE_FILE);
    const Inputs inputs{{"form", form},
                        {"elements", std::vector<fem::ElementSpec>{linear}},
                        {"rule", rule},
                        {"targets", fem::json::array({"cpu"})}};
    FEM_CHECK_ERROR(k.call("compile", inputs), fem::codes::module::not_implemented);
}

FEM_TEST_MAIN
