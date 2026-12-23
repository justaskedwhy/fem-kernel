#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(the_form_survives) {
    const fem::json form{{"trial", {"u"}}, {"test", {"v"}}, {"terms", fem::json::array()}};
    FakeKernel k(FEM_MODULE_FILE);
    FEM_CHECK(k.call("transform", {{"form", fem::WeakForm::with_meta(form)}}).object("form").meta() == form);
}

FEM_TEST_MAIN
