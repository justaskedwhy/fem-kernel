// What dev mode says about slow code in the hot path (D-086), and batches of the pack.
#include <algorithm>
#include <numeric>

#include <fem/testing.hpp>

using namespace fem::testing;

namespace {
std::size_t said(const FakeKernel& k, const std::string& what) {
    return static_cast<std::size_t>(std::ranges::count_if(k.logs(), [&](const fem::json& l) {
        return l["level"] == "warn" && l["message"].get<std::string>().starts_with("eval_cells calls " + what + ",");
    }));
}
}  // namespace

FEM_TEST(slow_calls_get_one_warning_in_dev_mode) {
    const auto batch = fixtures::cell_batch("square_tri", 2);
    FakeKernel k(FEM_MODULE_FILE);
    for (int i = 0; i < 3; ++i) {
        const auto m = k.call("local", {{"block", static_cast<const fem::Object&>(batch)}}).vector("matrices");
        near(std::accumulate(m.begin(), m.end(), 0.0), 2.0, 1e-12);
    }
    FEM_CHECK(said(k, "ctx.alloc") == 1 && said(k, "core.form.eval") == 1);
    FEM_CHECK(k.logs().size() == 2);

    FakeKernel quick(FEM_MODULE_FILE, {{"quick", true}});
    quick.eval_cells(batch);
    FEM_CHECK(quick.logs().empty());
    FakeKernel user(FEM_MODULE_FILE, fem::json::object(), {.dev = false});
    user.call("local", {{"block", static_cast<const fem::Object&>(batch)}});
    FEM_CHECK(user.logs().empty());
}

FEM_TEST_MAIN
