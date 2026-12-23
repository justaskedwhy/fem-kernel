// Service calls, one by one and in batches, and the time loop.
#include <algorithm>
#include <cmath>

#include <fem/codes.hpp>
#include <fem/testing.hpp>

using namespace fem::testing;
namespace codes = fem::codes;

namespace {
struct Kernel : FakeKernel {
    Kernel(const char* mode, System s = systems::scalar_decay()) : FakeKernel(FEM_MODULE_FILE, {{"mode", mode}}) {
        system = std::move(s);
    }
};
}  // namespace

FEM_TEST(batched_or_not_is_the_same) {
    const System s = systems::heat_1d(5);
    std::vector<double> before;
    for (const char* mode : {"explicit_euler", "one_by_one"}) {
        Kernel k(mode, s);
        const Run run = k.integrate(0.1, 1e-3, s.exact(0.0));
        FEM_CHECK(run.steps() == 100);
        near(run.u.back(), s.exact(0.1), 2e-2);
        if (!before.empty()) near(run.u.back(), before, 1e-13);
        before = run.u.back();
        FEM_CHECK(std::ranges::any_of(k.calls(), [](const auto& c) { return c.first == "core.assemble.combination"; }));
    }
}

FEM_TEST(a_failed_batch_gives_the_reason) {
    Kernel k("singular");
    FEM_CHECK_ERROR(k.integrate(1.0, 0.1, {1.0}), codes::linalg::singular);
}

FEM_TEST(results_of_an_open_batch_are_refused) {
    Kernel k("too_early");
    try {
        k.integrate(1.0, 0.1, {1.0});
    } catch (const fem::Error& e) {
        FEM_CHECK(e.message().find("the batch has not run yet") != std::string::npos);
        return;
    }
    FEM_CHECK(false);
}

FEM_TEST(rejects_and_stops) {
    Kernel k("reject_and_stop");
    const Run run = k.integrate(1.0, 0.1, {8.0});
    FEM_CHECK(run.rejects == 1 && run.stopped && run.reason == "steady");
    FEM_CHECK(run.u.back()[0] == 1.0);
}

FEM_TEST(the_history_forgets_a_rejected_step) {
    Kernel k("history");
    // Every state is the sum of those before: 1, 1, 2, 4, 8.
    const Run run = k.integrate(1.0, 0.5, {1.0});
    FEM_CHECK(run.rejects == 1);
    near(run.u.back(), {8.0}, 0.0);
}

FEM_TEST(services_of_other_modules) {
    Kernel k("ext");
    FEM_CHECK_ERROR(k.integrate(1.0, 1.0, {1.0}), codes::host::service_missing);
    k.answer("ext.mylab.material.density.eval", [](const ServiceArgs& a) -> Reply {
        FEM_CHECK(a.params["kind"] == "steel");
        return fem::Vector(std::vector<double>{a.vector("x")[0] + 7849.0}, "1");
    });
    near(k.integrate(1.0, 1.0, {1.0}).u.back(), {7850.0}, 0.0);
}

FEM_TEST_MAIN
