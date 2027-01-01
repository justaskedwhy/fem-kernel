// Service calls, one by one and in batches, and the time loop.
#include <algorithm>
#include <cmath>
#include <filesystem>

#include <unistd.h>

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

FEM_TEST(constraints_write_only_into_out) {
    System s = systems::scalar_decay();
    s.constraints[0] = [](double) { return 42.0; };
    Kernel k("constraints", s);
    const auto run = k.integrate(0.1, 0.1, {1.0});
    FEM_CHECK(!run.stopped && run.u.back()[0] == 42.0);
}

FEM_TEST(objects_over_an_earlier_output_of_a_batch) {
    Kernel k("batch_object");
    FEM_CHECK(k.integrate(0.1, 0.1, {1.0}).u.back()[0] == 2.0);
    const auto says = [](const char* mode, const char* words) {
        Kernel k(mode);
        try {
            k.integrate(0.1, 0.1, {1.0});
        } catch (const fem::Error& e) {
            FEM_CHECK(e.message().find(words) != std::string::npos);
            return;
        }
        FEM_CHECK(false);
    };
    says("batch_part", "a part of an array");
    says("batch_part_of_out", "a part of an array");
    says("batch_beside", "use b.core()");
    says("batch_inside", "use the outer one");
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

FEM_TEST(expressions_as_in_the_kernel) {
    System s = systems::scalar_decay();
    s.coefficients = {{"c", 4.0}, {"d", "2*t"}};
    const auto eval = [&](const std::string& text) {
        FakeKernel k(FEM_MODULE_FILE, {{"mode", "expr"}, {"text", text}});
        k.system = s;
        return k.integrate(1.0, 1.0, {0.0}).u.back()[0];
    };
    for (const auto& [text, value] : std::map<std::string, double>{{"-2^2", -4},
                                                                   {"2^3^2", 512},
                                                                   {"2^-1", 0.5},
                                                                   {"1 - 2 - 3*4/2", -7},
                                                                   {"max(1, 2) + ifelse(-1, 5, 7)", 9},
                                                                   {"atan2(1, 1)*4 - pi", 0},
                                                                   {".5e1 + sqrt(4)", 7},
                                                                   {"c*a", 12},
                                                                   {"d", 2}})
        near(eval(text), value, 1e-14);
    for (const char* text : {"x", "sin(1", "q", "min(1)", "1 1", "", "1..2"}) FEM_CHECK_ERROR(eval(text), text[0] == 'x' ? codes::batch::type_mismatch : codes::form::parse_);
}

FEM_TEST(terms_with_coefficients_of_the_module) {
    FakeKernel k(FEM_MODULE_FILE, {{"mode", "term"}, {"text", "k * v*dx"}});
    k.system = systems::scalar_decay();
    FEM_CHECK_ERROR(k.integrate(1.0, 1.0, {3.0}), codes::form::parse_);
    k.system->terms["k*v*dx"] = [](const System::Given& c) { return std::vector<double>{2 * c.at("k")[0]}; };
    near(k.integrate(1.0, 1.0, {3.0}).u.back(), {6.0}, 0.0);
    k.system->terms["k*v*dx"] = Matrix{{1.0}};
    FEM_CHECK_ERROR(k.integrate(1.0, 1.0, {3.0}), codes::batch::type_mismatch);
}

FEM_TEST(the_step_of_the_readme_with_a_boundary_value) {
    // Zero start, 1 and 3 at the ends: the solution goes to the line between them.
    System s = systems::heat_1d(5);
    const std::size_t n = s.size();
    s.constraints[0] = [](double) { return 1.0; };
    s.constraints[n - 1] = [](double t) { return std::min(3.0, 30.0 * t); };
    Kernel k("readme", s);
    const Run run = k.integrate(4.0, 0.05, std::vector<double>(n, 0.0));
    std::vector<double> line(n);
    for (std::size_t i = 0; i < n; ++i) line[i] = 1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    near(run.u.back(), line, 1e-9);
}

FEM_TEST(wrong_sizes_and_numbers_are_refused) {
    for (const char* mode : {"no_next", "nan_next", "nan_reject", "too_long"}) {
        Kernel k(mode);
        FEM_CHECK_ERROR(k.integrate(1.0, 0.1, {1.0}), codes::step::bad_status);
    }
    for (const char* mode : {"nan_metric", "inf_param"}) {
        Kernel k(mode);
        FEM_CHECK_ERROR(k.integrate(1.0, 0.1, {1.0}), codes::transport::bad_message);
    }
    Kernel k("no_time");
    FEM_CHECK_ERROR(k.integrate(1.0, 0.1, {1.0}), codes::batch::type_mismatch);
}

FEM_TEST(the_newton_loop_of_the_kernel) {
    // u' + u^3 = 0 has the solution 1 / sqrt(1 + 2 t).
    System s = systems::scalar_decay(0.0);
    s.time_unit = "s";
    s.rhs = [](double, const std::vector<double>& u) { return std::vector<double>{u[0] * u[0] * u[0]}; };
    s.jacobian = [](double, const std::vector<double>& u) { return Matrix{{3 * u[0] * u[0]}}; };
    Kernel k("newton", s);
    const Run run = k.integrate(1.0, 1e-3, {1.0});
    FEM_CHECK(!run.stopped && run.rejects == 0);
    near(run.u.back(), {1 / std::sqrt(3.0)}, 1e-3);
}

FEM_TEST(a_module_by_its_folder) {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("fem-folder-" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const auto file = fs::path(FEM_MODULE_FILE);
    fs::copy_file(FEM_MODULE_MANIFEST, dir / "fem-module.toml", fs::copy_options::overwrite_existing);
    std::string refused;
    try {
        FakeKernel(dir.string(), {{"mode", "newton"}});
    } catch (const std::invalid_argument& e) {
        refused = e.what();
    }
    FEM_CHECK(refused.find("build the module first") != std::string::npos);
    if (file.extension() == ".so") {
        fs::copy_file(file, dir / "libservices_T2.so", fs::copy_options::overwrite_existing);
        FakeKernel k(dir.string(), {{"mode", "explicit_euler"}});
        k.system = systems::scalar_decay();
        FEM_CHECK(k.integrate(1.0, 0.5, {1.0}).steps() == 2);
    }
    fs::remove_all(dir);
}

FEM_TEST_MAIN
