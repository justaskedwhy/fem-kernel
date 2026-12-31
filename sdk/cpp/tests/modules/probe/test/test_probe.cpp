// What the SDK does around a module: ports, errors, memory, checkpoints, cancelling.
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <sstream>

#include <fem/codes.hpp>
#include <fem/testing.hpp>

using namespace fem::testing;
namespace codes = fem::codes;
using fem::json;

namespace {
FakeKernel probe(const char* mode) { return FakeKernel(FEM_MODULE_FILE, {{"mode", mode}}); }
Outcome solve(FakeKernel& k) { return k.call("solve", {{"rhs", fem::Vector(std::vector<double>{1, 2, 3}, "N")}}); }
Matrix one() { return Matrix::identity(3); }
}  // namespace

FEM_TEST(initialize) {
    const auto k = probe("");
    FEM_CHECK(k.hello()["module"] == "test.probe" && k.hello()["version"] == "0.1.0");
    FEM_CHECK(k.hello()["interface"] == "linalg/1.0");
    FEM_CHECK(k.logs().size() == 1 && k.logs()[0]["message"] == "mode ");
}

FEM_TEST(three_ways_to_return_a_vector) {
    for (const auto& [mode, factor] : {std::pair{"", 1.0}, {"own_vector", 1.0}, {"alloc", 2.0}}) {
        auto k = probe(mode);
        const Outcome r = solve(k);
        near(r.vector("solution"), {factor, 2 * factor, 3 * factor}, 0.0);
        FEM_CHECK(r.object("solution").at("values").unit() == "N");
    }
}

FEM_TEST(errors_of_the_module) {
    FEM_CHECK_ERROR(probe("bad_params"), (fem::Code{"test.probe.mode"}));
    for (const auto& [mode, code] : {std::pair{"standard_exception", codes::module::unhandled_exception},
                                     {"no_memory", codes::module::out_of_memory},
                                     {"not_an_exception", codes::module::unhandled_exception}}) {
        auto k = probe(mode);
        FEM_CHECK_ERROR(solve(k), code);
        // It goes on after an error.
        k.configure({{"mode", ""}});
        solve(k);
    }
}

FEM_TEST(wrong_outputs) {
    auto missing = probe("no_solution"), wrong = probe("wrong_type");
    FEM_CHECK_ERROR(solve(missing), codes::host::port_type);
    FEM_CHECK_ERROR(solve(wrong), codes::host::port_type);
}

FEM_TEST(operations_the_module_does_not_have) {
    auto k = probe("");
    FEM_CHECK_ERROR(k.call("eigen", {{"a", one().csr()}, {"nev", 1}}), codes::module::not_implemented);
}

FEM_TEST(services_must_be_in_the_manifest) {
    auto k = probe("cancel");
    FEM_CHECK_ERROR(solve(k), codes::host::service_missing);
}

FEM_TEST(cancelling) {
    auto k = probe("cancel");
    k.cancel = true;
    FEM_CHECK_ERROR(solve(k), codes::runtime::cancelled);
    k.cancel = false;
    k.configure({{"mode", ""}});
    solve(k);
}

FEM_TEST(cancelling_a_loop_without_services) {
    // In T1 the kernel sends a message, which test_transport checks.
    if (!std::string(FEM_MODULE_FILE).ends_with(".so")) return;
    auto k = probe("cancel_alone");
    k.cancel = true;
    FEM_CHECK_ERROR(solve(k), codes::runtime::cancelled);
}

FEM_TEST(progress_metrics_and_checkpoints) {
    auto k = probe("");
    k.call("setup", {{"matrix", one().csr()}});
    FEM_CHECK(k.progress().size() == 1 && k.progress()[0]["fraction"] == 0.5);
    const json saved = k.checkpoint();
    auto next = probe("");
    next.restore(saved);
    FEM_CHECK(next.call("setup", {{"matrix", one().csr()}}).metrics["setups"] == 2);
    next.shutdown();
}

// It read whatever the memory held by then.
FEM_TEST(an_input_ends_with_its_call) {
    auto k = probe("keep");
    k.call("setup", {{"matrix", one().csr()}});
    FEM_CHECK_ERROR(solve(k), codes::module::ended_input);
    auto copy = probe("keep_a_copy");
    copy.call("setup", {{"matrix", one().csr()}});
    FEM_CHECK(solve(copy).metrics["kept"] == 1.0);
}

FEM_TEST(an_output_cannot_be_written_after_its_call) {
    // A library shares the kernel's memory; there `fem run --dev` compares.
    auto k = probe("late");
    if (k.in_process()) return;
    solve(k);
    FEM_CHECK_ERROR(solve(k), codes::transport::closed);
}

FEM_TEST(a_module_ends_once) {
    const auto file = std::filesystem::temp_directory_path() / ("fem-probe-" + std::to_string(::getpid()));
    {
        auto k = probe(file.c_str());
        solve(k);
        k.shutdown();
    }
    std::ostringstream said;
    said << std::ifstream(file).rdbuf();
    std::filesystem::remove(file);
    FEM_CHECK(said.str() == "end\n");
}

FEM_TEST_MAIN
