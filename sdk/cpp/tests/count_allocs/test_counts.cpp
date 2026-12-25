// The warnings about memory that eval_cells takes (D-146).
#include <numeric>
#include <regex>

#include <fem/testing.hpp>

using namespace fem::testing;

namespace {
/// How often the module takes memory, by place, as its warnings say; each warning only once.
std::vector<int> counts(FakeKernel& k) {
    const auto batch = fixtures::cell_batch("square_tri", 2);
    for (int i = 0; i < 3; ++i) {
        const auto m = k.eval_cells(batch);
        near(std::accumulate(m.begin(), m.end(), 0.0), 1.0, 1e-12);
    }
    static const std::regex says(
        "eval_cells allocates memory (once|(\\d+) times) in one place, .*use ctx.scratch.*addr2line .* 0x[0-9a-f]+.*");
    std::vector<int> all;
    for (const fem::json& l : k.logs()) {
        const auto text = l.at("message").get<std::string>();
        std::smatch m;
        if (l.at("level") != "warn" || !std::regex_match(text, m, says)) throw std::runtime_error(text);
        all.push_back(m[2].matched ? std::stoi(m[2]) : 1);
    }
    return all;
}

std::vector<int> want(std::vector<int> n) { return COUNTS ? n : std::vector<int>{}; }
}  // namespace

FEM_TEST(a_module_that_takes_memory_hears_of_it_once) {
    FakeKernel k(THREE);
    FEM_CHECK(counts(k) == want({3}));
}

FEM_TEST(the_memory_of_the_sdk_does_not_count) {
    FakeKernel k(QUIET);
    FEM_CHECK(counts(k).empty());
}

FEM_TEST(modules_in_one_process_count_their_own) {
    FakeKernel three(THREE), five(FIVE), quiet(QUIET);
    FEM_CHECK(counts(five) == want({5}));
    FEM_CHECK(counts(three) == want({3}));
    FEM_CHECK(counts(quiet).empty());
    FEM_CHECK(three.logs().size() == want({3}).size());
}

FEM_TEST(another_run_hears_of_it_too) {
    for (int i = 0; i < 2; ++i) {
        FakeKernel k(THREE);
        FEM_CHECK(counts(k) == want({3}));
    }
}

FEM_TEST(only_in_dev_mode) {
    FakeKernel k(THREE, fem::json::object(), {.dev = false});
    FEM_CHECK(counts(k).empty());
}

FEM_TEST(every_form_of_new_works_and_counts) {
    FakeKernel k(FORMS);
    FEM_CHECK(counts(k) == want({1, 1, 1, 1, 1, 1, 1, 1}));
}

FEM_TEST(an_operator_new_of_the_module_stays) {
    FakeKernel k(OWN);
    FEM_CHECK(counts(k).empty());
}

FEM_TEST_MAIN
