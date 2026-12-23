#include <filesystem>
#include <fstream>

#include <fem/testing.hpp>

using namespace fem::testing;

FEM_TEST(the_file) {
    const auto dir = std::filesystem::temp_directory_path();
    auto field = fem::Field::with_meta({{"name", "test_@package@"}, {"location", "node"}});
    field.set("values", fem::Array({1.0, 2.5}, "m"));
    FakeKernel k(FEM_MODULE_FILE);
    const auto r = k.call("write", {{"objects", std::vector<fem::Object>{field}},
                                    {"step", 3}, {"t", 0.1}, {"out_dir", dir.string()}});
    FEM_CHECK(r.values["files"] == fem::json({"test_@package@_000003.csv"}));
    const auto path = dir / r.values["files"][0].get<std::string>();
    double a = 0, b = 0;
    std::ifstream(path) >> a >> b;
    std::filesystem::remove(path);
    FEM_CHECK(a == 1.0 && b == 2.5);
}

FEM_TEST_MAIN
