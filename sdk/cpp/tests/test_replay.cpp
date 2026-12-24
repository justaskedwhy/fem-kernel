// Calls that fem conform --keep left are made again.
#include <unistd.h>

#include <fem/replay.hpp>

using namespace fem::testing;
namespace fs = std::filesystem;

namespace {

/// One vector as the kernel writes it.
void write_vector(const fs::path& path, const std::vector<double>& v) {
    const detail::Hid file(H5Fcreate(path.string().c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose, "");
    const detail::Hid all(H5Gcreate2(file, "objects", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "");
    const detail::Hid group(H5Gcreate2(all, "x", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "");
    const auto text = [](hid_t at, const char* name, const char* value, bool variable) {
        const detail::Hid type(H5Tcopy(H5T_C_S1), H5Tclose, ""), one(H5Screate(H5S_SCALAR), H5Sclose, "");
        H5Tset_size(type, variable ? H5T_VARIABLE : std::strlen(value));
        const detail::Hid a(H5Acreate2(at, name, type, one, H5P_DEFAULT, H5P_DEFAULT), H5Aclose, "");
        H5Awrite(a, type, variable ? static_cast<const void*>(&value) : value);
    };
    text(group, "type", "Vector", true);
    text(group, "meta", "{}", false);
    const hsize_t n = v.size();
    const detail::Hid space(H5Screate_simple(1, &n, nullptr), H5Sclose, "");
    const detail::Hid data(H5Dcreate2(group, "values", H5T_NATIVE_DOUBLE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                           H5Dclose, "");
    H5Dwrite(data, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
    text(data, "unit", "1", true);
}

fs::path keep(const fs::path& test, const std::string& name, const fem::json& call) {
    fs::create_directories(test / name / "inputs");
    fs::create_directories(test / name / "outputs");
    std::ofstream(test / name / "call.json") << call;
    return test / name;
}

}  // namespace

FEM_TEST(kept_calls_are_made_again) {
    const fs::path test = fs::temp_directory_path() / ("fem-replay-" + std::to_string(::getpid()));
    keep(test, "000_initialize", {{"method", "initialize"}, {"params", fem::json::object()}, {"result", fem::json::object()}});
    keep(test, "001_configure", {{"method", "configure"}, {"params", {{"mode", "reject_and_stop"}}}, {"result", nullptr}});
    fem::json step = {{"method", "run"},
                      {"operation", "step"},
                      {"params", {{"t", 0.0}, {"dt", 0.05}, {"t_next_output", 1.0}, {"t_end", 1.0}}},
                      {"result", {{"result", {{"status", "accepted"}}}}}};
    const auto good = keep(test, "002_step", step);
    write_vector(good / "inputs/state.h5", {8.0, 2.0});
    write_vector(good / "outputs/state_new.h5", {9.0, 9.0});
    step["result"] = {{"error", {{"code", "x.y"}}}};
    const auto bad = keep(test, "003_step", step);  // its state is not there

    FakeKernel k(FEM_MODULE_FILE, {{"mode", "ext"}});
    const auto all = replay(k, test.string());
    FEM_CHECK(all.size() == 4 && all[0].name == "initialize" && all[1].name == "configure");
    near(all[2].result->vector("state_new"), {4.0, 1.0}, 0.0);
    near(all[2].kept->vector("state_new"), {9.0, 9.0}, 0.0);
    FEM_CHECK(all[2].kept->values["result"]["status"] == "accepted" && !all[2].error);
    FEM_CHECK(all[3].error && !all[3].result && !all[3].kept && all[3].kept_error["code"] == "x.y");
    const auto one = replay(k, good.string() + "/");
    FEM_CHECK(one.size() == 1 && one[0].folder == good && one[0].result);
    fs::remove_all(test);
}

FEM_TEST_MAIN
