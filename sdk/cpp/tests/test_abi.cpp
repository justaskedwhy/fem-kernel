// A library and a kernel of two versions of fem_module.h find out before they read
// each other's tables.
#include <dlfcn.h>

#include <string>

#include <fem/testing.hpp>
#include <fem_module.h>

using fem::json;

namespace {

struct Library {
    Library() : handle(::dlopen(FEM_MODULE_FILE, RTLD_NOW | RTLD_LOCAL)) {
        if (handle == nullptr) throw std::runtime_error(::dlerror());
        open = reinterpret_cast<int (*)(fem_module_v1*)>(::dlsym(handle, "fem_module_open_v1"));
    }
    ~Library() { ::dlclose(handle); }
    void* handle;
    int (*open)(fem_module_v1*) = nullptr;
};

}  // namespace

FEM_TEST(another_kernel_gets_the_version_and_nothing_else) {
    const Library lib;
    const std::uint32_t size = sizeof(fem_module_v1);
    for (const auto& [version, bytes] : {std::pair{FEM_ABI_VERSION - 1, size}, {FEM_ABI_VERSION, size - 8}, {0u, 0u}}) {
        fem_module_v1 t{};
        t.abi_version = version;
        t.struct_size = bytes;
        FEM_CHECK(lib.open(&t) == 0);
        FEM_CHECK(t.abi_version == FEM_ABI_VERSION);
        FEM_CHECK(t.call == nullptr && t.state == nullptr);
    }
}

FEM_TEST(a_call_of_another_kernel_is_refused) {
    const Library lib;
    fem_module_v1 t{};
    t.abi_version = FEM_ABI_VERSION;
    t.struct_size = sizeof t;
    FEM_CHECK(lib.open(&t) == 0 && t.call != nullptr);
    FEM_CHECK(t.struct_size == sizeof t);
    fem_host_api api{};
    api.abi_version = FEM_ABI_VERSION + 1;
    api.struct_size = sizeof api;
    fem_result out{};
    FEM_CHECK(t.call(t.state, &api, "configure", "{}", nullptr, 0, &out) != 0);
    FEM_CHECK(json::parse(out.json)["code"] == "host.abi_version");
    t.free_result(t.state, &out);
    t.close(t.state);
}

FEM_TEST_MAIN
