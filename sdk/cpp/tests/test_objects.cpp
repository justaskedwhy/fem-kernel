// The objects in schemas/examples/pxf, which the kernel and the Python SDK read too: the
// HDF5 files as the kernel wrote them, against the JSON that says what is in them.
#include <fstream>

#include <fem/replay.hpp>
#include <fem/units.hpp>

using fem::json;

namespace {

const json& samples() {
    static const json all = [] {
        std::ifstream in(FEM_GOLDEN);
        return json::parse(in).at("pxf");
    }();
    return all;
}

/// Numbers in one row, complex ones as two.
template <class T>
std::vector<T> flat(const json& values) {
    std::vector<T> v;
    for (const json& x : values) {
        if (!x.is_array()) v.push_back(x.get<T>());
        else for (const json& y : x) v.push_back(y.get<T>());
    }
    return v;
}

template <class T>
bool same(const fem::Array& a, const json& values) {
    const std::vector<T> want = flat<T>(values);
    return a.nbytes() == want.size() * sizeof(T) && std::memcmp(a.data(), want.data(), a.nbytes()) == 0;
}

bool same_numbers(const fem::Array& a, const json& s) {
    const std::string dtype = s.at("dtype");
    const json& v = s.at("values");
    if (dtype == "i32") return a.dtype() == fem::DType::i32 && same<std::int32_t>(a, v);
    if (dtype == "i64") return a.dtype() == fem::DType::i64 && same<std::int64_t>(a, v);
    if (dtype == "c128") return a.dtype() == fem::DType::c128 && same<double>(a, v);
    return a.dtype() == fem::DType::f64 && same<double>(a, v);
}

}  // namespace

FEM_TEST(objects_of_the_kernel) {
    FEM_CHECK(samples().size() > 4);
    for (const json& s : samples()) {
        const std::string name = s.at("name");
        const fem::Object o = fem::testing::read_object(std::string(FEM_OBJECTS "/") + name + ".h5");
        o.check();
        const auto is = [&](bool ok, const std::string& what) {
            if (!ok) throw fem::testing::Failure(name + ": " + what);
        };
        is(o.type() == s.at("type").get<std::string>(), "the type");
        is(o.meta() == s.at("meta"), "the header");
        is(o.arrays().size() == s.at("arrays").size(), "the number of arrays");
        for (const auto& [path, a] : s.at("arrays").items()) {
            const fem::Array& have = o.at(path);
            is(have.shape() == a.at("shape").get<std::vector<std::size_t>>(), path + ": the shape");
            is(same_numbers(have, a), path + ": the numbers");
            const std::string unit = a.value("unit", "");
            is(have.unit().empty() == unit.empty(), path + ": a unit");
            if (!unit.empty()) is(fem::Unit(have.unit()) == fem::Unit(unit), path + ": the unit");
        }
    }
}

FEM_TEST_MAIN
