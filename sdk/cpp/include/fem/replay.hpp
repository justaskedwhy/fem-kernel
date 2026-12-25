#pragma once
/// Makes the calls of a failed conformance test again, to debug them. This header needs
/// the C library of HDF5; nothing else in the SDK does.
///
///     fem::testing::FakeKernel k(FEM_MODULE_FILE);
///     for (const auto& c : fem::testing::replay(k, ".fem/conformance/failures/conform.linalg.001"))
///         if (c.name == "solve") fem::testing::near(c.result->vector("solution"), ..., 1e-10);
///
/// `fem conform --keep` writes the folder.
#include <algorithm>
#include <cctype>
#include <complex>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include <hdf5.h>

#include <fem/testing.hpp>

namespace fem::testing {

namespace detail {

/// An HDF5 identifier that closes itself.
class Hid {
public:
    Hid(hid_t id, herr_t (*close)(hid_t), const std::string& what) : id_(id), close_(close) {
        if (id < 0) throw std::runtime_error("HDF5: cannot read " + what);
    }
    ~Hid() { close_(id_); }
    Hid(const Hid&) = delete;
    Hid& operator=(const Hid&) = delete;
    operator hid_t() const noexcept { return id_; }

private:
    hid_t id_;
    herr_t (*close_)(hid_t);
};

/// A text attribute; empty when there is none.
inline std::string text_attribute(hid_t of, const char* name) {
    if (H5Aexists(of, name) <= 0) return {};
    const Hid a(H5Aopen(of, name, H5P_DEFAULT), H5Aclose, name);
    const Hid type(H5Aget_type(a), H5Tclose, name);
    if (H5Tis_variable_str(type) > 0) {
        char* s = nullptr;
        const Hid memory(H5Tcopy(H5T_C_S1), H5Tclose, name);
        H5Tset_size(memory, H5T_VARIABLE);
        H5Tset_cset(memory, H5Tget_cset(type));
        if (H5Aread(a, memory, &s) < 0 || s == nullptr) return {};
        std::string text(s);
        H5free_memory(s);
        return text;
    }
    std::string text(H5Tget_size(type), '\0');
    H5Aread(a, type, text.data());
    text.resize(std::min(text.size(), text.find('\0')));
    return text;
}

template <class T>
Array read_values(hid_t data, hid_t type, std::vector<std::size_t> shape, const std::string& unit) {
    std::size_t n = 1;
    for (auto s : shape) n *= s;
    std::vector<T> v(n);
    if (n > 0 && H5Dread(data, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()) < 0)
        throw std::runtime_error("HDF5: cannot read the values of a dataset");
    return Array(std::move(v), unit, std::move(shape));
}

inline Array read_array(hid_t data) {
    const Hid space(H5Dget_space(data), H5Sclose, "a dataset"), type(H5Dget_type(data), H5Tclose, "a dataset");
    std::vector<hsize_t> dims(static_cast<std::size_t>(std::max(0, H5Sget_simple_extent_ndims(space))));
    H5Sget_simple_extent_dims(space, dims.data(), nullptr);
    std::vector<std::size_t> shape(dims.begin(), dims.end());
    const std::string unit = text_attribute(data, "unit"), stored = text_attribute(data, "pxf_dtype");
    const std::size_t size = H5Tget_size(type);
    const bool real = H5Tget_class(type) == H5T_FLOAT;
    if (!stored.empty()) {  // real and imaginary parts in the last axis
        shape.pop_back();
        if (dtype(stored) == DType::c64) {
            const Array a = read_values<float>(data, H5T_NATIVE_FLOAT, {dims.begin(), dims.end()}, "");
            const auto* z = reinterpret_cast<const std::complex<float>*>(a.data());
            return Array(std::vector<std::complex<float>>(z, z + a.size() / 2), unit, shape);
        }
        const Array a = read_values<double>(data, H5T_NATIVE_DOUBLE, {dims.begin(), dims.end()}, "");
        const auto* z = reinterpret_cast<const std::complex<double>*>(a.data());
        return Array(std::vector<std::complex<double>>(z, z + a.size() / 2), unit, shape);
    }
    if (real && size == 4) return read_values<float>(data, H5T_NATIVE_FLOAT, shape, unit);
    if (real) return read_values<double>(data, H5T_NATIVE_DOUBLE, shape, unit);
    if (size == 1) return read_values<std::uint8_t>(data, H5T_NATIVE_UINT8, shape, unit);
    if (size == 4 && H5Tget_sign(type) == H5T_SGN_NONE) return read_values<std::uint32_t>(data, H5T_NATIVE_UINT32, shape, unit);
    if (size == 4) return read_values<std::int32_t>(data, H5T_NATIVE_INT32, shape, unit);
    return read_values<std::int64_t>(data, H5T_NATIVE_INT64, shape, unit);
}

/// Reads every dataset below a group.
inline void read_group(hid_t group, const std::string& at, Object& into) {
    H5G_info_t info;
    if (H5Gget_info(group, &info) < 0) throw std::runtime_error("HDF5: cannot read a group");
    for (hsize_t i = 0; i < info.nlinks; ++i) {
        const auto n = H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, i, nullptr, 0, H5P_DEFAULT);
        std::string name(static_cast<std::size_t>(std::max<decltype(n)>(n, 0)), '\0');
        H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, i, name.data(), name.size() + 1, H5P_DEFAULT);
        const Hid child(H5Oopen(group, name.c_str(), H5P_DEFAULT), H5Oclose, name);
        if (H5Iget_type(child) == H5I_GROUP) read_group(child, at + name + "/", into);
        else into.set(at + name, read_array(child));
    }
}

}  // namespace detail

/// The first object of a PXF file in HDF5.
inline Object read_object(const std::filesystem::path& path) {
    using detail::Hid;
    const Hid file(H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose, path.string());
    const Hid all(H5Gopen2(file, "objects", H5P_DEFAULT), H5Gclose, path.string() + ": objects");
    char name[256] = {};
    if (H5Lget_name_by_idx(all, ".", H5_INDEX_NAME, H5_ITER_INC, 0, name, sizeof name, H5P_DEFAULT) < 0)
        throw std::runtime_error(path.string() + " holds no object");
    const Hid group(H5Gopen2(all, name, H5P_DEFAULT), H5Gclose, name);
    const std::string meta = detail::text_attribute(group, "meta");
    Object o(detail::text_attribute(group, "type"), meta.empty() ? json::object() : json::parse(meta));
    detail::read_group(group, "", o);
    return o;
}

/// One call that `replay` made again.
struct Replayed {
    /// Its folder.
    std::filesystem::path folder;
    /// The operation, or `configure` and the like.
    std::string name;
    /// What the module returns now, or its error.
    std::optional<Outcome> result;
    std::optional<Error> error;
    /// What it returned then, or its error.
    std::optional<Outcome> kept;
    json kept_error;
};

/// Makes the calls in `folder` again: that of a test, or of one of its calls. The calls
/// before that one are made too, because the module may remember something of them.
///
/// An error of the module does not end the replay, it is in the result. The services
/// answer as usual, so `system` and `answer` have to be set as the test needs them.
inline std::vector<Replayed> replay(FakeKernel& k, const std::string& folder) {
    namespace fs = std::filesystem;
    const fs::path given = fs::absolute(folder).lexically_normal();
    const fs::path here = given.filename().empty() ? given.parent_path() : given;
    const bool single = fs::exists(here / "call.json");
    std::vector<fs::path> calls;
    const fs::path test = single ? here.parent_path() : here;
    if (fs::is_directory(test))
        for (const auto& e : fs::directory_iterator(test))
            if (fs::exists(e.path() / "call.json")) calls.push_back(e.path());
    if (calls.empty()) throw std::runtime_error("no kept calls in " + folder);
    std::sort(calls.begin(), calls.end());
    if (single) calls.erase(std::find(calls.begin(), calls.end(), here) + 1, calls.end());

    const auto objects = [](const fs::path& dir) {
        std::map<std::string, Object> all;
        if (!fs::is_directory(dir)) return all;
        for (const auto& e : fs::directory_iterator(dir)) {
            std::string port = e.path().stem().string();
            // state_1_ is the port state[1].
            if (port.size() > 3 && port.back() == '_') {
                const auto open = port.rfind('_', port.size() - 2);
                const auto digit = [](unsigned char c) { return std::isdigit(c) != 0; };
                if (open != port.npos && open + 2 < port.size() &&
                    std::all_of(port.begin() + static_cast<std::ptrdiff_t>(open) + 1, port.end() - 1, digit)) {
                    port[open] = '[';
                    port.back() = ']';
                }
            }
            all.emplace(port, read_object(e.path()));
        }
        return all;
    };
    std::vector<Replayed> made;
    for (const fs::path& dir : calls) {
        std::ifstream in(dir / "call.json");
        const json call = json::parse(in);
        const std::string method = call.at("method").get<std::string>();
        const json operation = call.value("operation", json(nullptr));
        const json params = call.value("params", json::object()), then = call.value("result", json::object());
        Replayed r;
        r.folder = dir;
        r.name = operation.is_string() ? operation.get<std::string>() : method;
        if (then.is_object() && then.size() == 1 && then.contains("error")) r.kept_error = then["error"];
        try {
            if (operation.is_string()) {
                if (r.kept_error.is_null()) {
                    r.kept = Outcome{objects(dir / "outputs"), json::object(), json::object()};
                    for (const auto& [n, v] : then.items()) (n == "metrics" ? r.kept->metrics : r.kept->values[n]) = v;
                }
                Inputs inputs;
                for (const auto& [n, v] : params.items()) inputs.emplace(n, Given(v));
                for (const auto& [port, o] : objects(dir / "inputs")) inputs.emplace(port, Given(o));
                r.result = k.call(r.name, inputs);
            } else if (method == "configure") {
                k.configure(params);
            } else if (method == "checkpoint") {
                r.result = Outcome{{}, k.checkpoint(), json::object()};
                r.kept = Outcome{{}, then, json::object()};
            } else if (method == "restore") {
                k.restore(params);
            } else if (method == "shutdown") {
                k.shutdown();
            }
        } catch (const Error& e) {
            r.error = e;
        }
        made.push_back(std::move(r));
    }
    if (single) made.erase(made.begin(), made.end() - 1);
    return made;
}

}  // namespace fem::testing
