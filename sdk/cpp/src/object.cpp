#include <fem/codes.hpp>
#include <fem/object.hpp>
#include <fem/units.hpp>

#include <array>
#include <cstring>
#include <limits>

namespace fem {

namespace {

struct DTypeInfo {
    std::string_view name;
    std::size_t size;
};
constexpr std::array<DTypeInfo, 8> dtypes{
    {{"f64", 8}, {"f32", 4}, {"i64", 8}, {"i32", 4}, {"u32", 4}, {"u8", 1}, {"c64", 8}, {"c128", 16}}};

std::string text(const std::vector<std::size_t>& shape) {
    std::string s = "(";
    for (std::size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
    return s + ")";
}

/// Whether `path` fits `pattern`, where `*` is one part; `star` gets that part.
bool fits(std::string_view pattern, std::string_view path, std::string* star = nullptr) {
    while (true) {
        const auto a = pattern.find('/'), b = path.find('/');
        const auto want = pattern.substr(0, a), have = path.substr(0, b);
        if (want == "*") {
            if (star != nullptr) *star = std::string(have);
        } else if (want != have) {
            return false;
        }
        if (a == pattern.npos || b == path.npos) return a == b;
        pattern.remove_prefix(a + 1);
        path.remove_prefix(b + 1);
    }
}

const ArraySpec* match(const TypeSpec& t, std::string_view path, std::string* star = nullptr) {
    for (const auto& a : t.arrays)
        if (fits(a.path, path, star)) return &a;
    return nullptr;
}

struct Seen {
    std::size_t value;
    std::string where;
};

/// Compares the axes of one array with what its symbols are already.
void bind_axes(const ArraySpec& spec, const std::string& path, const Array& a, const std::string& star,
          std::map<std::string, Seen>& seen) {
    const bool open = !spec.shape.empty() && spec.shape.back() == "...";
    const std::size_t axes = spec.shape.size() - (open ? 1 : 0);
    if (a.shape().size() < axes || (!open && a.shape().size() != axes)) {
        std::string want;
        for (auto s : spec.shape) want += (want.empty() ? "" : ", ") + std::string(s);
        throw Error(codes::pxf::shape, path + " must have shape (" + want + "), found " + text(a.shape()));
    }
    for (std::size_t i = 0; i < axes; ++i) {
        std::string s(spec.shape[i]);
        std::size_t n = a.shape()[i], plus = 0;
        if (const auto p = s.find('+'); p != s.npos) {
            plus = std::stoul(s.substr(p + 1));
            s.resize(p);
        }
        if (n < plus)
            throw Error(codes::pxf::shape, path + ": axis " + std::to_string(i) + " is empty, but must hold at least " +
                                               std::to_string(plus));
        n -= plus;
        if (s.find_first_not_of("0123456789") == s.npos) {
            if (n != std::stoul(s))
                throw Error(codes::pxf::shape, path + ": axis " + std::to_string(i) + " must be " + s + ", found " +
                                                   std::to_string(n));
            continue;
        }
        if (s.back() == '*') s = s.substr(0, s.size() - 1) + "/" + star;
        const auto [at, fresh] = seen.try_emplace(s, Seen{n, path});
        if (!fresh && at->second.value != n)
            throw Error(codes::pxf::shape, path + ": axis " + std::to_string(i) + " is " + std::to_string(n) + ", but " +
                                               at->second.where + " says " + std::to_string(at->second.value));
    }
}

template <class T>
void check_range(const std::string& path, std::span<const T> v, std::size_t limit) {
    for (std::size_t i = 0; i < v.size(); ++i)
        if (v[i] < 0 || static_cast<std::size_t>(v[i]) >= limit)
            throw Error(codes::pxf::index_range, path + "[" + std::to_string(i) + "] = " + std::to_string(v[i]) +
                                                     ", but the indices go from 0 to " + std::to_string(limit) +
                                                     " (exclusive)");
}

}  // namespace

void detail::bad_index(long long i, std::size_t axis, std::size_t extent) {
    throw Error(codes::pxf::index_range, "index " + std::to_string(i) + " on axis " + std::to_string(axis) + ", which has " +
                                             std::to_string(extent) + (extent == 1 ? " entry" : " entries"));
}

std::string_view name(DType d) noexcept { return dtypes[static_cast<std::size_t>(d)].name; }
std::size_t size_of(DType d) noexcept { return dtypes[static_cast<std::size_t>(d)].size; }

DType dtype(std::string_view n) {
    for (std::size_t i = 0; i < dtypes.size(); ++i)
        if (dtypes[i].name == n) return static_cast<DType>(i);
    throw Error(codes::pxf::dtype, "unknown dtype \"" + std::string(n) + "\"");
}

// ---------------------------------------------------------------- Array

std::size_t Array::size() const noexcept {
    std::size_t n = 1;
    for (auto s : shape_) n *= s;
    return n;
}

void Array::ended() {
    throw Error(codes::module::ended_input,
                "this input ended with the call it came from: its memory belongs to the kernel")
        .hint("keep a copy for later calls, with .copy()");
}

void Array::check_size(std::size_t n) const {
    if (size() != n)
        throw Error(codes::pxf::shape, std::to_string(n) + " values do not fill the shape " + text(shape_));
}

void Array::check_type(DType want) const {
    if (dtype_ != want)
        throw Error(codes::pxf::dtype, "the array holds " + std::string(name(dtype_)) + ", read as " +
                                           std::string(name(want)));
}

void Array::check_rank(std::size_t n) const {
    if (shape_.size() != n)
        throw Error(codes::pxf::shape, "the array has shape " + text(shape_) + ", read with " + std::to_string(n) +
                                           " axes");
}

Array Array::copy() const {
    check_life();
    // new[] of max_align_t, so that any element type is aligned.
    const std::size_t n = (nbytes() + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t);
    auto keep = std::shared_ptr<std::max_align_t[]>(new std::max_align_t[n > 0 ? n : 1]);
    if (nbytes() > 0) std::memcpy(keep.get(), data_, nbytes());
    Array a = *this;
    a.data_ = reinterpret_cast<const std::byte*>(keep.get());
    a.keep_ = std::move(keep);
    a.ended_.reset();
    return a;
}

// ---------------------------------------------------------------- Object

const Array* Object::find(std::string_view path) const {
    const auto i = arrays_.find(std::string(path));
    return i == arrays_.end() ? nullptr : &i->second;
}

/// ` (it is called "new" now)` for an old name, else nothing.
static std::string renamed(const TypeSpec* t, std::string_view path) {
    if (t != nullptr)
        for (const auto& [old, now] : t->renamed)
            if (old == path) return " (it is called \"" + std::string(now) + "\" now)";
    return "";
}

const Array& Object::at(std::string_view path) const {
    if (const Array* a = find(path)) return *a;
    std::string have;
    for (const auto& [k, _] : arrays_) have += (have.empty() ? "" : ", ") + k;
    throw Error(codes::pxf::missing_array, "this " + type_ + " has no array \"" + std::string(path) + "\"" +
                                               renamed(type_spec(type_), path) + "; it has: " +
                                               (have.empty() ? "none" : have));
}

Object& Object::set(std::string path, Array a) {
    const TypeSpec* t = type_spec(type_);
    if (t != nullptr) {
        const ArraySpec* s = match(*t, path);
        if (s == nullptr) throw Error(codes::pxf::schema, type_ + " has no array \"" + path + "\"" + renamed(t, path));
        if (a.dtype() != s->dtype)
            throw Error(codes::pxf::dtype, path + " must be " + std::string(name(s->dtype)) + ", found " +
                                               std::string(name(a.dtype())));
        if (s->unit == "index") {
            a = a.with_unit("");
        } else if (s->unit == "dimensionless") {
            if (!a.unit().empty() && a.unit() != "1") check_units(Unit(), Unit(a.unit()), path);
            a = a.with_unit("1");
        } else if (a.unit().empty()) {
            throw Error(codes::pxf::unit_missing, path + " needs a unit; write \"1\" when it has none (D-015)");
        } else if (a.unit() != "1") {
            Unit{a.unit()};  // must be one
        }
    }
    forget();
    arrays_[std::move(path)] = std::move(a);
    return *this;
}

void Object::check() const {
    const TypeSpec* t = type_spec(type_);
    if (t == nullptr) throw Error(codes::pxf::schema, "there is no PXF type \"" + type_ + "\"");
    for (const auto& s : t->arrays)
        if (s.required && !has(s.path))
            throw Error(codes::pxf::missing_array, type_ + " needs the array \"" + std::string(s.path) + "\"");

    std::map<std::string, Seen> seen;
    for (const auto& [symbol, pointer] : t->symbols) {
        const json::json_pointer p{std::string(pointer)};
        if (meta_.contains(p) && meta_[p].is_number_integer())
            seen[std::string(symbol)] = {meta_[p].get<std::size_t>(), "meta" + std::string(pointer)};
    }
    for (const auto& [path, a] : arrays_) {
        std::string star;
        const ArraySpec* s = match(*t, path, &star);
        if (s == nullptr) throw Error(codes::pxf::schema, type_ + " has no array \"" + path + "\"" + renamed(t, path));
        bind_axes(*s, path, a, star, seen);
    }
    for (const auto& [path, a] : arrays_) {
        const ArraySpec* s = match(*t, path);
        const auto limit = seen.find(std::string(s->index_of));
        if (s->index_of.empty() || limit == seen.end()) continue;
        if (a.dtype() == DType::i32) check_range(path, a.span<std::int32_t>(), limit->second.value);
        else if (a.dtype() == DType::i64) check_range(path, a.span<std::int64_t>(), limit->second.value);
    }
}

Object Object::copy() const {
    Object o = *this;
    o.forget();
    for (auto& [_, a] : o.arrays_) a = a.copy();
    return o;
}

}  // namespace fem
