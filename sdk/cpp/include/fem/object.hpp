#pragma once
/// The objects modules exchange (PXF): a type, a small JSON `meta`, and arrays.
///
/// An object that came from the kernel points into the kernel's memory. It is
/// read-only and valid until the call ends; reading it in a later call throws
/// `module.ended_input`. `copy()` keeps one longer.
#include <complex>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <fem/error.hpp>
#include <fem/views.hpp>

namespace fem {

/// Element types of PXF arrays.
enum class DType { f64, f32, i64, i32, u32, u8, c64, c128 };

std::string_view name(DType d) noexcept;
DType dtype(std::string_view name);
std::size_t size_of(DType d) noexcept;

template <class T>
constexpr DType dtype_of() {
    using U = std::remove_cv_t<T>;
    if constexpr (std::is_same_v<U, double>) return DType::f64;
    else if constexpr (std::is_same_v<U, float>) return DType::f32;
    else if constexpr (std::is_same_v<U, std::uint8_t>) return DType::u8;
    else if constexpr (std::is_same_v<U, std::uint32_t>) return DType::u32;
    else if constexpr (std::is_same_v<U, std::complex<float>>) return DType::c64;
    else if constexpr (std::is_same_v<U, std::complex<double>>) return DType::c128;
    else if constexpr (std::is_integral_v<U> && std::is_signed_v<U> && sizeof(U) == 8) return DType::i64;
    else if constexpr (std::is_integral_v<U> && std::is_signed_v<U> && sizeof(U) == 4) return DType::i32;
    else static_assert(!sizeof(U), "no PXF array has elements of this type");
}

/// Writable memory of the kernel, from `ctx.alloc`. What is computed into it
/// reaches the kernel without a copy.
template <class T>
class Buffer {
public:
    Buffer(T* data, std::vector<std::size_t> shape, std::string unit)
        : data_(data), shape_(std::move(shape)), unit_(std::move(unit)) {}

    T* data() const noexcept { return data_; }
    std::size_t size() const noexcept {
        std::size_t n = 1;
        for (auto s : shape_) n *= s;
        return n;
    }
    const std::vector<std::size_t>& shape() const noexcept { return shape_; }
    const std::string& unit() const noexcept { return unit_; }
    T& operator[](std::size_t i) const noexcept { return data_[i]; }
    T* begin() const noexcept { return data_; }
    T* end() const noexcept { return data_ + size(); }

    std::span<T> span() const noexcept { return {data_, size()}; }
    operator std::span<T>() const noexcept { return span(); }
    operator std::span<const T>() const noexcept { return span(); }

    template <std::size_t N>
    fem::view<T, N> view() const {
        if (shape_.size() != N) throw std::invalid_argument("the buffer has another number of axes");
        std::array<std::size_t, N> e;
        for (std::size_t i = 0; i < N; ++i) e[i] = shape_[i];
        return fem::view<T, N>(data_, e);
    }

private:
    T* data_;
    std::vector<std::size_t> shape_;
    std::string unit_;
};

/// One array: element type, shape, unit and a pointer to its values.
class Array {
public:
    Array() = default;

    /// Takes over the values. One axis unless `shape` says otherwise.
    template <class T>
    Array(std::vector<T> values, std::string unit = {}, std::vector<std::size_t> shape = {})
        : dtype_(dtype_of<T>()), shape_(std::move(shape)), unit_(std::move(unit)) {
        if (shape_.empty()) shape_ = {values.size()};
        auto keep = std::make_shared<std::vector<T>>(std::move(values));
        data_ = reinterpret_cast<const std::byte*>(keep->data());
        check_size(keep->size());
        keep_ = std::move(keep);
    }
    template <class T>
    Array(std::initializer_list<T> values, std::string unit = {}, std::vector<std::size_t> shape = {})
        : Array(std::vector<T>(values), std::move(unit), std::move(shape)) {}

    /// Kernel memory from `ctx.alloc`, without a copy.
    template <class T>
    Array(const Buffer<T>& b)
        : Array(dtype_of<T>(), b.shape(), b.unit(), reinterpret_cast<const std::byte*>(b.data())) {}

    /// Memory somebody else keeps alive.
    Array(DType d, std::vector<std::size_t> shape, std::string unit, const std::byte* data)
        : dtype_(d), shape_(std::move(shape)), unit_(std::move(unit)), data_(data) {}

    DType dtype() const noexcept { return dtype_; }
    const std::vector<std::size_t>& shape() const noexcept { return shape_; }
    /// Empty when no unit was given.
    const std::string& unit() const noexcept { return unit_; }
    const std::byte* data() const {
        check_life();
        return data_;
    }
    std::size_t size() const noexcept;
    std::size_t nbytes() const noexcept { return size() * size_of(dtype_); }

    /// The values in row-major order.
    template <class T>
    std::span<const T> span() const {
        check_life();
        check_type(dtype_of<T>());
        return {reinterpret_cast<const T*>(data_), size()};
    }
    /// The values with N axes.
    template <class T, std::size_t N>
    fem::view<const T, N> view() const {
        check_life();
        check_type(dtype_of<T>());
        check_rank(N);
        std::array<std::size_t, N> e;
        for (std::size_t i = 0; i < N; ++i) e[i] = shape_[i];
        return fem::view<const T, N>(reinterpret_cast<const T*>(data_), e);
    }

    /// The same array in memory of its own, to keep after the call.
    Array copy() const;
    Array with_unit(std::string unit) const {
        Array a = *this;
        a.unit_ = std::move(unit);
        return a;
    }

private:
    friend class Wire;
    void check_life() const {
        if (ended_ && *ended_) ended();
    }
    [[noreturn]] static void ended();
    void check_size(std::size_t n) const;
    void check_type(DType want) const;
    void check_rank(std::size_t n) const;

    DType dtype_ = DType::f64;
    std::vector<std::size_t> shape_{0};
    std::string unit_;
    const std::byte* data_ = nullptr;
    std::shared_ptr<const void> keep_;
    /// Of kernel memory: whether the call it belongs to is over.
    std::shared_ptr<const bool> ended_;
};

/// One kernel object. The generated types (`Mesh`, `CsrMatrix`, `Vector`, ...)
/// add a function per array.
class Object {
public:
    Object() = default;
    explicit Object(std::string type, json meta = json::object())
        : type_(std::move(type)), meta_(std::move(meta)) {}

    const std::string& type() const noexcept { return type_; }
    const json& meta() const noexcept { return meta_; }
    /// Writable; an object from the kernel becomes a new one.
    json& edit_meta() noexcept {
        forget();
        return meta_;
    }
    const std::map<std::string, Array>& arrays() const noexcept { return arrays_; }

    bool has(std::string_view path) const { return find(path) != nullptr; }
    const Array* find(std::string_view path) const;
    /// The array at `path`, or `pxf.missing_array`.
    const Array& at(std::string_view path) const;

    /// Sets an array. Its unit is the array's own; `pxf.unit_missing` when a
    /// physical array has none.
    Object& set(std::string path, Array a);

    /// The kernel's name of this object (`obj:7`), when it has one.
    const std::string& ref() const noexcept { return ref_; }
    /// What a service sent next to the object, such as `report`.
    const json& info() const noexcept { return info_; }

    /// The checks the kernel makes too, so that a mistake shows where it is made.
    void check() const;

    /// The same object with memory of its own, to keep after the call.
    Object copy() const;

private:
    friend class Wire;
    friend struct Request;
    void forget() noexcept {
        ref_.clear();
        header_ = nullptr;
    }

    std::string type_;
    json meta_ = json::object();
    std::map<std::string, Array> arrays_;
    std::string ref_;
    json header_;
    json info_;
};

/// One array of a PXF type, as `schemas/pxf` describes it.
struct ArraySpec {
    std::string_view path;
    DType dtype;
    /// Axis lengths: a number, a symbol (`N`), a symbol per block (`C*`), a
    /// symbol plus one (`n+1`), or `...` for any more axes.
    std::vector<std::string_view> shape;
    bool required;
    /// `required`, `dimensionless` or `index`.
    std::string_view unit;
    /// The symbol whose value the indices stay below.
    std::string_view index_of;
};

struct TypeSpec {
    std::string_view name;
    std::string_view version;
    /// Symbol = JSON pointer into the meta.
    std::vector<std::pair<std::string_view, std::string_view>> symbols;
    /// Old name of an array or meta key = its name now.
    std::vector<std::pair<std::string_view, std::string_view>> renamed;
    std::vector<ArraySpec> arrays;
};

/// The description of a type, or null.
const TypeSpec* type_spec(std::string_view type);

/// A block's name inside an array path: a number or a text.
struct Key {
    std::string text;
    Key(const char* s) : text(s) {}
    Key(std::string s) : text(std::move(s)) {}
    template <class I>
        requires std::is_integral_v<I>
    Key(I i) : text(std::to_string(i)) {}
};

}  // namespace fem
