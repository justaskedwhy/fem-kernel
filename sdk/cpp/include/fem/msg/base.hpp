#pragma once
/// What the generated message types share: checked reading and writing of JSON.
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <fem/error.hpp>

namespace fem::msg {

/// A value behind a pointer, for types that contain themselves. Copies are deep.
template <class T>
class Box {
public:
    Box() = default;
    Box(T v) : p_(std::make_unique<T>(std::move(v))) {}
    Box(const Box& o) : p_(o.p_ ? std::make_unique<T>(*o.p_) : nullptr) {}
    Box(Box&&) noexcept = default;
    Box& operator=(Box o) noexcept {
        p_ = std::move(o.p_);
        return *this;
    }
    ~Box() = default;

    const T& operator*() const { return *p_; }
    T& operator*() { return *p_; }
    const T* operator->() const { return p_.get(); }
    T* operator->() { return p_.get(); }
    explicit operator bool() const noexcept { return p_ != nullptr; }

private:
    std::unique_ptr<T> p_;
};

namespace detail {

[[noreturn]] void bad(const std::string& at, const std::string& why);

const json& get_any(const json& j, const std::string& at);
bool get_bool(const json& j, const std::string& at);
std::monostate get_null(const json& j, const std::string& at);
std::int64_t get_int(const json& j, const std::string& at, std::optional<std::int64_t> min,
                     std::optional<std::int64_t> max);
double get_number(const json& j, const std::string& at, std::optional<double> min, std::optional<double> max);
/// `pattern` must be a string literal: compiled patterns are kept by address.
std::string get_text(const json& j, const std::string& at, const char* pattern = nullptr);
std::string get_choice(const json& j, const std::string& at, std::initializer_list<const char*> choices);
void check_array(const json& j, const std::string& at, std::optional<std::size_t> min, std::optional<std::size_t> max);
void check_object(const json& j, const std::string& at);

template <class F>
auto get_list(const json& j, const std::string& at, std::optional<std::size_t> min, std::optional<std::size_t> max,
              F each) {
    check_array(j, at, min, max);
    std::vector<std::decay_t<decltype(each(j, at))>> out;
    out.reserve(j.size());
    for (std::size_t i = 0; i < j.size(); ++i) out.push_back(each(j[i], at + "[" + std::to_string(i) + "]"));
    return out;
}

template <class... F>
auto get_tuple(const json& j, const std::string& at, F... each) {
    check_array(j, at, sizeof...(F), sizeof...(F));
    std::size_t i = 0;
    const auto next = [&](auto& f) {
        const std::size_t k = i++;
        return f(j[k], at + "[" + std::to_string(k) + "]");
    };
    // Braces fix the order.
    return std::tuple<std::decay_t<decltype(each(j, at))>...>{next(each)...};
}

template <class F>
auto get_map(const json& j, const std::string& at, const char* key_pattern, F each) {
    check_object(j, at);
    std::map<std::string, std::decay_t<decltype(each(j, at))>> out;
    for (const auto& [k, v] : j.items()) {
        if (key_pattern != nullptr) get_text(json(k), at + ": the name", key_pattern);
        out.emplace(k, each(v, at + "." + k));
    }
    return out;
}

/// The first form that fits.
template <class R, class... F>
R get_union(const json& j, const std::string& at, F... each) {
    std::optional<R> out;
    std::string why;
    const auto attempt = [&](auto& f) {
        if (out) return;
        try {
            if constexpr (requires { R(std::in_place_type<std::decay_t<decltype(f(j, at))>>, f(j, at)); })
                out.emplace(std::in_place_type<std::decay_t<decltype(f(j, at))>>, f(j, at));
            else
                out.emplace(f(j, at));
        } catch (const Error& e) {
            why += (why.empty() ? "" : "; or ") + e.message();
        }
    };
    (attempt(each), ...);
    if (!out) bad(at, "fits no form: " + why);
    return std::move(*out);
}

/// The fields of an object, by name.
class Fields {
public:
    Fields(const json& j, const std::string& at, std::initializer_list<const char*> names, bool closed);

    template <class T, class F>
    void need(const char* name, T& to, F read) const {
        const json* v = find(name);
        if (v == nullptr) bad(at_, std::string("the field ") + name + " is missing");
        to = read(*v, at_ + "." + name);
    }
    template <class T, class F>
    void maybe(const char* name, std::optional<T>& to, F read) const {
        if (const json* v = find(name); v != nullptr) to = read(*v, at_ + "." + name);
    }
    /// The fields without a name here.
    json rest() const;
    template <class T, class F>
    void rest(std::map<std::string, T>& to, F read) const {
        const json others = rest();
        for (const auto& [k, v] : others.items()) to.emplace(k, read(v, at_ + "." + k));
    }

private:
    const json* find(const char* name) const;

    const json& j_;
    const std::string& at_;
    /// The list itself ends with the constructor call.
    std::vector<const char*> names_;
};

// -------------------------------------------------------------- writing

template <class T>
struct Writer {
    static json write(const T& v) {
        if constexpr (requires { v.to_json(); }) return v.to_json();
        else return json(v);
    }
};

template <class T>
json write(const T& v) {
    return Writer<T>::write(v);
}

template <>
struct Writer<std::monostate> {
    static json write(std::monostate) { return nullptr; }
};
template <class T>
struct Writer<Box<T>> {
    static json write(const Box<T>& v) { return detail::write(*v); }
};
template <class T>
struct Writer<std::vector<T>> {
    static json write(const std::vector<T>& v) {
        json a = json::array();
        for (const auto& x : v) a.push_back(detail::write<T>(x));
        return a;
    }
};
template <class... T>
struct Writer<std::tuple<T...>> {
    static json write(const std::tuple<T...>& v) {
        json a = json::array();
        std::apply([&](const T&... x) { (a.push_back(detail::write(x)), ...); }, v);
        return a;
    }
};
template <class T>
struct Writer<std::map<std::string, T>> {
    static json write(const std::map<std::string, T>& v) {
        json o = json::object();
        for (const auto& [k, x] : v) o[k] = detail::write(x);
        return o;
    }
};
template <class... T>
struct Writer<std::variant<T...>> {
    static json write(const std::variant<T...>& v) {
        return std::visit([](const auto& x) { return detail::write(x); }, v);
    }
};

template <class T>
void put(json& o, const char* name, const T& v) {
    o[name] = write(v);
}
template <class T>
void put(json& o, const char* name, const std::optional<T>& v) {
    if (v) o[name] = write(*v);
}

}  // namespace detail
}  // namespace fem::msg
