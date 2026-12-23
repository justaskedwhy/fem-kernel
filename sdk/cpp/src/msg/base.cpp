#include <fem/codes.hpp>
#include <fem/msg/base.hpp>

#include <regex>

namespace fem::msg::detail {

namespace {

const std::regex& compiled(const char* pattern) {
    thread_local std::map<const void*, std::regex> all;
    auto i = all.find(pattern);
    if (i == all.end()) i = all.emplace(pattern, std::regex(pattern, std::regex::ECMAScript)).first;
    return i->second;
}

std::string shown(const json& j) {
    std::string s = j.dump(-1, ' ', false, json::error_handler_t::replace);
    return s.size() > 60 ? s.substr(0, 57) + "..." : s;
}

template <class T>
T in_range(T v, const std::string& at, std::optional<T> min, std::optional<T> max) {
    if (min && v < *min) bad(at, shown(v) + " is below " + shown(*min));
    if (max && v > *max) bad(at, shown(v) + " is above " + shown(*max));
    return v;
}

}  // namespace

void bad(const std::string& at, const std::string& why) { throw Error(codes::schema::invalid, at + ": " + why); }

const json& get_any(const json& j, const std::string&) { return j; }

bool get_bool(const json& j, const std::string& at) {
    if (!j.is_boolean()) bad(at, shown(j) + " is not true or false");
    return j.get<bool>();
}

std::monostate get_null(const json& j, const std::string& at) {
    if (!j.is_null()) bad(at, shown(j) + " is not null");
    return {};
}

std::int64_t get_int(const json& j, const std::string& at, std::optional<std::int64_t> min,
                     std::optional<std::int64_t> max) {
    if (!j.is_number_integer()) bad(at, shown(j) + " is not a whole number");
    return in_range(j.get<std::int64_t>(), at, min, max);
}

double get_number(const json& j, const std::string& at, std::optional<double> min, std::optional<double> max) {
    if (!j.is_number()) bad(at, shown(j) + " is not a number");
    return in_range(j.get<double>(), at, min, max);
}

std::string get_text(const json& j, const std::string& at, const char* pattern) {
    if (!j.is_string()) bad(at, shown(j) + " is not a text");
    auto s = j.get<std::string>();
    if (pattern != nullptr && !std::regex_search(s, compiled(pattern)))
        bad(at, shown(j) + " does not have the form " + pattern);
    return s;
}

std::string get_choice(const json& j, const std::string& at, std::initializer_list<const char*> choices) {
    std::string have;
    if (j.is_string())
        for (const char* c : choices)
            if (j.get_ref<const std::string&>() == c) return c;
    for (const char* c : choices) have += (have.empty() ? "" : ", ") + std::string(c);
    bad(at, shown(j) + " is not one of: " + have);
}

void check_array(const json& j, const std::string& at, std::optional<std::size_t> min, std::optional<std::size_t> max) {
    if (!j.is_array()) bad(at, shown(j) + " is not a list");
    if (min && j.size() < *min) bad(at, "needs at least " + std::to_string(*min) + " entries");
    if (max && j.size() > *max) bad(at, "has room for " + std::to_string(*max) + " entries");
}

void check_object(const json& j, const std::string& at) {
    if (!j.is_object()) bad(at, shown(j) + " is not an object");
}

Fields::Fields(const json& j, const std::string& at, std::initializer_list<const char*> names, bool closed)
    : j_(j), at_(at), names_(names) {
    check_object(j, at);
    if (!closed) return;
    const json others = rest();
    if (others.empty()) return;
    std::string have;
    for (const char* n : names) have += (have.empty() ? "" : ", ") + std::string(n);
    bad(at, "unknown field " + others.begin().key() + "; the fields are: " + have);
}

const json* Fields::find(const char* name) const {
    const auto i = j_.find(name);
    return i == j_.end() ? nullptr : &*i;
}

json Fields::rest() const {
    json o = json::object();
    for (const auto& [k, v] : j_.items()) {
        bool known = false;
        for (const char* n : names_) known = known || k == n;
        if (!known) o[k] = v;
    }
    return o;
}

}  // namespace fem::msg::detail
