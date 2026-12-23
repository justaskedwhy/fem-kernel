#include <fem/codes.hpp>
#include <fem/units.hpp>

#include <cstdio>
#include <cstdlib>

namespace fem {

namespace {

[[noreturn]] void fail(const fem_units_error& e) {
    const Code* c = codes::find(e.code);
    throw Error(c != nullptr ? *c : codes::units::syntax, e.message);
}

std::string read(auto&& write) {
    std::string s(write(nullptr, 0), '\0');
    write(s.data(), s.size() + 1);
    return s;
}

}  // namespace

Unit::Unit(std::string_view text) {
    fem_units_error e{};
    if (fem_unit_parse(nullptr, text.data(), text.size(), &u_, &e) != FEM_UNITS_OK) fail(e);
}

std::string Unit::text() const {
    return read([&](char* buf, std::size_t n) { return fem_unit_text(u_, buf, n); });
}

bool Unit::dimensionless() const {
    for (auto d : u_.dim)
        if (d != 0) return false;
    return true;
}

Unit Unit::operator*(const Unit& b) const {
    Unit r;
    fem_units_error e{};
    if (fem_unit_mul(u_, b.u_, &r.u_, &e) != FEM_UNITS_OK) fail(e);
    return r;
}

Unit Unit::operator/(const Unit& b) const {
    Unit r;
    fem_units_error e{};
    if (fem_unit_div(u_, b.u_, &r.u_, &e) != FEM_UNITS_OK) fail(e);
    return r;
}

Unit Unit::pow(int n) const {
    if (n < -128 || n > 127) throw Error(codes::units::overflow, "the exponent is too large");
    Unit r;
    fem_units_error e{};
    if (fem_unit_pow(u_, static_cast<std::int8_t>(n), &r.u_, &e) != FEM_UNITS_OK) fail(e);
    return r;
}

UnitTable::UnitTable(const std::vector<std::pair<std::string, std::string>>& aliases) {
    std::vector<const char*> names, definitions;
    for (const auto& [n, d] : aliases) {
        names.push_back(n.c_str());
        definitions.push_back(d.c_str());
    }
    fem_unit_table* t = nullptr;
    fem_units_error e{};
    if (fem_unit_table_new(names.data(), definitions.data(), names.size(), &t, &e) != FEM_UNITS_OK)
        fail(e);
    table_ = std::shared_ptr<const fem_unit_table>(
        t, [](const fem_unit_table* p) { fem_unit_table_free(const_cast<fem_unit_table*>(p)); });
}

Unit UnitTable::parse(std::string_view text) const {
    Unit r;
    fem_units_error e{};
    if (fem_unit_parse(table_.get(), text.data(), text.size(), &r.u_, &e) != FEM_UNITS_OK) fail(e);
    return r;
}

void check_units(const Unit& expected, const Unit& found, std::string_view what) {
    if (expected == found) return;
    throw Error(codes::units::mismatch,
                std::string(what) + ": " + read([&](char* buf, std::size_t n) {
                    return fem_unit_hint(expected.raw(), found.raw(), buf, n);
                }));
}

Quantity::Quantity(std::string_view text, std::string_view default_unit) {
    const std::string s(text);
    char* end = nullptr;
    value = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || (*end != '\0' && *end != ' '))
        throw Error(codes::units::syntax,
                    "\"" + s + "\" is not a number with a unit, such as \"1e-3 K\"");
    while (*end == ' ') ++end;
    unit = *end == '\0' ? std::string(default_unit) : std::string(end);
    while (!unit.empty() && unit.back() == ' ') unit.pop_back();
    Unit{unit};  // must be one
}

std::string Quantity::text() const {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.17g", value);
    return std::string(buf) + " " + unit;
}

double Quantity::in(std::string_view u, std::string_view what) const {
    check_units(Unit(u), Unit(unit), what);
    return value;
}

bool Quantity::operator==(const Quantity& b) const {
    return value == b.value && Unit(unit) == Unit(b.unit);
}

}  // namespace fem
