#pragma once
/// Units, by the kernel's own rules (D-109). A unit is a label that must match,
/// never a conversion (D-015): nothing rescales a value.
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fem_units.h>

#include <fem/error.hpp>

namespace fem {

/// A unit: dimension and exact scale. `Unit("N/m^2") == Unit("Pa")`.
class Unit {
public:
    Unit() : u_(fem_unit_one()) {}
    /// Reads a unit such as `kg*m^-1*s^-2`.
    explicit Unit(std::string_view text);

    std::string text() const;
    bool dimensionless() const;
    const fem_unit& raw() const noexcept { return u_; }

    Unit operator*(const Unit& b) const;
    Unit operator/(const Unit& b) const;
    Unit pow(int n) const;
    bool operator==(const Unit& b) const {
        return fem_unit_check(u_, b.u_) == FEM_UNITS_MATCH;
    }

private:
    friend class UnitTable;
    explicit Unit(const fem_unit& u) : u_(u) {}
    fem_unit u_;
};

/// The built-in units plus aliases, as in `[units.aliases]`.
class UnitTable {
public:
    explicit UnitTable(const std::vector<std::pair<std::string, std::string>>& aliases = {});
    /// The same from a list in braces, which GCC 10 finds ambiguous without this.
    explicit UnitTable(std::initializer_list<std::pair<std::string, std::string>> aliases)
        : UnitTable(std::vector(aliases)) {}
    Unit parse(std::string_view text) const;

private:
    std::shared_ptr<const fem_unit_table> table_;
};

/// Throws `units.mismatch` when the two units differ, and says by how much.
void check_units(const Unit& expected, const Unit& found, std::string_view what = "value");

/// A number with a unit, as in params and problem files: `Quantity("200e9 Pa")`.
struct Quantity {
    double value = 0.0;
    std::string unit = "1";

    Quantity() = default;
    Quantity(double v, std::string u) : value(v), unit(std::move(u)) {}
    explicit Quantity(std::string_view text, std::string_view default_unit = "1");

    std::string text() const;
    /// The number, after checking that it is given in `u`.
    double in(std::string_view u, std::string_view what = "value") const;
    bool operator==(const Quantity& b) const;
};

}  // namespace fem
