#pragma once
#include <functional>
#include <string>

namespace fem::testing {

/// The value of a point expression, as the kernel reads them for `core.form.eval`:
/// numbers, names, `+ - * / ^`, parentheses and a few functions (D-104). `name` gives
/// the value of a name, or nothing when there is none.
double evaluate(const std::string& text, const std::function<const double*(const std::string&)>& name);

}  // namespace fem::testing
