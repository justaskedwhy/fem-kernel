#pragma once
#include <string>

#include <fem/json.hpp>

namespace fem::msg {

/// Checks the params, the result, or both of a core service; throws `schema.invalid`.
/// False when there is no such service.
bool check_service(const std::string& name, const json* params, const json* result);

}  // namespace fem::msg
