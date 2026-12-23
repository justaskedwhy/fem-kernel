#pragma once
#include <string_view>

namespace fem {

/// SDK 1.x speaks message schemas 1.x.
inline constexpr std::string_view sdk_version = "1.0.0-dev";
/// The kernel API the SDK is written for.
inline constexpr std::string_view kernel_api = "1.0";

}  // namespace fem
