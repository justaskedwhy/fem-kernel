#pragma once
/// How the SDK and `count_allocs.cpp`, which dev builds of a module have on top, count the
/// allocations of a formulation's hot path (D-146). Not for modules to use.
#include <cstddef>

namespace fem::detail {

/// Allocations from one place in the code.
struct AllocSite {
    /// The address that operator new returns to.
    const void* caller;
    std::size_t times;
};

/// Places that are told apart in one call.
inline constexpr std::size_t alloc_sites = 16;

struct AllocCounter {
    /// Whether this thread counts from now on; gives what it was.
    bool (*set)(bool on) noexcept;
    /// What this thread has counted; starts again from nothing. Room for `alloc_sites`.
    std::size_t (*take)(AllocSite* to) noexcept;
};

/// Null in release builds.
inline constinit const AllocCounter* alloc_counter = nullptr;

/// Around the SDK's own allocations, which a module cannot help.
class Uncounted {
public:
    Uncounted() noexcept : was_(alloc_counter != nullptr && alloc_counter->set(false)) {}
    ~Uncounted() {
        if (was_) alloc_counter->set(true);
    }
    Uncounted(const Uncounted&) = delete;
    Uncounted& operator=(const Uncounted&) = delete;

private:
    bool was_;
};

}  // namespace fem::detail
