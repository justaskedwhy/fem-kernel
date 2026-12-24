// Counts the allocations that a formulation makes while `eval_cells`, `eval_facets` or
// `eval_action` runs, for the warnings of dev mode (D-146). `fem_add_module` compiles this
// file into modules of the build types Debug and RelWithDebInfo, and never into others;
// FEM_SDK_COUNT_ALLOCS=OFF leaves it out there too.
//
// It replaces the global operator new and delete of the module. They do what those of the
// C++ library do: malloc, aligned_alloc and free, and every other form calls one of the
// base forms. The functions are weak, so a module that replaces some of them itself keeps
// its own, and hidden, so that they serve this module and nothing else in the process.
//
// What does not go through operator new is not seen: malloc in C code, and other threads
// that the module starts.
#include <cstddef>
#include <cstdlib>
#include <new>

#include <fem/allocs.hpp>

#define FEM_WEAK __attribute__((weak))
#define FEM_SITE const Site site(__builtin_return_address(0))

// <new> declares the functions with default visibility, and a definition cannot change that,
// but the assembler can.
#ifdef __APPLE__
#define FEM_HIDE(symbol) __asm__(".private_extern _" #symbol);
#else
#define FEM_HIDE(symbol) __asm__(".hidden " #symbol);
#endif
FEM_HIDE(_Znwm)                                 // new(size)
FEM_HIDE(_Znam)                                 // new[](size)
FEM_HIDE(_ZnwmRKSt9nothrow_t)                   // new(size, nothrow)
FEM_HIDE(_ZnamRKSt9nothrow_t)                   // new[](size, nothrow)
FEM_HIDE(_ZnwmSt11align_val_t)                  // new(size, align)
FEM_HIDE(_ZnamSt11align_val_t)                  // new[](size, align)
FEM_HIDE(_ZnwmSt11align_val_tRKSt9nothrow_t)    // new(size, align, nothrow)
FEM_HIDE(_ZnamSt11align_val_tRKSt9nothrow_t)    // new[](size, align, nothrow)
FEM_HIDE(_ZdlPv)                                // delete(p)
FEM_HIDE(_ZdaPv)                                // delete[](p)
FEM_HIDE(_ZdlPvm)                               // delete(p, size)
FEM_HIDE(_ZdaPvm)                               // delete[](p, size)
FEM_HIDE(_ZdlPvRKSt9nothrow_t)                  // delete(p, nothrow)
FEM_HIDE(_ZdaPvRKSt9nothrow_t)                  // delete[](p, nothrow)
FEM_HIDE(_ZdlPvSt11align_val_t)                 // delete(p, align)
FEM_HIDE(_ZdaPvSt11align_val_t)                 // delete[](p, align)
FEM_HIDE(_ZdlPvmSt11align_val_t)                // delete(p, size, align)
FEM_HIDE(_ZdaPvmSt11align_val_t)                // delete[](p, size, align)
FEM_HIDE(_ZdlPvSt11align_val_tRKSt9nothrow_t)   // delete(p, align, nothrow)
FEM_HIDE(_ZdaPvSt11align_val_tRKSt9nothrow_t)   // delete[](p, align, nothrow)

// Everything here is static; the name is for whoever looks into a module.
namespace fem_count_allocs {
namespace {

using fem::detail::AllocSite;

/// What one thread counts. Plain data: nothing here may allocate.
struct Counts {
    bool on;
    /// Who called the outermost form of operator new that runs.
    const void* caller;
    std::size_t used;
    AllocSite sites[fem::detail::alloc_sites];
};
constinit thread_local Counts counts{};

/// new[] calls new, and both are called from the module's code.
class Site {
public:
    explicit Site(const void* at) noexcept : outer_(counts.caller == nullptr) {
        if (outer_) counts.caller = at;
    }
    ~Site() {
        if (outer_) counts.caller = nullptr;
    }
    Site(const Site&) = delete;
    Site& operator=(const Site&) = delete;

private:
    bool outer_;
};

void count() noexcept {
    if (!counts.on) return;
    std::size_t i = 0;
    while (i < counts.used && counts.sites[i].caller != counts.caller) ++i;
    if (i == counts.used) {
        // The last place stands for all that have none of their own.
        if (counts.used == fem::detail::alloc_sites) i = counts.used - 1;
        else counts.sites[counts.used++] = {counts.caller, 0};
    }
    ++counts.sites[i].times;
}

template <class Get>
void* allocate(Get get) {
    for (;;) {
        if (void* p = get()) {
            count();
            return p;
        }
        const std::new_handler retry = std::get_new_handler();
        if (retry == nullptr) throw std::bad_alloc();
        retry();
    }
}

bool set(bool on) noexcept {
    const bool was = counts.on;
    counts.on = on;
    return was;
}

std::size_t take(AllocSite* to) noexcept {
    const std::size_t n = counts.used;
    for (std::size_t i = 0; i < n; ++i) to[i] = counts.sites[i];
    counts.used = 0;
    return n;
}

constexpr fem::detail::AllocCounter counter{set, take};
[[maybe_unused]] const bool registered = (fem::detail::alloc_counter = &counter, true);

}  // namespace
}  // namespace fem_count_allocs

using fem_count_allocs::allocate;
using fem_count_allocs::Site;

FEM_WEAK void* operator new(std::size_t n) {
    FEM_SITE;
    return allocate([n] { return std::malloc(n != 0 ? n : 1); });
}

FEM_WEAK void* operator new(std::size_t n, std::align_val_t align) {
    FEM_SITE;
    auto a = static_cast<std::size_t>(align);
    if (a < sizeof(void*)) a = sizeof(void*);
    // aligned_alloc wants a multiple of the alignment.
    const std::size_t whole = n != 0 ? (n + a - 1) & ~(a - 1) : a;
    if (whole < n) throw std::bad_alloc();
    return allocate([=] { return std::aligned_alloc(a, whole); });
}

FEM_WEAK void* operator new[](std::size_t n) {
    FEM_SITE;
    return ::operator new(n);
}

FEM_WEAK void* operator new[](std::size_t n, std::align_val_t align) {
    FEM_SITE;
    return ::operator new(n, align);
}

FEM_WEAK void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    FEM_SITE;
    try {
        return ::operator new(n);
    } catch (...) {
        return nullptr;
    }
}

FEM_WEAK void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    FEM_SITE;
    try {
        return ::operator new[](n);
    } catch (...) {
        return nullptr;
    }
}

FEM_WEAK void* operator new(std::size_t n, std::align_val_t align, const std::nothrow_t&) noexcept {
    FEM_SITE;
    try {
        return ::operator new(n, align);
    } catch (...) {
        return nullptr;
    }
}

FEM_WEAK void* operator new[](std::size_t n, std::align_val_t align, const std::nothrow_t&) noexcept {
    FEM_SITE;
    try {
        return ::operator new[](n, align);
    } catch (...) {
        return nullptr;
    }
}

FEM_WEAK void operator delete(void* p) noexcept { std::free(p); }
FEM_WEAK void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }

FEM_WEAK void operator delete[](void* p) noexcept { ::operator delete(p); }
FEM_WEAK void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
FEM_WEAK void operator delete[](void* p, std::size_t) noexcept { ::operator delete[](p); }
FEM_WEAK void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }
FEM_WEAK void operator delete[](void* p, const std::nothrow_t&) noexcept { ::operator delete[](p); }

FEM_WEAK void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
FEM_WEAK void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
FEM_WEAK void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete[](p, a); }
FEM_WEAK void operator delete(void* p, std::align_val_t a, const std::nothrow_t&) noexcept { ::operator delete(p, a); }
FEM_WEAK void operator delete[](void* p, std::align_val_t a, const std::nothrow_t&) noexcept {
    ::operator delete[](p, a);
}
