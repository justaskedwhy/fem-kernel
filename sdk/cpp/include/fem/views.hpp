#pragma once
/// N-dimensional views. PXF arrays are row-major and 0-based, so a view is the
/// kernel's memory as it is.
///
/// `a(i, j)` works everywhere; `a[i, j]` too with a C++23 compiler. A Debug build
/// (without NDEBUG) checks every index; a Release build does not.
#include <array>
#include <cstddef>
#include <span>
#include <type_traits>

#ifndef MDSPAN_USE_PAREN_OPERATOR
#define MDSPAN_USE_PAREN_OPERATOR 1
#endif
#include <experimental/mdspan>

namespace fem {

namespace detail {
/// Throws `pxf.index_range`: "index 3 on axis 1, which has 2 entries".
[[noreturn]] void bad_index(long long i, std::size_t axis, std::size_t extent);
}  // namespace detail

/// `layout_right` that checks the indices in a Debug build. It is the same type in
/// every build, so that a Debug module links with a Release SDK.
struct row_major {
    template <class Extents>
    class mapping {
    public:
        using extents_type = Extents;
        using index_type = typename Extents::index_type;
        using size_type = typename Extents::size_type;
        using rank_type = typename Extents::rank_type;
        using layout_type = row_major;
        using plain = std::experimental::layout_right::mapping<Extents>;

        constexpr mapping() noexcept = default;
        constexpr mapping(const Extents& e) noexcept : at_(e) {}
        template <class Other>
            requires std::is_constructible_v<Extents, Other>
        constexpr explicit(!std::is_convertible_v<Other, Extents>) mapping(const mapping<Other>& m) noexcept
            : at_(Extents(m.extents())) {}
        /// For code that wants a `layout_right`.
        constexpr operator plain() const noexcept { return at_; }

        constexpr const Extents& extents() const noexcept { return at_.extents(); }
        constexpr index_type required_span_size() const noexcept { return at_.required_span_size(); }
        constexpr index_type stride(rank_type r) const noexcept
            requires(Extents::rank() > 0)
        {
            return at_.stride(r);
        }

        // Always inline: the linker must not take the version of another build.
        template <class... I>
            requires(sizeof...(I) == Extents::rank())
        [[gnu::always_inline]] constexpr index_type operator()(I... i) const {
#ifndef NDEBUG
            rank_type axis = 0;
            ((in_range(i, extents().extent(axis)) ? void(++axis)
                                                 : detail::bad_index(static_cast<long long>(i), axis, extents().extent(axis))),
             ...);
#endif
            return at_(i...);
        }

        static constexpr bool is_always_unique() noexcept { return true; }
        static constexpr bool is_always_exhaustive() noexcept { return true; }
        static constexpr bool is_always_strided() noexcept { return true; }
        static constexpr bool is_unique() noexcept { return true; }
        static constexpr bool is_exhaustive() noexcept { return true; }
        static constexpr bool is_strided() noexcept { return true; }

        template <class Other>
        friend constexpr bool operator==(const mapping& a, const mapping<Other>& b) noexcept {
            return a.extents() == b.extents();
        }

    private:
        template <class I>
        [[gnu::always_inline]] static constexpr bool in_range(I i, index_type n) noexcept {
            if constexpr (std::is_signed_v<I>)
                if (i < 0) return false;
            return static_cast<index_type>(i) < n;
        }

        plain at_;
    };
};

/// An N-dimensional row-major view.
template <class T, std::size_t N>
using view = std::experimental::mdspan<T, std::experimental::dextents<std::size_t, N>, row_major>;

}  // namespace fem
