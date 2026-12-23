#pragma once
/// N-dimensional views. PXF arrays are row-major and 0-based, so a view is the
/// kernel's memory as it is.
///
/// `a(i, j)` works everywhere; `a[i, j]` too with a C++23 compiler.
#include <array>
#include <cstddef>
#include <span>

#ifndef MDSPAN_USE_PAREN_OPERATOR
#define MDSPAN_USE_PAREN_OPERATOR 1
#endif
#include <experimental/mdspan>

namespace fem {

/// An N-dimensional row-major view.
template <class T, std::size_t N>
using view =
    std::experimental::mdspan<T, std::experimental::dextents<std::size_t, N>, std::experimental::layout_right>;

}  // namespace fem
