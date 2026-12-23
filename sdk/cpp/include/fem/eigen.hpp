#pragma once
/// Eigen on kernel memory. This header needs Eigen 3.4 or 5 on the include path; nothing
/// else in the SDK does.
///
///     auto x = fem::eigen::map(out.solution());      // writes into the kernel's memory
///     x = lu.solve(fem::eigen::map(in.rhs()));
///     auto A = fem::eigen::map(in.matrix());         // a sparse matrix, values not copied
///
/// A map points into the memory of an object or a call: use it while that lives.
#include <limits>
#include <memory>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <fem/codes.hpp>
#include <fem/pxf.hpp>

namespace fem::eigen {

template <class T>
using RowMajor = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// -------------------------------------------------------------- vectors

inline Eigen::Map<Eigen::VectorXd> map(std::span<double> v) {
    return {v.data(), static_cast<Eigen::Index>(v.size())};
}
inline Eigen::Map<const Eigen::VectorXd> map(std::span<const double> v) {
    return {v.data(), static_cast<Eigen::Index>(v.size())};
}
inline Eigen::Map<Eigen::VectorXd> map(const Buffer<double>& v) { return map(v.span()); }
inline Eigen::Map<const Eigen::VectorXd> map(const Vector& v) { return map(v.values()); }

/// A new kernel object with a copy of `v`.
inline Vector to_vector(const Eigen::Ref<const Eigen::VectorXd>& v, std::string unit = "1") {
    return Vector(std::vector<double>(v.data(), v.data() + v.size()), std::move(unit));
}

// -------------------------------------------------------- dense matrices

/// An array with two axes: rows, columns.
template <class T>
Eigen::Map<std::conditional_t<std::is_const_v<T>, const RowMajor<std::remove_const_t<T>>, RowMajor<T>>> map(
    const view<T, 2>& a) {
    return {a.data_handle(), static_cast<Eigen::Index>(a.extent(0)), static_cast<Eigen::Index>(a.extent(1))};
}
/// One matrix of a batch: `map(out.matrices(), c)`.
template <class T>
Eigen::Map<std::conditional_t<std::is_const_v<T>, const RowMajor<std::remove_const_t<T>>, RowMajor<T>>> map(
    const view<T, 3>& a, std::size_t c) {
    return {a.data_handle() + c * a.extent(1) * a.extent(2), static_cast<Eigen::Index>(a.extent(1)),
            static_cast<Eigen::Index>(a.extent(2))};
}
/// One matrix of a batch with a point index: `map(b.grad_basis(), c, q)`, a basis
/// function per row.
template <class T>
Eigen::Map<std::conditional_t<std::is_const_v<T>, const RowMajor<std::remove_const_t<T>>, RowMajor<T>>> map(
    const view<T, 4>& a, std::size_t c, std::size_t q) {
    return {a.data_handle() + (c * a.extent(1) + q) * a.extent(2) * a.extent(3),
            static_cast<Eigen::Index>(a.extent(2)), static_cast<Eigen::Index>(a.extent(3))};
}

// ------------------------------------------------------- sparse matrices

using SparseRowMajor = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;

namespace detail {
struct RowStarts {
    explicit RowStarts(const CsrMatrix& a) {
        const auto p = a.indptr();
        if (!p.empty() && p.back() > std::numeric_limits<int>::max())
            throw Error(codes::pxf::index_overflow,
                        "Eigen counts entries with 32-bit numbers; this matrix has " + std::to_string(p.back()));
        starts = std::make_shared<const std::vector<int>>(p.begin(), p.end());
    }
    std::shared_ptr<const std::vector<int>> starts;
};
}  // namespace detail

/// A kernel matrix as an Eigen matrix, by rows. Column numbers and values are the
/// kernel's memory; only the row starts are copied, because Eigen wants them as wide
/// as the column numbers.
class CsrMap : private detail::RowStarts, public Eigen::Map<const SparseRowMajor> {
public:
    explicit CsrMap(const CsrMatrix& a)
        : detail::RowStarts(a),
          Eigen::Map<const SparseRowMajor>(static_cast<Eigen::Index>(a.rows()), static_cast<Eigen::Index>(a.cols()),
                                           static_cast<Eigen::Index>(a.nnz()), starts->data(), a.indices().data(),
                                           a.data().data()) {}
};

inline CsrMap map(const CsrMatrix& a) { return CsrMap(a); }
/// The matrix of a port that takes several types, such as `matrix` of `linalg`.
inline CsrMap map(const Object& a) { return CsrMap(CsrMatrix(a)); }

/// A copy by columns, as Eigen's direct solvers want it.
inline Eigen::SparseMatrix<double> to_sparse(const CsrMatrix& a) {
    Eigen::SparseMatrix<double> m = map(a);
    m.makeCompressed();
    return m;
}
inline Eigen::SparseMatrix<double> to_sparse(const Object& a) { return to_sparse(CsrMatrix(a)); }

/// A new kernel object with a copy of `m`.
template <class Derived>
CsrMatrix to_csr(const Eigen::SparseMatrixBase<Derived>& m, std::string unit = "1", bool symmetric = false) {
    SparseRowMajor a = m;
    a.makeCompressed();
    const auto n = static_cast<std::size_t>(a.nonZeros());
    return CsrMatrix::build(
        static_cast<std::size_t>(a.rows()), static_cast<std::size_t>(a.cols()),
        std::vector<std::int64_t>(a.outerIndexPtr(), a.outerIndexPtr() + a.rows() + 1),
        std::vector<std::int32_t>(a.innerIndexPtr(), a.innerIndexPtr() + n),
        Array(std::vector<double>(a.valuePtr(), a.valuePtr() + n), std::move(unit)), symmetric);
}

}  // namespace fem::eigen
