#pragma once
/// PETSc on kernel memory. This header needs PETSc 3.17 or newer with real, double
/// scalars; nothing else in the SDK does. One process only (D-004).
///
///     fem::petsc::initialize();
///     fem::petsc::Matrix A(in.matrix());
///     fem::petsc::Vector b(in.rhs().values()), x(out.solution());
///     fem::petsc::check(KSPSetOperators(ksp, A, A));
///     fem::petsc::check(KSPSolve(ksp, b, x));
///
/// The wrappers point into the memory of an object or a call: use them while that lives.
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <petscksp.h>

#include <fem/codes.hpp>
#include <fem/pxf.hpp>

namespace fem::petsc {

static_assert(std::is_same_v<PetscScalar, double>, "fem/petsc.hpp needs a PETSc with real, double scalars");

/// Turns a PETSc error code into a `fem::Error`.
inline void check(PetscErrorCode e) {
    if (static_cast<int>(e) == 0) return;
    const char* text = nullptr;
    (void)PetscErrorMessage(e, &text, nullptr);
    throw Error(codes::module::unhandled_exception,
                "PETSc error " + std::to_string(static_cast<int>(e)) + ": " + (text != nullptr ? text : "unknown"));
}

/// Starts PETSc once per process, without its signal handlers: in tier T2 the process
/// is the kernel's. Call it in `configure`. PETSc then stays until the process ends.
inline void initialize() {
    static const bool once = [] {
        PetscBool done = PETSC_FALSE;
        check(PetscInitialized(&done));
        if (done == PETSC_FALSE) {
            check(PetscInitializeNoArguments());
            check(PetscPopSignalHandler());
        }
        return true;
    }();
    (void)once;
}

/// A sequential `Vec` over memory of the kernel. Do not write to one made from const values.
class Vector {
public:
    explicit Vector(std::span<double> v) : Vector(std::span<const double>(v)) {}
    explicit Vector(std::span<const double> v) {
        check(VecCreateSeqWithArray(PETSC_COMM_SELF, 1, static_cast<PetscInt>(v.size()), v.data(), &v_));
    }
    ~Vector() { (void)VecDestroy(&v_); }
    Vector(Vector&& o) noexcept : v_(std::exchange(o.v_, nullptr)) {}
    Vector(const Vector&) = delete;
    Vector& operator=(const Vector&) = delete;
    operator Vec() const noexcept { return v_; }

private:
    Vec v_ = nullptr;
};

/// A sequential AIJ `Mat` over the values of a kernel matrix. The row starts are copied,
/// and the column numbers too when PETSc was built with 64-bit indices. Read-only.
class Matrix {
public:
    explicit Matrix(const Object& a) : Matrix(CsrMatrix(a)) {}
    explicit Matrix(const CsrMatrix& a) {
        const auto p = a.indptr();
        const auto j = a.indices();
        if (!p.empty() && p.back() > PETSC_MAX_INT)
            throw Error(codes::pxf::index_overflow, "this PETSc cannot count " + std::to_string(p.back()) + " entries");
        starts_.assign(p.begin(), p.end());
        PetscInt* columns = nullptr;
        if constexpr (sizeof(PetscInt) == sizeof(std::int32_t)) {
            columns = const_cast<PetscInt*>(reinterpret_cast<const PetscInt*>(j.data()));
        } else {
            columns_.assign(j.begin(), j.end());
            columns = columns_.data();
        }
        check(MatCreateSeqAIJWithArrays(PETSC_COMM_SELF, static_cast<PetscInt>(a.rows()), static_cast<PetscInt>(a.cols()),
                                        starts_.data(), columns, const_cast<double*>(a.data().data()), &m_));
    }
    ~Matrix() { (void)MatDestroy(&m_); }
    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;
    operator Mat() const noexcept { return m_; }

private:
    std::vector<PetscInt> starts_, columns_;
    Mat m_ = nullptr;
};

}  // namespace fem::petsc
