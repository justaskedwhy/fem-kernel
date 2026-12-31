#pragma once
/// Formulations: element matrices and vectors, computed for a batch of cells.
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <fem/interfaces/formulation.hpp>

namespace fem {

/// A batch of cells of one type, with everything at the quadrature points.
///
/// Index order: cell, quadrature point, local dof, component. A field with
/// `block_size() > 1` (a displacement) has one basis for all its components; its
/// local dof `i`, component `c` has the row `i * block_size() + c`.
///
/// Use a batch from one thread: some arrays are computed when first asked for.
class CellBatch : public Object {
public:
    explicit CellBatch(Object o);

    std::size_t ncells() const noexcept { return ncells_; }
    std::size_t nqp() const noexcept { return nqp_; }
    /// Basis functions of the test field.
    std::size_t nbasis() const { return test().nbasis; }
    std::size_t nbasis(std::string_view field) const { return argument(field).nbasis; }
    /// Has a new name: `nbasis`.
    template <class T = void>
    std::size_t ndofs(std::string_view = {}) const {
        static_assert(sizeof(T*) == 0, "ndofs() is called nbasis() now: it counts basis functions");
        return 0;
    }
    std::size_t block_size() const { return test().block; }
    std::size_t block_size(std::string_view field) const { return argument(field).block; }
    /// Rows and columns of an element matrix.
    std::size_t nrows() const { return test().nbasis * test().block; }
    std::size_t ncols() const { return trial().nbasis * trial().block; }
    /// Dimension of the cells and of the space around them.
    std::size_t dim() const noexcept { return dim_; }
    std::size_t gdim() const noexcept { return gdim_; }
    double time() const { return meta().value("time", 0.0); }
    /// The time from the last accepted solution, whose values `qp_state` has, to `time()`:
    /// the size of the step, or its part up to a stage. Nothing in a problem without `[time]`.
    std::optional<double> dt() const { return number<double>("dt"); }
    /// The number of the step, from 0; a step that is tried again keeps it.
    std::optional<std::int64_t> step() const { return number<std::int64_t>("step"); }
    /// The term of the equation the kernel wants: `dt2`, `dt`, `linear` or `rest`.
    std::string term() const { return meta().value("term", "rest"); }
    std::string cell_type() const { return meta().value("cell_type", ""); }
    /// Names of the test and trial fields; the test field again when there is no
    /// trial field.
    const std::string& test_field() const { return test().field; }
    const std::string& trial_field() const { return trial().field; }

    /// Numbers of the cells in the mesh; empty when the kernel did not give them.
    std::span<const std::int32_t> cells() const;
    /// Quadrature weight times |det J|: [cell][qp].
    view<const double, 2> weights_detj() const;
    /// The quadrature points: [cell][qp][gdim].
    view<const double, 3> qp_coords() const { return at("x").view<double, 3>(); }
    /// Inverse of the Jacobian: [cell][qp][dim][gdim].
    view<const double, 4> jinv() const { return at("jinv").view<double, 4>(); }

    /// Basis functions: [qp][dof], the same in every cell.
    view<const double, 2> basis() const { return basis(test().field); }
    view<const double, 2> basis(std::string_view field) const;
    /// Their derivatives in x, y, z: [cell][qp][dof][gdim].
    view<const double, 4> grad_basis() const { return grad_basis(test().field); }
    view<const double, 4> grad_basis(std::string_view field) const;

    /// Values of a coefficient, as [cell][qp][component], and their derivatives, as
    /// [cell][qp][component][gdim].
    view<const double, 3> coefficient(std::string_view name) const;
    view<const double, 4> grad_coefficient(std::string_view name) const;

    /// What the module keeps at the quadrature points (`[[storage]]`, kind `qp_state`), as
    /// of the last accepted solution: [cell][qp][component].
    view<const double, 3> qp_state(std::string_view name) const;

protected:
    struct Argument {
        std::string field;
        std::size_t nbasis = 0;
        std::size_t block = 1;
    };
    const Argument& test() const;
    const Argument& trial() const;
    const Argument& argument(std::string_view field) const;
    /// Gradients in x from reference gradients at `prefix`, kept under `key`.
    view<const double, 4> gradients(const std::string& key, const Array& derivs, const Array& jinv) const;
    CellBatch(Object o, std::string_view type);

private:
    std::vector<Argument> arguments_;
    std::size_t test_ = 0, trial_ = 0;
    std::size_t ncells_ = 0, nqp_ = 0, dim_ = 0, gdim_ = 0;
    /// Arrays computed on demand.
    mutable std::map<std::string, std::vector<double>> computed_;

    template <class T>
    std::optional<T> number(const char* key) const {
        const auto i = meta().find(key);
        return i == meta().end() ? std::nullopt : std::optional<T>(i->template get<T>());
    }
};

/// A batch of facets. The arrays of `CellBatch` belong to the cell on the '+' side.
/// Between two cells, the rows and columns of `LocalOut` are the dofs of the '+' cell
/// and then those of the '-' cell.
class FacetBatch : public CellBatch {
public:
    explicit FacetBatch(Object o);

    /// Between two cells; otherwise on the boundary.
    bool interior() const { return meta().value("interior", has("minus/cells")); }
    std::span<const std::int32_t> facets() const { return at("facets").span<std::int32_t>(); }
    /// The unit normal, out of the '+' cell: [facet][qp][gdim].
    view<const double, 3> normal() const { return at("normal").view<double, 3>(); }
    /// Size of each facet's cell.
    std::span<const double> h() const { return at("h").span<double>(); }
    std::span<const double> minus_h() const { return at("minus/h").span<double>(); }

    view<const double, 2> minus_basis() const { return minus_basis(test_field()); }
    view<const double, 2> minus_basis(std::string_view field) const;
    view<const double, 4> minus_grad_basis() const { return minus_grad_basis(test_field()); }
    view<const double, 4> minus_grad_basis(std::string_view field) const;
};

/// Where element matrices and vectors go. Asked for the first time, they are zero.
class LocalOut {
public:
    enum class Kind { any, matrix, vector, scalar, state };

    /// Memory for `kind`, of the kernel, or of its own when `into` is empty.
    LocalOut(std::size_t cells, std::size_t rows, std::size_t cols, Kind kind = Kind::any, std::span<double> into = {});

    /// Element matrices: [cell][test dof][trial dof].
    view<double, 3> matrices(std::string_view unit = "1");
    /// Element vectors: [cell][test dof].
    view<double, 2> vectors(std::string_view unit = "1");
    /// One number per cell, for functionals.
    std::span<double> scalars();
    /// The new values of a `qp_state` field of the module: [cell][qp][component]. They
    /// start as the old ones; a field not asked for here keeps them.
    view<double, 3> state(std::string_view name);

    /// Whether the kernel wants them now; computing what it does not want is
    /// allowed, but wasted.
    bool wants_matrices() const noexcept { return kind_ == Kind::any || kind_ == Kind::matrix; }
    bool wants_vectors() const noexcept { return kind_ == Kind::any || kind_ == Kind::vector; }
    /// Once for each accepted solution, and never for an iteration or a rejected step.
    bool wants_state() const noexcept { return kind_ == Kind::state; }

    /// What was asked for, as arrays; null otherwise.
    const Array* matrix_array() const noexcept { return m_.used ? &m_.array : nullptr; }
    const Array* vector_array() const noexcept { return v_.used ? &v_.array : nullptr; }
    /// The new values by field.
    std::map<std::string, Array> state_arrays() const;

    /// Where the memory comes from, instead of the heap.
    std::function<std::span<double>(std::size_t, const std::string&)> allocate;
    /// Where the old values of `state` come from.
    const CellBatch* batch = nullptr;

private:
    struct Part {
        bool used = false;
        std::span<double> data;
        std::vector<double> own;
        Array array;
    };
    std::span<double> part(Part& p, Kind kind, std::vector<std::size_t> shape, std::string_view unit);

    std::size_t cells_, rows_, cols_;
    Kind kind_;
    std::span<double> into_;
    Part m_, v_, s_;
    std::map<std::string, Part> state_;
};

/// The base of formulation modules.
///
///     struct Diffusion : fem::Formulation {
///         void eval_cells(fem::Ctx&, const fem::CellBatch& b, fem::LocalOut& out) const override {
///             auto K = out.matrices();
///             ...
///         }
///     };
///
/// The `eval_*` functions are const, because the kernel may call them from several
/// threads at once: write to `out` and to `ctx.scratch`, never to the module.
class Formulation : public Module {
public:
    /// Integrals over cells. Required.
    virtual void eval_cells(Ctx& ctx, const CellBatch& batch, LocalOut& out) const = 0;
    /// Integrals over facets. Optional.
    virtual void eval_facets(Ctx& ctx, const FacetBatch& batch, LocalOut& out) const;
    /// The element matrices times `u`, without making them; `u` holds the trial dofs
    /// cell by cell. Optional.
    virtual void eval_action(Ctx& ctx, const CellBatch& batch, std::span<const double> u, LocalOut& out) const;

    const InterfaceSpec& interface() const final { return formulation::spec(); }
    json dispatch(Ctx& ctx, const std::string& operation, const json& params) final;
    /// `kernel.eval`: one batch in plain arrays (D-030).
    json raw(Ctx& ctx, const std::string& method, const json& params) final;

    /// The operations that `X` has a function for.
    template <class X>
    static std::vector<std::string> implemented() {
        std::vector<std::string> v{"local"};
        if constexpr (requires { &X::eval_facets; }) {
            if (!std::is_same_v<decltype(&X::eval_facets), decltype(&Formulation::eval_facets)>)
                v.emplace_back("local_facets");
        } else {
            v.emplace_back("local_facets");
        }
        if constexpr (requires { &X::eval_action; }) {
            if (!std::is_same_v<decltype(&X::eval_action), decltype(&Formulation::eval_action)>) v.emplace_back("action");
        } else {
            v.emplace_back("action");
        }
        return v;
    }
};

}  // namespace fem
