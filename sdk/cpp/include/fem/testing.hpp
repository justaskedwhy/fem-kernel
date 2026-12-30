#pragma once
/// Unit tests for modules without the kernel.
///
///     #include <fem/testing.hpp>
///
///     FEM_TEST(solves) {
///         fem::testing::FakeKernel k(FEM_MODULE_FILE);
///         ...
///         FEM_CHECK(x[0] == 1.0);
///     }
///     FEM_TEST_MAIN
///
/// The checks throw `Failure`, so they also work inside GoogleTest or Catch2.
#include <array>
#include <complex>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <fem/formulation.hpp>
#include <fem/pxf.hpp>
#include <fem/wire.hpp>

namespace fem::testing {

// --------------------------------------------------------------- checks

/// A check that did not hold.
class Failure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// A message of the module that the kernel would not accept.
class ProtocolError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Compares with a tolerance relative to the largest expected value (or 1, when all
/// are smaller); says which entry is worst.
void near(std::span<const double> found, std::span<const double> expected, double tolerance);
void near(const std::vector<double>& found, const std::vector<double>& expected, double tolerance);
void near(const Array& found, std::span<const double> expected, double tolerance);
void near(double found, double expected, double tolerance);

namespace detail {
void check(bool ok, const char* text, const char* file, int line);
void check_error(const std::function<void()>& f, std::string_view code, const char* file, int line);
struct Registration {
    Registration(const char* name, void (*run)());
};
/// Where `reference` finds the kernel's evaluator; `fem_add_module_test` says it.
struct ReferenceLibrary {
    explicit ReferenceLibrary(const char* path);
};
#ifdef FEM_REFERENCE_LIBRARY
static const ReferenceLibrary reference_library{FEM_REFERENCE_LIBRARY};
#endif
/// The manifest of the module under test, from the same place.
struct ManifestFile {
    explicit ManifestFile(const char* path);
};
#ifdef FEM_MODULE_MANIFEST
static const ManifestFile manifest_file{FEM_MODULE_MANIFEST};
#endif
/// Runs the tests whose name contains an argument, or all.
int run(int argc, char** argv);
}  // namespace detail

/// Ends a test that does not apply here; it counts as passed, and the reason is shown.
[[noreturn]] void skip(const std::string& why);

// -------------------------------------------------------------- systems

/// A dense square matrix, by rows.
struct Matrix {
    std::size_t n = 0;
    std::vector<double> a;

    Matrix() = default;
    explicit Matrix(std::size_t n) : n(n), a(n * n, 0.0) {}
    Matrix(std::initializer_list<std::initializer_list<double>> rows);
    double& operator()(std::size_t i, std::size_t j) { return a[i * n + j]; }
    double operator()(std::size_t i, std::size_t j) const { return a[i * n + j]; }

    static Matrix identity(std::size_t n);
    static Matrix from(const CsrMatrix& m);
    CsrMatrix csr(const std::string& unit = "1") const;
    std::vector<double> times(std::span<const double> x) const;
    /// Solves A x = b; `linalg.singular` when it cannot.
    std::vector<double> solve(std::vector<double> b) const;
};

/// The equations a FakeKernel assembles: `M u'' + C u' + K u + rhs(t, u) = 0`, or with
/// a first derivative only `M u' + K u + rhs(t, u) = 0` (D-033).
struct System {
    using Values = std::vector<double>;

    /// Order of the time derivative = matrix; order 0 is the stiffness.
    std::map<double, Matrix> matrices;
    std::function<Values(double t, const Values& u)> rhs{};
    /// d rhs / d u; empty when rhs does not depend on u.
    std::function<Matrix(double t, const Values& u)> jacobian{};
    /// Constrained dof = its value over time.
    std::map<std::size_t, std::function<double(double t)>> constraints{};
    /// The solution, when it is known.
    std::function<Values(double t)> exact{};
    std::string unit = "1";
    /// The unit of time, as modules see it in `in.time_unit()`.
    std::string time_unit = "1";
    /// Coefficients given by a module, by name.
    using Given = std::map<std::string, Values>;
    /// A term of the weak form = its matrix or vector, or a function that makes it from
    /// the coefficients the module gives, for `core.assemble.term`. Spaces do not matter:
    /// `{"k*u*v*dx", [](const System::Given& c) { ... return matrix; }}`.
    using Term = std::variant<Matrix, Values, std::function<Matrix(const Given&)>, std::function<Values(const Given&)>>;
    std::map<std::string, Term> terms{};
    /// Coefficients of the problem that `core.form.eval` knows: name = number, or an
    /// expression of x, y, z and t.
    std::map<std::string, std::variant<double, std::string>> coefficients{};

    std::size_t size() const;
    /// Orders of the time derivatives, highest first.
    std::vector<double> orders() const;
    /// Only whole orders up to 2.
    bool classical() const;
    /// How many state vectors a step carries: u, u', ...
    std::size_t states() const;
    /// The matrix of an operator by the kernel's name: M, C, K, or atom0, atom1, ...
    std::map<std::string, Matrix> operators() const;
};

/// `matrix x = rhs`; `solution` is empty when no x solves it.
struct LinearSystem {
    Matrix matrix;
    std::vector<double> rhs;
    std::optional<std::vector<double>> solution;
    bool symmetric = false;
    bool positive_definite = false;
};

/// `k x = l m x`; `values` are all l, smallest first.
struct EigenProblem {
    Matrix k;
    Matrix m;
    std::vector<std::complex<double>> values;
    bool symmetric = false;
};

namespace systems {
/// A linear system of the kernel's fixture pack, which the conformance suites use too:
/// `laplace_2d`, `convection_diffusion`, `saddle_point` or `pure_neumann` (no solution).
LinearSystem linear(const std::string& name);
/// An eigenproblem of the pack: `diagonal`, `laplace_1d`, `laplace_2d`, `string` or
/// `ring` (not symmetric).
EigenProblem eigen(const std::string& name);
/// `u' + rate u = 0`; from `u(0) = 1` the solution is `exp(-rate t)`.
System scalar_decay(double rate = 1.0);
/// `u'' + omega^2 u = 0`; from `u = 1, u' = 0` it is `cos(omega t)`.
System harmonic_oscillator(double omega = 1.0);
/// The heat equation on (0, 1) with the inner nodes of n + 1 linear elements as dofs.
/// `exact` is the slowest mode, which starts as `sin(pi x)`.
System heat_1d(std::size_t n = 10);
/// `D^alpha u + rate u = 0` with the Caputo derivative, `0 < alpha < 1`. `exact` sums
/// the Mittag-Leffler series, for `rate t^alpha <= 5`.
System fractional_relaxation(double alpha = 0.5, double rate = 1.0);
}  // namespace systems

// -------------------------------------------------------------- batches

/// Two triangles that fill the unit square, linear basis, one field `u`.
CellBatch unit_square_p1_batch();
/// The element matrices of `inner(grad(u), grad(v))` on that batch.
std::vector<double> laplace_p1_reference();

/// A coefficient of `random_batch`.
struct Coefficient {
    std::string name;
    std::size_t components = 1;
};
/// Cells of random shape with random coefficients. `cell_type` is tri, quad, tet
/// or hex, with one linear basis function per corner. The same seed gives the same
/// batch on every platform.
CellBatch random_batch(const std::string& cell_type, std::size_t cells, unsigned seed,
                       const std::vector<Coefficient>& coefficients = {}, std::size_t block_size = 1);

enum class Kind { matrix, vector };
/// What the kernel's reference evaluator computes on `batch` from a weak form, such as
/// `"k*inner(grad(u), grad(v))*dx"`. The trial field is `u`, the test function `v`; all
/// is dimensionless (D-030).
std::vector<double> reference(const std::string& form, const CellBatch& batch, Kind kind = Kind::matrix);

/// The meshes of the kernel's fixture pack, which the conformance suites use too.
namespace fixtures {
std::vector<std::string> names();
/// A mesh by name, such as `square_tri`, `cube_hex` or `annulus_p2`; see `names`.
Mesh mesh(const std::string& name);

struct BatchOptions {
    std::size_t block = 0;
    std::size_t block_size = 1;
    std::string field = "u";
    /// Name = a function of the points. It is evaluated at the nodes of the mesh and
    /// interpolated in the cells, with gradients.
    std::map<std::string, std::function<std::vector<double>(std::array<double, 3>)>> coefficients{};
    /// Name = the components at every quadrature point, for `[[storage]]` fields.
    std::map<std::string, std::vector<double>> state{};
    Kind out = Kind::matrix;
    double time = 0.0;
    /// `dt2`, `dt`, `linear` or `rest`.
    std::string term = "rest";
    /// The kernel gives these in a problem with `[time]`.
    std::optional<double> dt{};
    std::optional<std::int64_t> step{};
};
/// The cells of one block of a mesh, as the kernel gives them to a formulation, with a
/// Lagrange basis of order 1 or 2 and a rule for polynomials of degree 4.
CellBatch cell_batch(const std::string& name, int order = 1, const BatchOptions& options = {});
}  // namespace fixtures

// ----------------------------------------------------------- FakeKernel

/// An input of `FakeKernel::call`: an object, several, an array, or a plain param.
class Given {
public:
    template <class O>
        requires std::derived_from<O, Object>
    Given(const O& o) : objects_{o} {}
    template <class O>
        requires std::derived_from<O, Object>
    Given(const std::vector<O>& list) : objects_(list.begin(), list.end()) {}
    /// A vector without unit.
    Given(const std::vector<double>& v) : objects_{Vector(v, "1")} {}
    /// For ports of type Array.
    Given(const Array& a);
    template <class T>
        requires(!std::derived_from<T, Object> && std::constructible_from<json, T> && !std::same_as<T, Array>)
    Given(const T& v) : value_(v), plain_(true) {}

private:
    friend class FakeKernel;
    std::vector<Object> objects_;
    json value_;
    bool plain_ = false;
};
using Inputs = std::map<std::string, Given>;

/// What an operation returned.
struct Outcome {
    std::map<std::string, Object> outputs;
    /// The JSON outputs, such as `result` of a step or `files` of a writer.
    json values = json::object();
    json metrics = json::object();

    bool has(const std::string& port) const { return outputs.contains(port); }
    const Object& object(const std::string& port) const;
    /// The values of a vector port.
    std::vector<double> vector(const std::string& port) const;
};

/// The result of `FakeKernel::integrate`.
struct Run {
    /// Times of the accepted steps, starting with t0, and the state then.
    std::vector<double> t;
    std::vector<std::vector<double>> u;
    /// All state vectors: u, u', ...
    std::vector<std::vector<std::vector<double>>> states;
    int rejects = 0;
    /// The module ended the run.
    bool stopped = false;
    std::string reason;

    std::size_t steps() const { return t.size() - 1; }
};

/// The arguments of a service, for `FakeKernel::answer`.
struct ServiceArgs {
    json params;
    std::map<std::string, Object> objects;
    std::vector<double> vector(const std::string& name) const;
};
using Reply = std::variant<json, Object>;

/// Loads a built module, as the kernel does, and answers its service calls. A shared
/// library is opened in this process through its T2 entry point, a program is started
/// and spoken to over a socket (T1). Every message is checked against its schema.
/// Given a module's folder, it takes the built file that the manifest there names.
class FakeKernel {
public:
    struct Options {
        bool dev = true;
        int threads = 1;
    };

    explicit FakeKernel(std::string module, json params = json::object());
    FakeKernel(std::string module, json params, Options options);
    ~FakeKernel();
    FakeKernel(const FakeKernel&) = delete;
    FakeKernel& operator=(const FakeKernel&) = delete;

    /// What `core.assemble.*` assembles.
    std::optional<System> system;
    /// Set it to cancel the calls that follow: at their next service call, or in tier T2
    /// also at their next `check_cancel`.
    bool cancel = false;

    /// Runs one operation: `k.call("solve", {{"rhs", fem::Vector({1, 1}, "N")}})`.
    Outcome call(const std::string& operation, const Inputs& inputs = {});
    /// Sets the slot's params anew.
    void configure(const json& params);
    /// Answers a service of another module, or a core service in place of the built-in
    /// answer.
    void answer(const std::string& service, std::function<Reply(const ServiceArgs&)> f);
    /// Runs a time integrator over `system`, the way the kernel's time loop does.
    Run integrate(double t_end, double dt0, const std::vector<double>& u0, const std::vector<double>& v0 = {},
                  double t0 = 0.0, std::vector<double> outputs = {});
    /// The element matrices of a formulation. With T2 it also asks through `kernel.eval`
    /// and compares.
    std::vector<double> eval_cells(const CellBatch& batch, const json& params = json::object());
    std::vector<double> eval_vectors(const CellBatch& batch, const json& params = json::object());
    /// A checkpoint of the module, and a restart from one.
    json checkpoint();
    void restore(const json& data);
    /// Ends the module, as the kernel does after a run.
    void shutdown();

    /// Whether the module runs in this process.
    bool in_process() const;
    /// What the module said in `initialize`.
    const json& hello() const;
    /// Every service call so far: name and params.
    const std::vector<std::pair<std::string, json>>& calls() const;
    /// Progress messages and log lines so far.
    const std::vector<json>& progress() const;
    const std::vector<json>& logs() const;
    /// Solutions given to `core.output.emit`.
    const std::vector<std::pair<double, std::vector<double>>>& emitted() const;

private:
    std::vector<double> eval(const CellBatch& batch, const json& params, const char* port);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Tests the module in `folder` with the real kernel: `fem test --conformance` at `level`
/// "basic" or "strict" (D-050, D-116). `examples` also runs every standard example the
/// module can take part in (D-104), which takes minutes. Throws a `Failure` with the
/// report when a test fails. Needs the `fem` program, named by FEM or found on PATH; in
/// CMakeLists.txt, `fem_add_conformance_tests` makes ctest entries of the same.
void conformance(const std::string& folder, const std::string& level = "basic", bool examples = false);

}  // namespace fem::testing

/// Declares a test: `FEM_TEST(name) { ... }`.
#define FEM_TEST(name)                                                                 \
    static void fem_test_##name();                                                     \
    static const ::fem::testing::detail::Registration fem_test_reg_##name(#name, fem_test_##name); \
    static void fem_test_##name()
#define FEM_CHECK(...) ::fem::testing::detail::check(static_cast<bool>(__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)
/// The expression throws a `fem::Error` with this code.
#define FEM_CHECK_ERROR(expression, code_) \
    ::fem::testing::detail::check_error([&] { (void)(expression); }, (code_).text, __FILE__, __LINE__)
#define FEM_TEST_MAIN \
    int main(int argc, char** argv) { return ::fem::testing::detail::run(argc, argv); }
