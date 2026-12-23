#include <fem/testing.hpp>

#include <dlfcn.h>

#include <array>
#include <cmath>
#include <cstdlib>

namespace fem::testing {

namespace {

/// Splitmix64: the same numbers everywhere, unlike the standard distributions.
class Random {
public:
    explicit Random(std::uint64_t seed) : s_(seed) {}
    double between(double a, double b) {
        std::uint64_t z = (s_ += 0x9e3779b97f4a7c15u);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
        return a + (b - a) * static_cast<double>((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
    }

private:
    std::uint64_t s_;
};

using Point = std::array<double, 3>;

/// Linear basis functions on a reference cell, and points of a quadrature rule.
struct Shape {
    std::size_t dim = 0;
    std::vector<Point> corners, points;
    std::vector<double> weights;
    bool simplex = false;

    double value(std::size_t a, const Point& x) const {
        double v = 1.0;
        if (simplex) {
            if (a > 0) return x[a - 1];
            for (std::size_t d = 0; d < dim; ++d) v -= x[d];
            return v;
        }
        for (std::size_t d = 0; d < dim; ++d) v *= corners[a][d] == 1.0 ? x[d] : 1 - x[d];
        return v;
    }
    double derivative(std::size_t a, std::size_t r, const Point& x) const {
        if (simplex) return a == 0 ? -1.0 : a - 1 == r ? 1.0 : 0.0;
        double v = corners[a][r] == 1.0 ? 1.0 : -1.0;
        for (std::size_t d = 0; d < dim; ++d)
            if (d != r) v *= corners[a][d] == 1.0 ? x[d] : 1 - x[d];
        return v;
    }
};

Shape shape(const std::string& cell) {
    Shape s;
    if (cell == "triangle" || cell == "tet") {
        s.simplex = true;
        s.dim = cell == "tet" ? 3 : 2;
        s.corners.assign(s.dim + 1, {});
        for (std::size_t d = 0; d < s.dim; ++d) s.corners[d + 1][d] = 1.0;
        // Exact for degree 2, all points inside.
        const double b = s.dim == 2 ? 1.0 / 6 : (5 - std::sqrt(5.0)) / 20, a = 1 - static_cast<double>(s.dim) * b;
        for (std::size_t i = 0; i <= s.dim; ++i) {
            Point p{};
            for (std::size_t d = 0; d < s.dim; ++d) p[d] = i == d + 1 ? a : b;
            s.points.push_back(p);
            s.weights.push_back(s.dim == 2 ? 1.0 / 6 : 1.0 / 24);
        }
    } else if (cell == "quad" || cell == "hex") {
        s.dim = cell == "hex" ? 3 : 2;
        const double g = 0.5 / std::sqrt(3.0);
        for (std::size_t i = 0; i < (std::size_t{1} << s.dim); ++i) {
            Point c{}, p{};
            for (std::size_t d = 0; d < s.dim; ++d) {
                const bool one = (i >> d) & 1;
                c[d] = one ? 1.0 : 0.0;
                p[d] = one ? 0.5 + g : 0.5 - g;
            }
            s.corners.push_back(c);
            s.points.push_back(p);
            s.weights.push_back(1.0 / static_cast<double>(std::size_t{1} << s.dim));
        }
    } else {
        throw std::invalid_argument("cell_type must be triangle, quad, tet or hex, not " + cell);
    }
    return s;
}

/// The batch of cells with these corners: [cell][corner].
Object batch(const std::string& cell_type, const Shape& s, const std::vector<std::vector<Point>>& cells,
             std::size_t block) {
    const std::size_t C = cells.size(), Q = s.points.size(), L = s.corners.size(), D = s.dim;
    std::vector<double> x, detj, jinv, values, derivs;
    for (const Point& p : s.points)
        for (std::size_t a = 0; a < L; ++a) {
            values.push_back(s.value(a, p));
            for (std::size_t r = 0; r < D; ++r) derivs.push_back(s.derivative(a, r, p));
        }
    for (const auto& corner : cells)
        for (const Point& p : s.points) {
            double J[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
            for (std::size_t g = 0; g < D; ++g) {
                double at = 0;
                for (std::size_t a = 0; a < L; ++a) at += corner[a][g] * s.value(a, p);
                x.push_back(at);
                for (std::size_t r = 0; r < D; ++r) {
                    J[g][r] = 0;
                    for (std::size_t a = 0; a < L; ++a) J[g][r] += corner[a][g] * s.derivative(a, r, p);
                }
            }
            const auto minor = [&](int i, int j) {
                const int a = (i + 1) % 3, b = (i + 2) % 3, c = (j + 1) % 3, d = (j + 2) % 3;
                return J[a][c] * J[b][d] - J[a][d] * J[b][c];
            };
            const double det = J[0][0] * minor(0, 0) + J[0][1] * minor(0, 1) + J[0][2] * minor(0, 2);
            detj.push_back(std::abs(det));
            for (std::size_t r = 0; r < D; ++r)
                for (std::size_t g = 0; g < D; ++g) jinv.push_back(minor(static_cast<int>(g), static_cast<int>(r)) / det);
        }
    std::vector<std::int32_t> numbers(C);
    for (std::size_t c = 0; c < C; ++c) numbers[c] = static_cast<std::int32_t>(c);

    Object o("CellBatch", {{"cell_block", 0},
                           {"cell_type", cell_type},
                           {"dim", D},
                           {"gdim", D},
                           {"time", 0.0},
                           {"arguments",
                            {{{"field", "u"}, {"role", "test"}, {"block_size", block}},
                             {{"field", "u"}, {"role", "trial"}, {"block_size", block}}}}});
    o.set("cells", std::move(numbers));
    o.set("weights", Array(s.weights, "1"));
    o.set("x", Array(std::move(x), "1", {C, Q, D}));
    o.set("detj", Array(std::move(detj), "1", {C, Q}));
    o.set("jinv", Array(std::move(jinv), "1", {C, Q, D, D}));
    o.set("basis/u/values", Array(std::move(values), "1", {Q, L}));
    o.set("basis/u/derivs", Array(std::move(derivs), "1", {Q, L, D}));
    return o;
}

std::string& library() {
    static std::string path;
    return path;
}

std::vector<double> list(const Array& a) {
    const auto s = a.span<double>();
    return {s.begin(), s.end()};
}

}  // namespace

detail::ReferenceLibrary::ReferenceLibrary(const char* path) { library() = path; }

CellBatch unit_square_p1_batch() {
    return CellBatch(batch("triangle", shape("triangle"),
                           {{Point{0, 0}, Point{1, 0}, Point{0, 1}}, {Point{1, 1}, Point{0, 1}, Point{1, 0}}}, 1));
}

std::vector<double> laplace_p1_reference() {
    // Both triangles have their right angle at the first corner.
    const std::vector<double> k = {1.0, -0.5, -0.5, -0.5, 0.5, 0.0, -0.5, 0.0, 0.5};
    std::vector<double> both = k;
    both.insert(both.end(), k.begin(), k.end());
    return both;
}

CellBatch random_batch(const std::string& cell_type, std::size_t cells, unsigned seed,
                       const std::vector<Coefficient>& coefficients, std::size_t block_size) {
    const Shape s = shape(cell_type);
    Random random(seed);
    std::vector<std::vector<Point>> corners(cells, s.corners);
    for (auto& c : corners) {
        const double size = random.between(0.5, 2.0);
        for (Point& p : c)
            for (std::size_t d = 0; d < s.dim; ++d) p[d] = size * (p[d] + random.between(-0.12, 0.12));
    }
    Object o = batch(cell_type, s, corners, block_size);
    json names = json::array();
    for (const auto& [name, n] : coefficients) {
        std::vector<double> v(cells * s.points.size() * n), g(v.size() * s.dim);
        for (double& x : v) x = random.between(0.5, 1.5);
        for (double& x : g) x = random.between(-1.0, 1.0);
        o.set("coefficients/" + name + "/values", Array(std::move(v), "1", {cells, s.points.size(), n}));
        o.set("coefficients/" + name + "/grads", Array(std::move(g), "1", {cells, s.points.size(), n, s.dim}));
        names.push_back(name);
    }
    o.edit_meta()["coefficients"] = std::move(names);
    return CellBatch(std::move(o));
}

std::vector<double> reference(const std::string& form, const CellBatch& b, Kind kind) {
    const char* other = std::getenv("FEM_REFERENCE_LIBRARY");
    const std::string path = other != nullptr ? other : library();
    if (path.empty())
        throw std::runtime_error("the reference evaluator is not set; build the test with fem_add_module_test, or name "
                                 "libfem_reference in FEM_REFERENCE_LIBRARY");
    static void* const lib = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (lib == nullptr) throw std::runtime_error(::dlerror());
    using Eval = int (*)(const char*, char**);
    using Free = void (*)(char*);
    const auto eval = reinterpret_cast<Eval>(::dlsym(lib, "fem_reference_eval"));
    const auto release = reinterpret_cast<Free>(::dlsym(lib, "fem_reference_free"));
    if (eval == nullptr || release == nullptr) throw std::runtime_error(path + " is not libfem_reference");

    const std::string field = "basis/" + b.test_field();
    json request = {{"form", form},
                    {"out", kind == Kind::matrix ? "matrix" : "vector"},
                    {"dim", b.dim()},
                    {"gdim", b.gdim()},
                    {"n_cells", b.ncells()},
                    {"n_qp", b.nqp()},
                    {"ndofs", b.ndofs()},
                    {"block", b.block_size()},
                    {"weights", list(b.at("weights"))},
                    {"values", list(b.at(field + "/values"))},
                    {"derivs", list(b.at(field + "/derivs"))},
                    {"x", list(b.at("x"))},
                    {"detj", list(b.at("detj"))},
                    {"jinv", list(b.at("jinv"))},
                    {"time", b.time()},
                    {"coefficients", json::array()}};
    const json names = b.meta().value("coefficients", json::array());
    for (const json& n : names) {
        const auto name = n.get<std::string>();
        request["coefficients"].push_back({{"name", name},
                                           {"components", b.coefficient(name).extent(2)},
                                           {"values", list(b.at("coefficients/" + name + "/values"))},
                                           {"grads", list(b.at("coefficients/" + name + "/grads"))}});
    }
    char* reply = nullptr;
    const int rc = eval(request.dump().c_str(), &reply);
    const std::string text = reply != nullptr ? reply : "no reply";
    release(reply);
    if (rc != 0) throw std::runtime_error("the reference evaluator: " + text);
    return json::parse(text).get<std::vector<double>>();
}

}  // namespace fem::testing
