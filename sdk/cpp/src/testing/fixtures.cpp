#include <fem/testing.hpp>

#include <array>
#include <cmath>

namespace fem::testing {

extern const char* const fixture_meshes;

namespace fixtures {

namespace {

using Values = std::vector<double>;

const nlohmann::json& pack() {
    static const nlohmann::json all = nlohmann::json::parse(fixture_meshes);
    return all;
}

/// Basis functions at the points of the rule.
struct Basis {
    std::size_t ndofs;
    /// [point][dof] and [point][dof][direction]
    Values values, derivs;

    Basis(const nlohmann::json& cell, int order) {
        const auto& all = cell.at("basis");
        const auto i = all.find(std::to_string(order));
        if (i == all.end()) throw std::invalid_argument("order must be 1 or 2, not " + std::to_string(order));
        ndofs = i->at("ndofs").get<std::size_t>();
        values = i->at("values").get<Values>();
        derivs = i->at("derivs").get<Values>();
    }
};

/// The inverse of a symmetric matrix of up to 3 rows, by Gauss-Jordan; returns its determinant.
double invert(std::array<double, 9>& a, std::size_t n) {
    std::array<double, 9> b{};
    for (std::size_t i = 0; i < n; ++i) b[i * n + i] = 1.0;
    double det = 1.0;
    // Positive definite, so no exchange of rows.
    for (std::size_t k = 0; k < n; ++k) {
        const double p = a[k * n + k];
        det *= p;
        for (std::size_t j = 0; j < n; ++j) a[k * n + j] /= p, b[k * n + j] /= p;
        for (std::size_t i = 0; i < n; ++i) {
            if (i == k) continue;
            const double f = a[i * n + k];
            for (std::size_t j = 0; j < n; ++j) a[i * n + j] -= f * a[k * n + j], b[i * n + j] -= f * b[k * n + j];
        }
    }
    a = b;
    return det;
}

}  // namespace

std::vector<std::string> names() {
    std::vector<std::string> v;
    for (const auto& [k, _] : pack().at("meshes").items()) v.push_back(k);
    return v;
}

Mesh mesh(const std::string& name) {
    const auto& all = pack().at("meshes");
    const auto i = all.find(name);
    if (i == all.end()) {
        std::string known;
        for (const auto& n : names()) known += (known.empty() ? "" : ", ") + n;
        throw std::invalid_argument("no mesh '" + name + "'; there are " + known);
    }
    Object o("Mesh", json::parse(i->at("meta").dump()));
    for (const auto& [path, a] : i->at("arrays").items()) {
        const auto shape = a.at("shape").get<std::vector<std::size_t>>();
        const std::string unit = a.value("unit", ""), type = a.at("dtype").get<std::string>();
        const auto& v = a.at("values");
        if (type == "f64") o.set(path, Array(v.get<Values>(), unit, shape));
        else if (type == "i64") o.set(path, Array(v.get<std::vector<std::int64_t>>(), unit, shape));
        else o.set(path, Array(v.get<std::vector<std::int32_t>>(), unit, shape));
    }
    return Mesh(std::move(o));
}

CellBatch cell_batch(const std::string& name, int order, const BatchOptions& options) {
    const Mesh m = mesh(name);
    const std::string path = "blocks/" + std::to_string(options.block) + "/connectivity";
    if (!m.has(path))
        throw std::invalid_argument("block " + std::to_string(options.block) + " of " + name +
                                    " has no cells with a reference shape");
    const json& info = m.meta().at("cell_blocks").at(options.block);
    std::string type = info.at("cell_type").get<std::string>();
    while (std::isdigit(static_cast<unsigned char>(type.back()))) type.pop_back();
    const auto& cell = pack().at("cells").at(type);
    const Basis u(cell, order), geometry(cell, info.value("order", 1));
    const auto weights = cell.at("weights").get<Values>();

    const auto conn = m.at(path).view<std::int32_t, 2>();
    const auto points = m.points();
    const std::size_t C = conn.extent(0), A = conn.extent(1), Q = weights.size();
    const std::size_t D = cell.at("dim").get<std::size_t>(), G = static_cast<std::size_t>(m.gdim());
    Values x(C * Q * G, 0.0), detj(C * Q), jinv(C * Q * D * G, 0.0);
    std::vector<std::int32_t> cells(C);
    for (std::size_t c = 0; c < C; ++c) {
        cells[c] = static_cast<std::int32_t>(c);
        for (std::size_t q = 0; q < Q; ++q) {
            const std::size_t at = c * Q + q;
            std::array<double, 9> J{}, gram{};  // [axis of space][axis of the cell]
            for (std::size_t a = 0; a < A; ++a) {
                const auto node = static_cast<std::size_t>(conn(c, a));
                for (std::size_t g = 0; g < G; ++g) {
                    x[at * G + g] += geometry.values[q * A + a] * points(node, g);
                    for (std::size_t r = 0; r < D; ++r) J[g * D + r] += geometry.derivs[(q * A + a) * D + r] * points(node, g);
                }
            }
            for (std::size_t r = 0; r < D; ++r)
                for (std::size_t s = 0; s < D; ++s)
                    for (std::size_t g = 0; g < G; ++g) gram[r * D + s] += J[g * D + r] * J[g * D + s];
            // The left inverse; for cells of the dimension of space it is the inverse.
            detj[at] = std::sqrt(invert(gram, D));
            for (std::size_t r = 0; r < D; ++r)
                for (std::size_t g = 0; g < G; ++g)
                    for (std::size_t s = 0; s < D; ++s) jinv[(at * D + r) * G + g] += gram[r * D + s] * J[g * D + s];
        }
    }

    json arguments = {{{"field", options.field}, {"role", "test"}, {"block_size", options.block_size}}};
    if (options.out == Kind::matrix)
        arguments.push_back({{"field", options.field}, {"role", "trial"}, {"block_size", options.block_size}});
    json known = json::array();
    Object o("CellBatch");
    o.set("cells", std::move(cells));
    o.set("weights", Array(weights, "1"));
    o.set("x", Array(std::move(x), "1", {C, Q, G}));
    o.set("detj", Array(std::move(detj), "1", {C, Q}));
    o.set("basis/" + options.field + "/values", Array(u.values, "1", {Q, u.ndofs}));
    o.set("basis/" + options.field + "/derivs", Array(u.derivs, "1", {Q, u.ndofs, D}));
    for (const auto& [n, f] : options.coefficients) {
        known.push_back(n);
        // At the nodes, and between them as the geometry goes.
        std::vector<Values> nodal(points.extent(0));
        for (std::size_t i = 0; i < nodal.size(); ++i) nodal[i] = f({points(i, 0), points(i, 1), points(i, 2)});
        const std::size_t K = nodal.front().size();
        Values v(C * Q * K, 0.0), grads(C * Q * K * G, 0.0);
        for (std::size_t c = 0; c < C; ++c)
            for (std::size_t q = 0; q < Q; ++q)
                for (std::size_t a = 0; a < A; ++a) {
                    const Values& here = nodal[static_cast<std::size_t>(conn(c, a))];
                    const std::size_t at = c * Q + q;
                    for (std::size_t k = 0; k < K; ++k) {
                        v[at * K + k] += geometry.values[q * A + a] * here.at(k);
                        for (std::size_t r = 0; r < D; ++r)
                            for (std::size_t g = 0; g < G; ++g)
                                grads[(at * K + k) * G + g] +=
                                    geometry.derivs[(q * A + a) * D + r] * here[k] * jinv[(at * D + r) * G + g];
                    }
                }
        // As in the kernel, one number has no axis of its own.
        using Shape = std::vector<std::size_t>;
        o.set("coefficients/" + n + "/values", Array(std::move(v), "1", K == 1 ? Shape{C, Q} : Shape{C, Q, K}));
        o.set("coefficients/" + n + "/grads",
              Array(std::move(grads), "1", K == 1 ? Shape{C, Q, G} : Shape{C, Q, K, G}));
    }
    for (const auto& [n, v] : options.state) {
        Values all;
        for (std::size_t i = 0; i < C * Q; ++i) all.insert(all.end(), v.begin(), v.end());
        using Shape = std::vector<std::size_t>;
        o.set("qp_state/" + n, Array(std::move(all), "1", v.size() == 1 ? Shape{C, Q} : Shape{C, Q, v.size()}));
    }
    o.set("jinv", Array(std::move(jinv), "1", {C, Q, D, G}));
    o.edit_meta() = {{"cell_block", options.block},
                     {"cell_type", type},
                     {"dim", D},
                     {"gdim", G},
                     {"time", options.time},
                     {"term", options.term},
                     {"out", options.out == Kind::matrix ? "matrix" : "vector"},
                     {"coefficients", known},
                     {"arguments", arguments}};
    if (options.dt) o.edit_meta()["dt"] = *options.dt;
    if (options.step) o.edit_meta()["step"] = *options.step;
    return CellBatch(std::move(o));
}

}  // namespace fixtures
}  // namespace fem::testing
