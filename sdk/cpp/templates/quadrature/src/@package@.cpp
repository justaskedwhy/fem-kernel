// TODO: what these rules are. For now: Gauss points, squeezed for triangles and tets.
#include <cmath>
#include <map>
#include <numbers>

#include <fem/sdk.hpp>

namespace {

struct Line {
    std::vector<double> x, w;
};

// n points and weights on [0, 1], exact up to degree 2n - 1: the zeros of the
// Legendre polynomial, by Newton's method.
Line gauss(int n) {
    Line r;
    for (int i = 0; i < n; ++i) {
        double x = std::cos(std::numbers::pi * (i + 0.75) / (n + 0.5)), slope = 0;
        for (int step = 0; step < 100; ++step) {
            double p = 1, before = 0;
            for (int k = 1; k <= n; ++k) {
                const double next = ((2 * k - 1) * x * p - (k - 1) * before) / k;
                before = p;
                p = next;
            }
            slope = n * (x * p - before) / (x * x - 1);
            const double dx = p / slope;
            x -= dx;
            if (std::abs(dx) < 1e-15) break;
        }
        r.x.push_back((1 - x) / 2);
        r.w.push_back(1 / ((1 - x * x) * slope * slope));
    }
    return r;
}

}  // namespace

class @class@ : public fem::Quadrature {
public:
    // A quadrature rule on the reference cell.
    //
    // in.cell_type(): such as "tri", with the corners (0,0) (1,0) (0,1).
    // in.degree(): polynomials up to this degree must be integrated exactly.
    // Set out.rule: points (Q, dim) and weights (Q), which add up to the cell's size.
    void rule(fem::Ctx&, const fem::quadrature::RuleIn& in, fem::quadrature::RuleOut& out) override {
        struct Cell {
            std::size_t dim;
            bool simplex;
        };
        static const std::map<std::string, Cell> cells{
            {"line", {1, false}}, {"tri", {2, true}},  {"quad", {2, false}},
            {"tet", {3, true}},   {"hex", {3, false}},
        };
        const auto cell = cells.find(in.cell_type());
        if (cell == cells.end())
            throw fem::Error(fem::codes::element::unsupported_degree,
                             "no rule of degree " + std::to_string(in.degree()) + " on " + in.cell_type());
        // TODO: your rules. These are a grid of points on the unit line, square or cube;
        // for a simplex, direction k squeezes the ones before it into a corner.
        const auto [dim, simplex] = cell->second;
        const int n = static_cast<int>(in.degree()) / 2 + 1;
        std::vector<double> points{}, weights{1.0};
        for (std::size_t k = 0; k < dim; ++k) {
            const Line line = gauss(simplex ? n + static_cast<int>(k) : n);
            std::vector<double> p, w;
            for (std::size_t i = 0; i < weights.size(); ++i) {
                for (std::size_t j = 0; j < line.x.size(); ++j) {
                    const double left = simplex ? 1 - line.x[j] : 1;
                    for (std::size_t a = 0; a < k; ++a) p.push_back(points[i * k + a] * left);
                    p.push_back(line.x[j]);
                    w.push_back(weights[i] * line.w[j] * std::pow(left, static_cast<double>(k)));
                }
            }
            points = std::move(p);
            weights = std::move(w);
        }
        auto r = fem::QuadratureRule::with_meta({{"cell_type", in.cell_type()}, {"degree", in.degree()}});
        r.set("points", fem::Array(points, "1", {weights.size(), dim}));
        r.set("weights", fem::Array(weights, "1"));
        out.rule(std::move(r));
    }
};

FEM_MODULE(@class@)
