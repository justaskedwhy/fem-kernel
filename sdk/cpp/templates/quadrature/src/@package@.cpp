// TODO: what these rules are. For now: one point in the middle of the cell.
#include <map>

#include <fem/sdk.hpp>

class @class@ : public fem::Quadrature {
public:
    // A quadrature rule on the reference cell.
    //
    // in.cell_type(): such as "tri", with the corners (0,0) (1,0) (0,1).
    // in.degree(): polynomials up to this degree must be integrated exactly.
    // Set out.rule: points (Q, dim) and weights (Q), which add up to the cell's size.
    void rule(fem::Ctx&, const fem::quadrature::RuleIn& in, fem::quadrature::RuleOut& out) override {
        struct Cell {
            std::vector<double> middle;
            double size;
        };
        static const std::map<std::string, Cell> cells{
            {"line", {{0.5}, 1.0}},
            {"tri", {{1.0 / 3, 1.0 / 3}, 0.5}},
            {"quad", {{0.5, 0.5}, 1.0}},
            {"tet", {{0.25, 0.25, 0.25}, 1.0 / 6}},
            {"hex", {{0.5, 0.5, 0.5}, 1.0}},
        };
        const auto cell = cells.find(in.cell_type());
        if (cell == cells.end() || in.degree() > 1)
            throw fem::Error(fem::codes::element::unsupported_degree,
                             "no rule of degree " + std::to_string(in.degree()) + " on " + in.cell_type());
        // TODO: your rules.
        const auto& [middle, size] = cell->second;
        auto r = fem::QuadratureRule::with_meta({{"cell_type", in.cell_type()}, {"degree", in.degree()}});
        r.set("points", fem::Array(middle, "1", {1, middle.size()}));
        r.set("weights", fem::Array({size}, "1"));
        out.rule(std::move(r));
    }
};

FEM_MODULE(@class@)
