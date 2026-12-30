// TODO: what this element is. For now: linear Lagrange on triangles and quads.
//
// For another order or shape, name it in `max_order` and `cell_types` of [capabilities], and
// give its dofs and basis below. Dofs need not be values at points (a modal basis, say): then
// leave ref_dof_points out. [[bc]] needs them, though.
#include <fem/sdk.hpp>

class @class@ : public fem::Element {
public:
    // Says how many dofs sit where, for in.cell_type() and in.order(). The dofs are in the
    // order pxf-1 (guide, page Element), or give to_pxf1.
    // Set out.spec.
    void describe(fem::Ctx&, const fem::element::DescribeIn& in, fem::element::DescribeOut& out) override {
        check(in.cell_type(), in.order());
        // TODO: your element. Nodal elements give the point of each dof.
        auto spec = fem::ElementSpec::with_meta(
            {{"family", "Lagrange"},
             {"order", in.order()},
             {"cell_type", in.cell_type()},
             {"value_shape", fem::json::array()},  // a scalar
             {"dofs_per_entity", {{"vertex", 1}, {"edge", 0}, {"face", 0}, {"cell", 0}}},
             {"continuity", "H1"}});
        std::vector<double> corners = {0, 0, 1, 0, 0, 1};
        if (in.cell_type() == "quad") corners.insert(corners.end(), {1, 1});
        const std::size_t n = corners.size() / 2;
        spec.set("ref_dof_points", fem::Array(std::move(corners), "1", {n, 2}));
        out.spec(std::move(spec));
    }

    // Evaluates the basis at points of the reference cell.
    //
    // in.points(): (Q, dim). in.nderiv(): 1 when the derivatives are wanted too, else 0.
    // Set out.table: values (Q, dofs) and derivs (Q, dofs, dim).
    void tabulate(fem::Ctx&, const fem::element::TabulateIn& in, fem::element::TabulateOut& out) override {
        check(in.cell_type(), in.order());
        const fem::Array points = in.points();
        const auto p = points.view<double, 2>();
        const std::size_t nq = p.extent(0), n = in.cell_type() == "tri" ? 3 : 4;
        std::vector<double> values, derivs;
        // TODO: your basis: its values, and its derivatives in x and in y.
        for (std::size_t q = 0; q < nq; ++q) {
            const double x = p(q, 0), y = p(q, 1);
            if (n == 3) {
                values.insert(values.end(), {1 - x - y, x, y});
                derivs.insert(derivs.end(), {-1, -1, 1, 0, 0, 1});
            } else {
                values.insert(values.end(), {(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y});
                derivs.insert(derivs.end(), {y - 1, x - 1, 1 - y, -x, -y, 1 - x, y, x});
            }
        }
        auto table = fem::BasisTable::with_meta({{"element_id", "@id@." + in.cell_type() + ".1"}});
        table.set("values", fem::Array(std::move(values), "1", {nq, n}));
        if (in.nderiv() > 0) table.set("derivs", fem::Array(std::move(derivs), "1", {nq, n, 2}));
        out.table(std::move(table));
    }

    // Optional: evaluate gives the values of a function from its dofs.

private:
    static void check(const std::string& cell_type, std::int64_t order) {
        if ((cell_type != "tri" && cell_type != "quad") || order != 1)
            throw fem::Error(fem::codes::element::unsupported_degree, "no order " + std::to_string(order) + " on " + cell_type);
    }
};

FEM_MODULE(@class@)
