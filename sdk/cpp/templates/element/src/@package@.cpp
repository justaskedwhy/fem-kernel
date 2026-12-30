// TODO: what this element is. For now: linear Lagrange on triangles.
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
             {"order", 1},
             {"cell_type", "tri"},
             {"value_shape", fem::json::array()},  // a scalar
             {"dofs_per_entity", {{"vertex", 1}, {"edge", 0}, {"face", 0}, {"cell", 0}}},
             {"continuity", "H1"}});
        spec.set("ref_dof_points", fem::Array({0.0, 0.0, 1.0, 0.0, 0.0, 1.0}, "1", {3, 2}));
        out.spec(std::move(spec));
    }

    // Evaluates the basis at points of the reference cell.
    //
    // in.points(): (Q, dim). in.nderiv(): 1 when the derivatives are wanted too, else 0.
    // Set out.table: values (Q, dofs) and derivs (Q, dofs, dim).
    void tabulate(fem::Ctx&, const fem::element::TabulateIn& in, fem::element::TabulateOut& out) override {
        check(in.cell_type(), in.order());
        const fem::Array points = in.points();
        const auto x = points.view<double, 2>();
        const std::size_t nq = x.extent(0);
        std::vector<double> values, derivs;
        // TODO: your basis.
        for (std::size_t q = 0; q < nq; ++q) {
            values.insert(values.end(), {1 - x(q, 0) - x(q, 1), x(q, 0), x(q, 1)});
            derivs.insert(derivs.end(), {-1, -1, 1, 0, 0, 1});
        }
        auto table = fem::BasisTable::with_meta({{"element_id", "@id@.tri.1"}});
        table.set("values", fem::Array(std::move(values), "1", {nq, 3}));
        if (in.nderiv() > 0) table.set("derivs", fem::Array(std::move(derivs), "1", {nq, 3, 2}));
        out.table(std::move(table));
    }

    // Optional: evaluate gives the values of a function from its dofs.

private:
    static void check(const std::string& cell_type, std::int64_t order) {
        if (cell_type != "tri" || order != 1)
            throw fem::Error(fem::codes::element::unsupported_degree, "no order " + std::to_string(order) + " on " + cell_type);
    }
};

FEM_MODULE(@class@)
