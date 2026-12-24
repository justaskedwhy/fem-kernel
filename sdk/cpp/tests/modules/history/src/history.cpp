// A formulation that counts the accepted solutions at every quadrature point.
#include <fem/sdk.hpp>

class History : public fem::Formulation {
    void eval_cells(fem::Ctx&, const fem::CellBatch& b, fem::LocalOut& out) const override {
        if (!out.wants_state()) {
            out.matrices();
            out.vectors();
            return;
        }
        const auto old = b.qp_state("n");
        const auto n = out.state("n");
        const auto last = out.state("last");  // the second component stays
        for (std::size_t c = 0; c < b.ncells(); ++c)
            for (std::size_t q = 0; q < b.nqp(); ++q) {
                n(c, q, 0) = old(c, q, 0) + 1;
                out.state("last")(c, q, 0) = last(c, q, 0) + 0.5;
            }
    }
};

FEM_MODULE(History)
