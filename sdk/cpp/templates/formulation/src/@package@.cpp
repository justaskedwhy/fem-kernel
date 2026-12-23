// TODO: the equation. For now: element matrices of -div(k grad u).
#include <fem/sdk.hpp>

class @class@ : public fem::Formulation {
public:
    void configure(fem::Ctx&, const fem::Params& p) override { k_ = p.get("k", 1.0); }

    // Element matrices and vectors of a batch of cells.
    //
    // The batch has everything at the quadrature points; see fem/formulation.hpp. Write to
    // out.matrices(), out.vectors() or both.
    // The kernel may call this from several threads at once, which is why it is const.
    void eval_cells(fem::Ctx&, const fem::CellBatch& b, fem::LocalOut& out) const override {
        const auto grad = b.grad_basis();  // [cell][point][dof][x, y, z]
        const auto w = b.weights_detj();   // [cell][point]
        auto K = out.matrices();           // [cell][test dof][trial dof]
        // TODO: your integrals.
        for (std::size_t c = 0; c < b.ncells(); ++c)
            for (std::size_t q = 0; q < b.nqp(); ++q)
                for (std::size_t i = 0; i < b.ndofs(); ++i)
                    for (std::size_t j = 0; j < b.ndofs(); ++j)
                        for (std::size_t d = 0; d < b.gdim(); ++d)
                            K(c, i, j) += k_ * w(c, q) * grad(c, q, i, d) * grad(c, q, j, d);
    }

    // Optional: eval_facets for integrals over facets, and eval_action, which applies the
    // element matrices to a vector without making them.

private:
    double k_ = 1.0;
};

FEM_MODULE(@class@)
