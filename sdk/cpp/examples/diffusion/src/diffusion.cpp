// A formulation module: element matrices and vectors of -div(k0 grad u).
#include <fem/sdk.hpp>

struct Diffusion : fem::Formulation {
    double k0 = 1.0;

    void configure(fem::Ctx&, const fem::Params& p) override { k0 = p.get<double>("k0", 1.0); }

    // The kernel may call this from several threads at once, which is why it is const.
    void eval_cells(fem::Ctx&, const fem::CellBatch& b, fem::LocalOut& out) const override {
        const auto dphi = b.grad_basis();
        const auto wdet = b.weights_detj();
        if (!out.wants_matrices()) {  // the residual at the state u
            const auto du = b.grad_coefficient(b.test_field());
            auto R = out.vectors();
            for (std::size_t c = 0; c < b.ncells(); ++c)
                for (std::size_t q = 0; q < b.nqp(); ++q)
                    for (std::size_t i = 0; i < b.nbasis(); ++i)
                        for (std::size_t d = 0; d < b.gdim(); ++d)
                            R(c, i) += k0 * wdet(c, q) * dphi(c, q, i, d) * du(c, q, 0, d);
            return;
        }
        auto K = out.matrices();
        for (std::size_t c = 0; c < b.ncells(); ++c)
            for (std::size_t q = 0; q < b.nqp(); ++q)
                for (std::size_t i = 0; i < b.nbasis(); ++i)
                    for (std::size_t j = 0; j < b.nbasis(); ++j) {
                        double dot = 0.0;
                        for (std::size_t d = 0; d < b.gdim(); ++d) dot += dphi(c, q, i, d) * dphi(c, q, j, d);
                        K(c, i, j) += k0 * wdet(c, q) * dot;
                    }
    }
};

FEM_MODULE(Diffusion)
