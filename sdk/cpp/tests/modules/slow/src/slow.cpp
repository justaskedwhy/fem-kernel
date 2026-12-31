// A mass matrix that does slow things for every batch of cells.
#include <fem/sdk.hpp>

struct Slow : fem::Formulation {
    void configure(fem::Ctx&, const fem::Params& p) override { quick_ = p.get<bool>("quick", false); }
    void eval_cells(fem::Ctx& ctx, const fem::CellBatch& b, fem::LocalOut& out) const override {
        double rho = 2.0;
        if (!quick_) {
            const auto one = ctx.alloc<double>({1});
            one[0] = ctx.core().form.eval("1 + 1").at(0);
            rho = one[0];
        }
        const auto w = b.weights_detj();
        const auto n = b.basis();
        auto m = out.matrices();
        for (std::size_t c = 0; c < b.ncells(); ++c)
            for (std::size_t q = 0; q < b.nqp(); ++q)
                for (std::size_t i = 0; i < b.nbasis(); ++i)
                    for (std::size_t j = 0; j < b.nbasis(); ++j) m(c, i, j) += rho * w(c, q) * n(q, i) * n(q, j);
    }

private:
    bool quick_ = false;
};

FEM_MODULE(Slow)
