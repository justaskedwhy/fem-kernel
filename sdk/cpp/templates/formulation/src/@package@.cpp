// TODO: the equation. For now: -div(k grad u) = 0 for one unknown. It takes the place of the
// weak form in a problem file: [equations] use = "<module id>@^0.1", params = { k = 2.0 }.
#include <fem/sdk.hpp>

class @class@ : public fem::Formulation {
public:
    void configure(fem::Ctx&, const fem::Params& p) override { k_ = p.get<double>("k", 1.0); }

    // Element matrices and vectors of a batch of cells, for one test and one trial field. The
    // vector is the residual at the state u, everything on the left side of ... = 0; the
    // matrix is its derivative.
    //
    // The batch has everything at the quadrature points; see fem/formulation.hpp. Write to
    // out.matrices() or out.vectors(), whichever the kernel wants.
    // Nothing here depends on the shape of the cells or the order of the elements.
    // In a problem with [time], b.time() is the time t, b.dt() the time since the last accepted
    // solution (the step size), and b.step() the number of the step, from 0.
    // The kernel may call this from several threads at once, which is why it is const.
    void eval_cells(fem::Ctx&, const fem::CellBatch& b, fem::LocalOut& out) const override {
        // TODO: for a field with components, such as a displacement, b.nrows() is
        // b.nbasis() * b.block_size(), and dof i, component c has the row i * b.block_size() + c.
        // Take this out when your loops fill all of them.
        if (b.block_size() > 1 || b.block_size(b.trial_field()) > 1)
            throw fem::Error(fem::codes::module::not_implemented, "this formulation is for a field with one component")
                .hint("fill the rows of every component in eval_cells: b.block_size() of them for each of b.nbasis() dofs");
        const auto grad = b.grad_basis();  // [cell][point][dof][x, y, z]
        const auto w = b.weights_detj();   // [cell][point]
        // TODO: your integrals.
        if (!out.wants_matrices()) {
            const auto du = b.grad_coefficient(b.test_field());  // [cell][point][component][x, y, z]
            auto R = out.vectors();                              // [cell][test dof]
            for (std::size_t c = 0; c < b.ncells(); ++c)
                for (std::size_t q = 0; q < b.nqp(); ++q)
                    for (std::size_t i = 0; i < b.nbasis(); ++i)
                        for (std::size_t d = 0; d < b.gdim(); ++d)
                            R(c, i) += k_ * w(c, q) * grad(c, q, i, d) * du(c, q, 0, d);
            return;
        }
        auto K = out.matrices();  // [cell][test dof][trial dof]
        for (std::size_t c = 0; c < b.ncells(); ++c)
            for (std::size_t q = 0; q < b.nqp(); ++q)
                for (std::size_t i = 0; i < b.nbasis(); ++i)
                    for (std::size_t j = 0; j < b.nbasis(); ++j)
                        for (std::size_t d = 0; d < b.gdim(); ++d)
                            K(c, i, j) += k_ * w(c, q) * grad(c, q, i, d) * grad(c, q, j, d);
    }

    // Optional: eval_facets for integrals over facets, and eval_action, which applies the
    // element matrices to a vector without making them. The capabilities `facets` and
    // `action` in the manifest switch them on; terms = ["dt", "rest"] adds a time derivative.

    // Optional: values the module keeps at the quadrature points, such as a plastic strain.
    // Declare each in the manifest:
    //     [[storage]]
    //     name = "alpha"
    //     kind = "qp_state"
    //     units = "1"
    // b.qp_state("alpha") then has the values of the last accepted solution. Once a new
    // solution is accepted, eval_cells is called with out.wants_state() true and writes the
    // new ones to out.state("alpha"). Compute them only then, never in between. A rate
    // is (new - old) / *b.dt().

private:
    double k_ = 1.0;
};

FEM_MODULE(@class@)
