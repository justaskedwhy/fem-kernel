// TODO: what this solver does. For now: dense elimination, for small problems only.
#include <cmath>

#include <fem/sdk.hpp>

class @class@ : public fem::Linalg {
public:
    // Called for every new matrix.
    //
    // in.matrix(): a CsrMatrix. Keep what `solve` needs, as copies: inputs end with the
    // call. fem/eigen.hpp and fem/petsc.hpp turn it into matrices of these libraries.
    void setup(fem::Ctx&, const fem::linalg::SetupIn& in, fem::linalg::SetupOut&) override {
        // TODO: factorize, or set up a preconditioner. A dense matrix is for small systems only.
        const fem::CsrMatrix a(in.matrix());
        n_ = a.rows();
        if (n_ > 2000)
            throw fem::Error(fem::codes::module::not_implemented,
                             std::to_string(n_) + " unknowns are too many for this solver");
        a_.assign(n_ * n_, 0.0);
        for (std::size_t i = 0; i < n_; ++i)
            for (auto k = a.indptr()[i]; k < a.indptr()[i + 1]; ++k)
                a_[i * n_ + static_cast<std::size_t>(a.indices()[k])] += a.data()[k];
    }

    // Solves for one right-hand side.
    //
    // in.rhs(): the right-hand side. in.x0(): a first guess, when there is one.
    // Fill out.solution(), and set out.report. Its `converged` must be honest.
    void solve(fem::Ctx&, const fem::linalg::SolveIn& in, fem::linalg::SolveOut& out) override {
        // TODO: your solver.
        const auto x = out.solution();
        const fem::Vector rhs = in.rhs();
        std::ranges::copy(rhs.values(), x.begin());
        std::vector<double> a = a_;
        for (std::size_t k = 0; k < n_; ++k) {
            std::size_t p = k;
            for (std::size_t i = k + 1; i < n_; ++i)
                if (std::abs(a[i * n_ + k]) > std::abs(a[p * n_ + k])) p = i;
            if (a[p * n_ + k] == 0.0)
                throw fem::Error(fem::codes::linalg::singular, "no pivot in column " + std::to_string(k));
            for (std::size_t j = 0; j < n_; ++j) std::swap(a[k * n_ + j], a[p * n_ + j]);
            std::swap(x[k], x[p]);
            for (std::size_t i = 0; i < n_; ++i) {
                if (i == k) continue;
                const double f = a[i * n_ + k] / a[k * n_ + k];
                for (std::size_t j = k; j < n_; ++j) a[i * n_ + j] -= f * a[k * n_ + j];
                x[i] -= f * x[k];
            }
        }
        for (std::size_t i = 0; i < n_; ++i) x[i] /= a[i * n_ + i];
        out.report(fem::LinalgReport::with_meta({{"converged", true}, {"iterations", 1}}));
    }

    // Optional: eigen for eigenvalue problems; add "eigen" to `ops` in [capabilities].

private:
    std::size_t n_ = 0;
    std::vector<double> a_;
};

FEM_MODULE(@class@)
