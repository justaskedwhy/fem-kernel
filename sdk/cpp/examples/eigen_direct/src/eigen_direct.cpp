// A linear solver module: Eigen's sparse direct solvers behind the linalg interface.
#include <chrono>
#include <string>

#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>

#include <fem/eigen.hpp>
#include <fem/sdk.hpp>

class EigenDirect : public fem::Linalg {
public:
    void configure(fem::Ctx&, const fem::Params& p) override { method_ = p.get<std::string>("method", "lu"); }

    // Factorizes the matrix. The kernel calls this once per matrix and may then solve
    // many times (`reuses_setup`).
    void setup(fem::Ctx&, const fem::linalg::SetupIn& in, fem::linalg::SetupOut&) override {
        const auto a = fem::eigen::to_sparse(in.matrix());
        if (method_ == "ldlt")
            factorize(ldlt_, a);
        else
            factorize(lu_, a);
    }

    void solve(fem::Ctx&, const fem::linalg::SolveIn& in, fem::linalg::SolveOut& out) override {
        const auto start = std::chrono::steady_clock::now();
        const fem::Vector rhs = in.rhs();
        const auto b = fem::eigen::map(rhs);
        auto x = fem::eigen::map(out.solution());
        if (method_ == "ldlt")
            x = ldlt_.solve(b);
        else
            x = lu_.solve(b);
        const std::chrono::duration<double> time = std::chrono::steady_clock::now() - start;
        out.report(fem::LinalgReport::with_meta({{"converged", true},
                                                 {"iterations", 1},
                                                 {"method", "Eigen " + method_},
                                                 {"wall_time_s", time.count()}}));
    }

private:
    template <class Solver>
    void factorize(Solver& s, const Eigen::SparseMatrix<double>& a) {
        s.compute(a);
        if (s.info() != Eigen::Success)
            throw fem::Error(fem::codes::linalg::singular,
                             std::to_string(a.rows()) + " equations: " + method_ + " found no factors");
    }

    std::string method_ = "lu";
    Eigen::SparseLU<Eigen::SparseMatrix<double>> lu_;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt_;
};

FEM_MODULE(EigenDirect)
