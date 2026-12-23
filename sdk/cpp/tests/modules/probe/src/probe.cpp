// A linear solver that does whatever `mode` says, right or wrong.
#include <new>
#include <vector>

#include <fem/sdk.hpp>

class Probe : public fem::Linalg {
public:
    void configure(fem::Ctx& ctx, const fem::Params& p) override {
        mode_ = p.get<std::string>("mode", "");
        ctx.info("mode " + mode_);
        if (mode_ == "bad_params") throw fem::Error("test.probe.mode", fem::Category::invalid_params, "no such mode");
    }

    void setup(fem::Ctx& ctx, const fem::linalg::SetupIn&, fem::linalg::SetupOut&) override {
        ++setups_;
        ctx.progress(0.5, "half way");
        ctx.metrics["setups"] = setups_;
    }

    void solve(fem::Ctx& ctx, const fem::linalg::SolveIn& in, fem::linalg::SolveOut& out) override {
        const fem::Vector rhs = in.rhs();
        const auto b = rhs.values();
        if (mode_ == "standard_exception") throw std::runtime_error("something broke");
        if (mode_ == "no_memory") throw std::bad_alloc();
        if (mode_ == "not_an_exception") throw 7;
        if (mode_ == "no_solution") return report(out);
        if (mode_ == "wrong_type") {
            out.set("solution", fem::LinalgReport::with_meta({{"converged", true}}));
            return report(out);
        }
        if (mode_ == "cancel") {
            for (int i = 0; i < 1000; ++i) ctx.check_cancel(), ctx.core().vector.norm(rhs);
        }
        if (mode_ == "cancel_alone") {
            for (;;) ctx.check_cancel();  // no service call
        }
        if (mode_ == "own_vector") {
            // Memory of the module, copied for the kernel.
            out.solution(fem::Vector(std::vector<double>(b.begin(), b.end()), rhs.unit()));
            return report(out);
        }
        if (mode_ == "alloc") {
            const auto x = ctx.alloc<double>({b.size()}, rhs.unit());
            const auto twice = ctx.scratch<double>(b.size());
            for (std::size_t i = 0; i < b.size(); ++i) twice[i] = 2 * b[i];
            for (std::size_t i = 0; i < b.size(); ++i) x[i] = twice[i];
            out.solution(fem::Vector(x));
            return report(out);
        }
        std::ranges::copy(b, out.solution().begin());
        report(out);
    }

    fem::json checkpoint(fem::Ctx&) override { return {{"setups", setups_}}; }
    void restore(fem::Ctx&, const fem::json& data) override { setups_ = data.at("setups"); }

private:
    static void report(fem::linalg::SolveOut& out) {
        out.report(fem::LinalgReport::with_meta({{"converged", true}, {"iterations", 1}}));
    }
    std::string mode_;
    int setups_ = 0;
};

FEM_MODULE(Probe)
