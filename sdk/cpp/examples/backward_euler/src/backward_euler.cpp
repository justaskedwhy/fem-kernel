// Backward Euler for M u' + K u = F(t) with an adaptive step size.
#include <algorithm>
#include <cmath>
#include <vector>

#include <fem/sdk.hpp>

class BackwardEuler : public fem::TimeIntegrator {
public:
    void configure(fem::Ctx&, const fem::Params& p) override {
        rtol_ = p.get<double>("rtol", 1e-4);
        atol_ = p.get<double>("atol", 1e-8);
    }

    void init(fem::Ctx&, const fem::time_integrator::InitIn&, fem::time_integrator::InitOut&) override { rate_.clear(); }

    // What step() needs of the step before, for a run that goes on later (`--resume`).
    fem::json checkpoint(fem::Ctx&) override { return {{"rate", rate_}}; }
    void restore(fem::Ctx&, const fem::json& data) override { rate_ = data.at("rate").get<std::vector<double>>(); }

    fem::StepResult step(fem::Ctx& ctx, const fem::time_integrator::StepIn& in,
                         fem::time_integrator::StepOut& out) override {
        const double t = in.t(), dt = std::min(in.dt(), in.t_next_output() - t);  // land on output times
        const double t1 = t + dt;
        const fem::Vector u = in.u();
        const auto u_new = out.u_new();

        // Solve for the change d = u_new - u, so that constrained values need no care:
        // (M / dt + K) d = F(t1) - K x - M (x - u) / dt, with x = u plus the
        // constrained values at t1.
        const fem::Vector x = ctx.core().constraints.apply(u, t1);
        ctx.batch([&](fem::Batch& b) {
            const auto core = b.core();
            const auto lhs = core.assemble.combination({{1 / dt, "M"}, {1.0, "K"}});
            const auto stiff = core.assemble.combination_action({{1 / dt, "M"}, {1.0, "K"}}, x);
            const auto mass = core.assemble.combination_action({{1 / dt, "M"}}, u);
            const auto force = core.assemble.force(t1);
            const auto rhs = core.vector.combine({{-1.0, stiff}, {1.0, mass}, {1.0, force}});
            const auto d = core.linalg.solve(lhs, rhs);
            core.vector.combine({{1.0, x}, {1.0, d}}, u_new);
        });

        // The local error is dt^2 u'' / 2, and u'' shows in how the rate changes.
        if (rate_.empty()) rate_ = first_rate(ctx, t, u);
        const auto u_old = u.values();
        auto error = ctx.alloc<double>({u_old.size()}, in.u().unit());
        std::vector<double> rate(u_old.size());
        for (std::size_t i = 0; i < rate.size(); ++i) {
            rate[i] = (u_new[i] - u_old[i]) / dt;
            error[i] = 0.5 * dt * (rate[i] - rate_[i]);
        }
        fem::VectorNormOptions o;
        o.ref = u_new;
        o.rtol = rtol_;
        o.atol = atol_;
        const double size = ctx.core().vector.norm(error, "wrms", o);

        // The error grows with dt^2; 0.9 leaves some room.
        double dt_next = dt * std::clamp(0.9 / std::sqrt(std::max(size, 1e-10)), 0.2, 5.0);
        if (!(size <= 1.0)) return fem::reject(dt_next, "the error is " + std::to_string(size) + " times the tolerance");
        rate_ = std::move(rate);
        if (dt < in.dt()) dt_next = std::max(dt_next, in.dt());  // shortened for an output time only
        return fem::accept({.dt_taken = dt, .dt_next = dt_next});
    }

private:
    /// u' at the start, from the equation itself: M u' = F(t) - K u.
    static std::vector<double> first_rate(fem::Ctx& ctx, double t, const fem::Vector& u) {
        const auto rate = ctx.batch([&](fem::Batch& b) {
            const auto core = b.core();
            const auto stiff = core.assemble.combination_action({{-1.0, "K"}}, u);
            const auto rhs = core.vector.combine({{1.0, stiff}, {1.0, core.assemble.force(t)}});
            return core.linalg.solve(core.assemble.combination({{1.0, "M"}}), rhs);
        });
        const fem::Vector v = rate.value();
        return {v.values().begin(), v.values().end()};
    }

    double rtol_ = 1e-4, atol_ = 1e-8;
    std::vector<double> rate_;  // (u_n - u_(n-1)) / dt of the step before
};

FEM_MODULE(BackwardEuler)
