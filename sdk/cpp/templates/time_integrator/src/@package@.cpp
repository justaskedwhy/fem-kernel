// TODO: the scheme. For now: backward Euler for M u' + K u = F(t).
#include <algorithm>

#include <fem/sdk.hpp>

class @class@ : public fem::TimeIntegrator {
public:
    // Called once, before the first step.
    //
    // in.t0(), in.t_end(); in.system().meta() says what the equation has: the orders of its
    // time derivatives, the fields, the constraints.
    // Forget here what `step` kept from an earlier run.
    void init(fem::Ctx&, const fem::time_integrator::InitIn&, fem::time_integrator::InitOut&) override {}

    // One step from in.t(), of size in.dt() or less.
    //
    // in.u() is the solution, and in.v() its rate for equations of second order. Fill
    // out.u_new() (and v_new()). Never go past in.t_next_output().
    // Return accept({.dt_taken = , .dt_next = }) with the size the step had and the next one,
    // reject(dt_next) to try again with another size, or stop().
    fem::StepResult step(fem::Ctx& ctx, const fem::time_integrator::StepIn& in,
                         fem::time_integrator::StepOut& out) override {
        const double t = in.t(), dt = std::min(in.dt(), in.t_next_output() - t);
        const fem::Vector u = in.u();
        // TODO: your scheme. This one solves for the change d, so that constrained values
        // need no care: (M / dt + K) d = F - K x - M (x - u) / dt.
        const fem::Vector x = ctx.core().constraints.apply(u, t + dt);
        ctx.batch([&](fem::Batch& b) {  // one message for all of these
            const auto core = b.core();
            const auto lhs = core.assemble.combination({{1 / dt, "M"}, {1.0, "K"}});
            const auto stiff = core.assemble.combination_action({{1 / dt, "M"}, {1.0, "K"}}, x);
            const auto mass = core.assemble.combination_action({{1 / dt, "M"}}, u);
            const auto force = core.assemble.force(t + dt);
            const auto rhs = core.vector.combine({{-1.0, stiff}, {1.0, mass}, {1.0, force}});
            const auto d = core.linalg.solve(lhs, rhs);
            core.vector.combine({{1.0, x}, {1.0, d}}, out.u_new());
        });
        return fem::accept({.dt_taken = dt, .dt_next = in.dt()});
    }
};

FEM_MODULE(@class@)
