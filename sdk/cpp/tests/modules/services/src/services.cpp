// A time integrator per way to use the kernel's services.
#include <fem/sdk.hpp>

#include <cmath>
#include <limits>

class Services : public fem::TimeIntegrator {
public:
    void configure(fem::Ctx&, const fem::Params& p) override {
        mode_ = p.get<std::string>("mode");
        text_ = p.get<std::string>("text", "");
    }
    void init(fem::Ctx&, const fem::time_integrator::InitIn&, fem::time_integrator::InitOut&) override {}

    fem::StepResult step(fem::Ctx& ctx, const fem::time_integrator::StepIn& in,
                         fem::time_integrator::StepOut& out) override {
        const fem::Vector u = in.u();
        const double dt = in.dt();
        if (mode_ == "explicit_euler") {
            // u' = -M^-1 (K u) with a batch: every call in it uses the one before.
            const auto [kept, norm] = ctx.batch([&](fem::Batch& b) {
                const auto r = b.keep(b.core().assemble.combination_action({{-1.0, "K"}}, u));
                const auto k = b.core().linalg.solve(b.core().assemble.matrix("M"), r);
                b.core().vector.combine({{1.0, u}, {dt, k}}, out.u_new());
                return std::pair{r, b.core().vector.norm(k)};
            });
            if (kept.value().values().size() != u.values().size() || !(norm.value() > 0)) return fem::stop("wrong");
            return fem::accept({.dt_taken = dt, .dt_next = dt});
        }
        if (mode_ == "readme") {
            const double t = in.t();
            // The step in the README of the SDK.
            // u with the prescribed values of the new time
            const fem::Vector x = ctx.core().constraints.apply(u, t + dt);
            ctx.batch([&](fem::Batch& b) {
                auto core = b.core();
                auto A = core.assemble.combination({{1.0 / dt, "M"}, {1.0, "K"}});
                auto stiff = core.assemble.combination_action({{1.0 / dt, "M"}, {1.0, "K"}}, x);
                auto mass = core.assemble.combination_action({{1.0 / dt, "M"}}, u);
                auto rhs = core.vector.combine({{-1.0, stiff}, {1.0, mass}, {1.0, core.assemble.force(t + dt)}});
                auto d = core.linalg.solve(A, rhs);
                core.vector.combine({{1.0, x}, {1.0, d}}, out.u_new());
            });
            return fem::accept({.dt_taken = dt, .dt_next = in.dt()});
        }
        if (mode_ == "one_by_one") {
            const auto h = ctx.core().linalg.factorize(ctx.core().assemble.matrix("M"));
            const fem::Vector r = ctx.core().assemble.combination_action({{-1.0, "K"}}, u);
            fem::LinalgSolveOptions o;
            o.handle = h;
            const fem::Vector k = ctx.core().linalg.solve({}, r, {}, o);
            ctx.core().vector.combine({{1.0, u}, {dt, k}}, out.u_new());
            return fem::accept({.dt_taken = dt, .dt_next = dt});
        }
        if (mode_ == "singular") {
            ctx.batch([&](fem::Batch& b) {
                (void)b.core().linalg.solve(b.core().assemble.combination({{0.0, "M"}}), u);
            });
        }
        if (mode_ == "constraints") {
            // Only what is given as out is written.
            const auto mine = ctx.alloc<double>({u.size()});
            const fem::Vector y = ctx.core().constraints.apply(mine, in.t());
            if (mine[0] != 0.0 || y[0] == 0.0) return fem::stop("x was changed");
            ctx.core().constraints.apply(mine, in.t(), mine);
            if (mine[0] != y[0]) return fem::stop("out was not written");
            std::ranges::copy(mine.span(), out.u_new().begin());
            return fem::accept({.dt_taken = dt, .dt_next = dt});
        }
        if (mode_.starts_with("batch_")) {
            const auto a = ctx.alloc<double>({4}), r = ctx.alloc<double>({4});
            const std::vector<double> ones(4, 1.0);
            ctx.batch([&](fem::Batch& b) {
                b.core().vector.combine({{2.0, ones}}, a);
                if (mode_ == "batch_object") b.core().vector.combine({{1.0, fem::Vector(fem::Array(a))}}, r);
                if (mode_ == "batch_part") b.core().vector.combine({{1.0, a.span().subspan(1)}}, r);
                if (mode_ == "batch_part_of_out") b.core().vector.combine({{1.0, ones}}, a.span().first(3));
                if (mode_ == "batch_beside") (void)ctx.core().vector.norm(a);
                if (mode_ == "batch_inside") ctx.batch([](fem::Batch&) {});
            });
            (void)ctx.core().vector.norm(a);  // allowed again
            out.u_new()[0] = r[3];
            return fem::accept({.dt_taken = dt, .dt_next = dt});
        }
        if (mode_ == "too_early") ctx.batch([&](fem::Batch& b) { b.core().vector.norm(u).value(); });
        if (mode_ == "reject_and_stop") {
            if (dt > 0.05) return fem::reject(0.05, "too large");
            if (in.t() > 0.12) return fem::stop("steady");
            for (std::size_t i = 0; i < u.values().size(); ++i) out.u_new()[i] = 0.5 * u.values()[i];
            return fem::accept({.dt_taken = dt, .dt_next = dt});
        }
        if (mode_ == "history") {
            auto history = ctx.core().history;
            const std::string h = history.open("u");
            history.append(h, u);
            if (dt > 0.3) return fem::reject(0.25);
            const auto n = static_cast<std::size_t>(history.info(h).entries);
            // Entry 0 is the newest; the one before it is the previous state.
            const fem::Vector newest = history.read(h, 0, {.count = std::min<std::int64_t>(2, n)});
            if (newest.values()[0] != u.values()[0]) throw fem::Error(fem::codes::store::history_range, "not the newest");
            const auto& entries = newest.info()["entries"];
            if (n > 1) {
                const fem::Vector before(ctx.wire().object(entries[1]["values"]["x"]["header"]));
                if (before.values()[0] != last_) throw fem::Error(fem::codes::store::history_range, "not the one before");
            }
            const auto when = history.times(h);
            if (when.times.size() != n || when.steps.size() != n)
                throw fem::Error(fem::codes::store::history_range, "a time and a step for every entry");
            last_ = u.values()[0];
            const fem::Vector sum = history.combine(h, std::vector<double>(n, 1.0));
            std::ranges::copy(sum.values(), out.u_new().begin());
            return fem::accept({.dt_taken = dt, .dt_next = dt});
        }
        if (mode_ == "no_next") return fem::accept({.dt_taken = dt});
        if (mode_ == "nan_next") return fem::accept({.dt_taken = dt, .dt_next = std::nan("")});
        if (mode_ == "nan_reject") return fem::reject(std::nan(""));
        if (mode_ == "nan_metric") {
            ctx.metrics["error"] = std::nan("");
            std::ranges::copy(u.values(), out.u_new().begin());
            return fem::accept({.dt_taken = dt, .dt_next = dt});
        }
        if (mode_ == "inf_param") ctx.core().vector.combine({{std::numeric_limits<double>::infinity(), u}}, out.u_new());
        if (mode_ == "no_time") (void)ctx.core().assemble.force();
        if (mode_ == "too_long") {
            std::ranges::copy(u.values(), out.u_new().begin());
            return fem::accept({.dt_taken = 2 * dt, .dt_next = dt});
        }
        if (mode_ == "newton") {
            // Backward Euler: M (u_new - u) / dt + K u_new + f = 0.
            if (in.time_unit() != "s") return fem::stop("a step without its unit");
            const fem::Vector b = ctx.core().assemble.action("M", u, -1.0 / dt);
            fem::NonlinearSolveOptions o;
            o.terms = {{1.0 / dt, "M"}, {1.0, "K"}};
            o.b = b;
            o.line_search = true;
            o.allow_failure = true;
            const fem::Vector next = ctx.core().nonlinear.solve(u, in.t() + dt, out.u_new(), o);
            if (!next.info().value("converged", false)) return fem::reject(0.5 * dt);
            return fem::accept({.dt_taken = dt, .dt_next = dt});
        }
        if (mode_ == "term") {
            const fem::Vector f = ctx.core().assemble.term_vector(text_, {.coefficients = {{"k", u}}});
            std::ranges::copy(f.values(), out.u_new().begin());
            return fem::accept({.dt_taken = dt, .dt_next = dt});
        }
        if (mode_ == "expr") {
            const auto v = ctx.core().form.eval(text_, std::vector<double>{3.0}, {.of = "a", .t = 1.0});
            out.u_new()[0] = v.at(0);
            return fem::accept({.dt_taken = dt, .dt_next = dt});
        }
        if (mode_ == "ext") {
            const fem::Vector rho(ctx.ext("ext.mylab.material.density.eval", {{"x", u}}, {{"kind", "steel"}}));
            std::ranges::copy(rho.values(), out.u_new().begin());
            return fem::accept({.dt_taken = dt, .dt_next = dt});
        }
        throw fem::Error("test.services.mode", fem::Category::invalid_params, mode_);
    }

private:
    std::string mode_, text_;
    double last_ = 0;
};

FEM_MODULE(Services)
