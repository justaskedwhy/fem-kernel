// TODO: what this module answers. For now: the solution between two steps, on a line.
#include <fem/sdk.hpp>

class @class@ : public fem::Provider {
public:
    @class@() {
        // The unknowns at an output time between two steps.
        //
        // t: the output time. times: the time of every state, the newest first, with t
        // between the first two. dt: the steps between them. valid: how many states there
        // are, at least 2 and at most the `states` of fem-module.toml. values: the unknowns
        // at each of the times. rates and d2: their time derivatives; only there when the
        // problem's state has them, which in.has("rates") says.
        // Set u: the unknowns at t.
        hook("output.interpolate", [](fem::Ctx&, const fem::In& in, fem::Out& out) {
            const auto states = in.list<fem::Vector>("values");
            const auto t = in.param<double>("t", 0.0);
            const auto times = in.param<std::vector<double>>("times", {});
            const auto dt = in.param<std::vector<double>>("dt", {});
            const double s = (t - times.at(1)) / dt.at(0);
            // TODO: your formula. It must give the states themselves at both ends of the step.
            std::vector<double> u(states.at(0).size());
            for (std::size_t i = 0; i < u.size(); ++i) u[i] = s * states[0][i] + (1 - s) * states[1][i];
            out.set("u", fem::Vector(std::move(u), states[0].unit()));
        });
    }
};

FEM_MODULE(@class@)
