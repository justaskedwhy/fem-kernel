// A provider: it fills no stage, and answers the hook for output between two steps (D-145).
#include <fem/sdk.hpp>

class Between : public fem::Provider {
public:
    Between() {
        hook("output.interpolate", [](fem::Ctx&, const fem::In& in, fem::Out& out) {
            const auto states = in.list<fem::Vector>("values");
            const auto t = in.param<double>("t", 0.0);
            const auto times = in.param<std::vector<double>>("times", {});
            const auto dt = in.param<std::vector<double>>("dt", {});
            const double s = (t - times.at(1)) / dt.at(0);
            std::vector<double> u(states.at(0).size());
            for (std::size_t i = 0; i < u.size(); ++i) u[i] = s * states[0][i] + (1 - s) * states[1][i];
            // Only there when the state has them.
            if (in.has("rates"))
                for (std::size_t i = 0; i < u.size(); ++i) u[i] += in.list<fem::Vector>("rates").at(0)[i];
            out.set("u", fem::Vector(std::move(u), states[0].unit()));
        });
    }
};

FEM_MODULE(Between)
