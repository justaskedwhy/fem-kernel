// TODO: the boundary condition. For now: u = rate * t.
#include <fem/sdk.hpp>

class @class@ : public fem::Bc {
public:
    void configure(fem::Ctx&, const fem::Params& p) override { rate_ = p.get<double>("rate", 1.0); }

    // The prescribed values.
    //
    // in.t(): the time. in.points(): (N, gdim), where the constrained dofs sit.
    // in.tags(): the tag of the boundary part of each.
    // Set out.values (N).
    void values(fem::Ctx&, const fem::bc::ValuesIn& in, fem::bc::ValuesOut& out) override {
        // TODO: your values.
        out.values(std::vector<double>(in.points().shape()[0], rate_ * in.t()));
    }

    // Optional: constraints, for conditions that tie dofs to each other, such as periodic
    // ones; add their kind to [capabilities].

private:
    double rate_ = 1.0;
};

FEM_MODULE(@class@)
