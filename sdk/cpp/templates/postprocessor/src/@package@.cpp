// TODO: what is computed from the solution. For now: its extremes, and cell numbers.
#include <algorithm>
#include <numeric>

#include <fem/sdk.hpp>

class @class@ : public fem::Postprocessor {
public:
    // Called for every field at every output time.
    //
    // in.solution(): the dofs. in.mesh(): the mesh. in.space(): the DofMap, when
    // [capabilities] has needs_space = true.
    // Set out.fields; out.scalars, numbers for the report; and out.indicator, an error per
    // cell, for modules that drive refinement.
    void run(fem::Ctx&, const fem::postprocessor::RunIn& in, fem::postprocessor::RunOut& out) override {
        const fem::Solution solution = in.solution();
        const auto u = solution.values();
        const fem::Mesh mesh = in.mesh();
        std::size_t cells = 0;
        for (std::size_t b = 0; b < mesh.num_blocks(); ++b) cells += mesh.blocks_connectivity(b).extent(0);
        // TODO: your quantities.
        std::vector<double> number(cells);
        std::iota(number.begin(), number.end(), 0.0);
        auto field = fem::Field::with_meta({{"name", "number"}, {"location", "cell"}});
        field.set("values", fem::Array(std::move(number), "1"));
        out.fields({field});
        const auto [low, high] = std::ranges::minmax(u);
        out.scalars({{"min", low}, {"max", high}});
    }
};

FEM_MODULE(@class@)
