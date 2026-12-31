// TODO: what this module solves. For now: -u'' = 1 on (0, 1), u = 0 at both ends.
#include <fem/sdk.hpp>

class @class@ : public fem::Monolithic {
public:
    // Does all the stages of its span by itself.
    //
    // in.params(): what the problem says about these stages. in.mesh(): the mesh, when the
    // span starts after it.
    // Set out.solution (one for each field), and out.mesh when this module made it.
    void run(fem::Ctx&, const fem::monolithic::RunIn& in, fem::monolithic::RunOut& out) override {
        const int n = in.params().get<int>("cells", 8);
        const double h = 1.0 / n;
        // TODO: your method. This one is linear finite elements: 2 on the diagonal and -1
        // next to it, over h, solved by elimination from left to right and back.
        std::vector<double> u(n + 1), c(n + 1);
        for (int i = 1; i < n; ++i) {
            c[i] = 1 / (2 - c[i - 1]);
            u[i] = (h * h + u[i - 1]) * c[i];
        }
        for (int i = n - 1; i > 0; --i) u[i] += c[i] * u[i + 1];

        std::vector<double> points;
        fem::Mesh::Block lines{"line", 2};
        for (int i = 0; i <= n; ++i) points.push_back(i * h);
        for (int i = 0; i < n; ++i) lines.connectivity.insert(lines.connectivity.end(), {i, i + 1});
        out.mesh(fem::Mesh::build(1, points, "m", {lines}));
        out.solution({fem::Solution(fem::Array(std::move(u), "1"))});
    }
};

FEM_MODULE(@class@)
