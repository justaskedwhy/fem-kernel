// TODO: what this mesher does. For now: a square of equal quads.
#include <fem/sdk.hpp>

class @class@ : public fem::Mesher {
public:
    void configure(fem::Ctx&, const fem::Params& p) override { n_ = p.get("cells", 8); }

    // Builds the mesh.
    //
    // in.geometry(): the [geometry] table of the problem. Its values are numbers with
    //     units as text, such as "2 m"; fem::Quantity reads them. File paths are absolute.
    // Set out.mesh, and out.refcells for cell types of your own.
    void generate(fem::Ctx&, const fem::mesher::GenerateIn&, fem::mesher::GenerateOut& out) override {
        // TODO: your mesh. The nodes of a quad come in the order (0,0) (1,0) (0,1) (1,1).
        std::vector<double> points;
        for (int j = 0; j <= n_; ++j)
            for (int i = 0; i <= n_; ++i) points.insert(points.end(), {double(i) / n_, double(j) / n_});
        fem::Mesh::Block quads{"quad", 4}, left{"line", 2};
        for (int j = 0; j < n_; ++j) {
            const int row = j * (n_ + 1), next = row + n_ + 1;
            for (int i = 0; i < n_; ++i)
                quads.connectivity.insert(quads.connectivity.end(), {row + i, row + i + 1, next + i, next + i + 1});
            left.connectivity.insert(left.connectivity.end(), {row, next});
            left.tags.push_back(1);
        }
        // Tags are what a problem file calls the parts: here `left`.
        out.mesh(fem::Mesh::build(2, points, "m", {quads}, {left}, {{1, "left"}}));
    }

private:
    int n_ = 8;
};

FEM_MODULE(@class@)
