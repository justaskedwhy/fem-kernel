// TODO: what this mesher does. For now: a rectangle of equal quads.
//
// For other cells, name them in `cell_types` of [capabilities] and in the blocks below: "tri"
// with "line" in 2D, "tet" with "tri" or "hex" with "quad" in 3D. For curved cells of order 2,
// set `max_order` too and give the nodes on the edges as well (guide, page Mesher).
#include <fem/sdk.hpp>

class @class@ : public fem::Mesher {
public:
    void configure(fem::Ctx&, const fem::Params& p) override { cells_ = pair(p.get<fem::json>("cells", 8)); }

    // Builds the mesh.
    //
    // in.geometry(): the [geometry] table of the problem. A length is a number, or text such
    //     as "2 m"; fem::Quantity reads it. File paths are absolute.
    // in.length_unit(): the unit of length of the problem, such as "m"; "1" when it has none.
    //     A mesh may be in another one: the kernel scales it.
    // Set out.mesh, and out.refcells for cell types of your own.
    void generate(fem::Ctx&, const fem::mesher::GenerateIn& in, fem::mesher::GenerateOut& out) override {
        const std::string own = in.length_unit().empty() ? "1" : in.length_unit();
        const auto size = lengths(in.geometry().get<fem::json>("size", 1.0), own);
        const auto origin = lengths(in.geometry().get<fem::json>("origin", 0.0), own);
        // The unit the problem uses here, if any; all of them must be the same.
        std::string unit = own;
        for (const auto* list : {&origin, &size})
            for (const auto& q : *list)
                if (q.unit != own) unit = q.unit;
        for (const auto* list : {&origin, &size})
            for (const auto& q : *list)
                if (q.unit != unit && q.value != 0.0)
                    throw fem::Error(fem::codes::schema::invalid, "[geometry] size and origin need one unit");

        // TODO: your mesh. The nodes of a quad come in the order (0,0) (1,0) (0,1) (1,1).
        const int nx = cells_[0].get<int>(), ny = cells_[1].get<int>();
        std::vector<double> points;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i)
                points.insert(points.end(), {origin[0].value + size[0].value * i / nx,
                                             origin[1].value + size[1].value * j / ny});
        const auto node = [&](int i, int j) { return j * (nx + 1) + i; };
        fem::Mesh::Block quads{"quad", 4}, sides{"line", 2};
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
                quads.connectivity.insert(quads.connectivity.end(),
                                          {node(i, j), node(i + 1, j), node(i, j + 1), node(i + 1, j + 1)});
        // Tags are what a problem file calls the parts, as in `on = "left"`.
        const auto side = [&](int tag, int a, int b) {
            sides.connectivity.insert(sides.connectivity.end(), {a, b});
            sides.tags.push_back(tag);
        };
        for (int j = 0; j < ny; ++j) side(1, node(0, j), node(0, j + 1));
        for (int j = 0; j < ny; ++j) side(2, node(nx, j), node(nx, j + 1));
        for (int i = 0; i < nx; ++i) side(3, node(i, 0), node(i + 1, 0));
        for (int i = 0; i < nx; ++i) side(4, node(i, ny), node(i + 1, ny));
        out.mesh(fem::Mesh::build(2, points, unit, {quads}, {sides},
                                  {{1, "left"}, {2, "right"}, {3, "bottom"}, {4, "top"}}));
    }

private:
    // One entry per axis, from one for both or a list of two.
    static fem::json pair(const fem::json& v) { return v.is_array() ? v : fem::json::array({v, v}); }

    static std::vector<fem::Quantity> lengths(const fem::json& v, const std::string& unit) {
        std::vector<fem::Quantity> out;
        for (const auto& x : pair(v))
            out.push_back(x.is_string() ? fem::Quantity(x.get<std::string>(), unit) : fem::Quantity(x.get<double>(), unit));
        return out;
    }

    fem::json cells_ = {8, 8};
};

FEM_MODULE(@class@)
