// TODO: what this space does. For now: one node per mesh node, as for linear elements.
#include <fem/sdk.hpp>

class @class@ : public fem::FunctionSpace {
public:
    // Numbers the global dofs.
    //
    // in.mesh(): the mesh. in.elements(): an ElementSpec per block of cells.
    // in.components(): how many numbers the field has in each node (block_size).
    // Set out.parts: cell_nodes (cells, nodes of one) and, where the space has them,
    // extraction matrices, NURBS weights and constraints.
    void build(fem::Ctx&, const fem::function_space::BuildIn& in, fem::function_space::BuildOut& out) override {
        const fem::Mesh mesh = in.mesh();
        const fem::json per_vertex{{"vertex", 1}, {"edge", 0}, {"face", 0}, {"cell", 0}};
        const fem::json element = in.elements().at(0).meta();
        // Cells with nodes at their vertices only.
        const bool straight = mesh.meta().at("cell_blocks").at(0).value("order", 1) == 1;
        if (mesh.num_blocks() != 1 || element.at("dofs_per_entity") != per_vertex || !straight ||
            mesh.meta().value("hanging_faces", false))
            throw fem::Error(fem::codes::module::not_implemented,
                             "only linear elements on one block of straight cells that meet face to face");
        // TODO: your numbering. Cells that share a dof give it the same number.
        auto parts = fem::SpaceParts::with_meta({{"num_nodes", mesh.points().extent(0)},
                                                 {"num_dofs", mesh.points().extent(0) * in.components()}, {"block_size", in.components()}});
        parts.set("cell_nodes", mesh.at("blocks/0/connectivity"));
        parts.set("node_coords", mesh.at("points"));
        out.parts(std::move(parts));
    }

    // Optional: interpolate, transfer, geometry and extract, for spaces that do these
    // better than the kernel; say so in [capabilities].
};

FEM_MODULE(@class@)
