// TODO: what this space does. For now: one dof per mesh node, as for linear elements.
#include <fem/sdk.hpp>

class @class@ : public fem::FunctionSpace {
public:
    // Numbers the global dofs.
    //
    // in.mesh(): the mesh. in.elements(): an ElementSpec per block of cells.
    // Set out.parts: cell_dofs (cells, local dofs) and, where the space has them,
    // extraction matrices, NURBS weights and constraints.
    void build(fem::Ctx&, const fem::function_space::BuildIn& in, fem::function_space::BuildOut& out) override {
        const fem::Mesh mesh = in.mesh();
        const fem::json per_vertex{{"vertex", 1}, {"edge", 0}, {"face", 0}, {"cell", 0}};
        if (mesh.num_blocks() != 1 || in.elements().at(0).meta().at("dofs_per_entity") != per_vertex)
            throw fem::Error(fem::codes::module::not_implemented, "only linear elements, one block of cells");
        // TODO: your numbering. Cells that share a dof give it the same number.
        auto parts = fem::SpaceParts::with_meta({{"num_dofs", mesh.points().extent(0)}, {"block_size", 1}});
        parts.set("cell_dofs", mesh.at("blocks/0/connectivity"));
        parts.set("dof_coords", mesh.at("points"));
        out.parts(std::move(parts));
    }

    // Optional: interpolate, transfer, geometry and extract, for spaces that do these
    // better than the kernel; say so in [capabilities].
};

FEM_MODULE(@class@)
