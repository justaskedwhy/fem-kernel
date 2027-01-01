// TODO: what this mesh transform does. For now: it stretches the mesh along x.
#include <fem/sdk.hpp>

class @class@ : public fem::MeshTransform {
public:
    void configure(fem::Ctx&, const fem::Params& p) override { factor_ = p.get<double>("factor", 1.0); }

    // Makes a new mesh from the one it gets.
    //
    // in.mesh(): the mesh, read-only. in.indicator(): an error per cell, when there is one.
    // Set out.mesh; out.parent, a CellMap, is required when cells were split or merged;
    // out.constraints for hanging nodes.
    void apply(fem::Ctx& ctx, const fem::mesh_transform::ApplyIn& in, fem::mesh_transform::ApplyOut& out) override {
        fem::Mesh mesh = in.mesh();
        // TODO: your transform. This one keeps cells and tags and moves the points.
        const auto old = mesh.points();
        const auto points = ctx.alloc<double>({old.extent(0), 3}, mesh.at("points").unit());
        const auto p = points.view<2>();
        for (std::size_t i = 0; i < old.extent(0); ++i) {
            p(i, 0) = factor_ * old(i, 0);
            p(i, 1) = old(i, 1);
            p(i, 2) = old(i, 2);
        }
        mesh.set("points", points);
        out.mesh(std::move(mesh));
    }

private:
    double factor_ = 1.0;
};

FEM_MODULE(@class@)
