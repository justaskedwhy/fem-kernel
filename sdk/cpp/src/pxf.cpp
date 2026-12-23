#include <fem/codes.hpp>
#include <fem/pxf.hpp>

#include <map>

namespace fem {

Object detail::expect(Object o, std::string_view want) {
    if (o.type() != want)
        throw Error(codes::host::port_type, "found a " + o.type() + " where a " + std::string(want) + " is needed");
    return o;
}

// ------------------------------------------------------------ CsrMatrix

CsrMatrix CsrMatrix::build(std::size_t rows, std::size_t cols, Array indptr, Array indices, Array data,
                           bool symmetric) {
    CsrMatrix a;
    a.edit_meta() = {{"shape", {rows, cols}}};
    if (symmetric) a.edit_meta()["symmetric"] = true;
    a.set("indptr", std::move(indptr)).set("indices", std::move(indices)).set("data", std::move(data));
    a.check();
    return a;
}

std::size_t CsrMatrix::rows() const { return meta().at("shape").at(0).get<std::size_t>(); }
std::size_t CsrMatrix::cols() const { return meta().at("shape").at(1).get<std::size_t>(); }

void CsrMatrix::multiply(std::span<const double> x, std::span<double> y) const {
    if (x.size() != cols() || y.size() != rows())
        throw Error(codes::pxf::shape, "y = A x with A of " + std::to_string(rows()) + " x " + std::to_string(cols()) +
                                           ", x of " + std::to_string(x.size()) + ", y of " + std::to_string(y.size()));
    const auto start = indptr();
    const auto col = indices();
    const auto a = data();
    for (std::size_t i = 0; i < y.size(); ++i) {
        double s = 0.0;
        for (auto k = start[i]; k < start[i + 1]; ++k) s += a[k] * x[col[k]];
        y[i] = s;
    }
}

// ----------------------------------------------------------------- Mesh

namespace {

int dim_of(std::string_view cell_type, int gdim) {
    static const std::map<std::string_view, int> dims = {
        {"point", 0}, {"vertex", 0}, {"line", 1},    {"interval", 1}, {"tri", 2},     {"triangle", 2},  {"quad", 2},
        {"tet", 3},   {"hex", 3},    {"wedge", 3},   {"pyramid", 3},  {"polygon", 2}, {"polyhedron", 3}};
    const auto base = cell_type.substr(0, cell_type.find_last_not_of("0123456789") + 1);
    const auto i = dims.find(base);
    return i == dims.end() ? gdim : i->second;
}

}  // namespace

Mesh Mesh::build(int gdim, const std::vector<double>& points, const std::string& unit, const std::vector<Block>& cells,
                 const std::vector<Block>& facets, const std::map<int, std::string>& tag_names) {
    if (gdim < 1 || gdim > 3 || points.size() % static_cast<std::size_t>(gdim) != 0)
        throw Error(codes::pxf::shape, std::to_string(points.size()) + " coordinates are no points with " +
                                           std::to_string(gdim) + " coordinates each");
    if (cells.empty()) throw Error(codes::pxf::schema, "a mesh needs at least one block of cells");
    const std::size_t g = static_cast<std::size_t>(gdim), n = points.size() / g;
    std::vector<double> xyz(3 * n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t d = 0; d < g; ++d) xyz[3 * i + d] = points[g * i + d];

    Mesh m;
    m.set("points", Array(std::move(xyz), unit, {n, 3}));
    const auto add = [&](const std::string& prefix, const std::vector<Block>& blocks, const char* tags) {
        json list = json::array();
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            const Block& b = blocks[i];
            const std::size_t k = b.nodes_per_cell;
            if (k == 0) throw Error(codes::pxf::shape, "a block of " + b.cell_type + " has nodes_per_cell = 0");
            const std::string at = prefix + "/" + std::to_string(i) + "/";
            m.set(at + "connectivity", Array(b.connectivity, "", {b.connectivity.size() / k, k}));
            if (!b.tags.empty()) m.set(at + tags, Array(b.tags));
            list.push_back({{"cell_type", b.cell_type}, {"order", b.order}});
        }
        return list;
    };
    json meta = {{"dim", dim_of(cells[0].cell_type, gdim)}, {"gdim", gdim}, {"node_ordering", "pxf-1"}};
    meta["cell_blocks"] = add("blocks", cells, "cell_tags");
    if (!facets.empty()) meta["facet_blocks"] = add("facets", facets, "tags");
    for (const auto& [tag, name] : tag_names) meta["tag_names"][std::to_string(tag)] = name;
    m.edit_meta() = std::move(meta);
    m.check();
    return m;
}

std::size_t Mesh::num_facet_blocks() const {
    const auto i = meta().find("facet_blocks");
    return i == meta().end() ? 0 : i->size();
}

}  // namespace fem
