#include <fem/codes.hpp>
#include <fem/formulation.hpp>
#include <fem/pxf.hpp>
#include <fem/transport.hpp>

#include <algorithm>

namespace fem {

// ---------------------------------------------------------------- batch

CellBatch::CellBatch(Object o) : CellBatch(std::move(o), "CellBatch") {}

CellBatch::CellBatch(Object o, std::string_view type) : Object(detail::expect(std::move(o), type)) {
    const auto& d = at("detj").shape();
    ncells_ = d.at(0);
    nqp_ = d.at(1);
    dim_ = meta().value("dim", std::size_t{0});
    gdim_ = meta().value("gdim", dim_);
    const auto add = [&](const std::string& field, std::size_t block) {
        for (std::size_t i = 0; i < arguments_.size(); ++i)
            if (arguments_[i].field == field) return i;
        const Array* v = find("basis/" + field + "/values");
        if (v == nullptr) v = find("basis/" + field + "/derivs");
        if (v == nullptr) throw Error(codes::pxf::missing_array, "the batch has no basis for the field " + field);
        arguments_.push_back({field, v->shape().at(1), block});
        return arguments_.size() - 1;
    };
    if (const auto list = meta().find("arguments"); list != meta().end()) {
        bool trial = false;
        for (const json& a : *list) {
            const std::size_t i = add(a.at("field").get<std::string>(), a.value("block_size", std::size_t{1}));
            if (a.at("role") == "test") test_ = i;
            else trial_ = i, trial = true;
        }
        if (!trial) trial_ = test_;
    } else {
        // Without roles: the only field, or the first by name.
        for (const auto& [path, _] : arrays())
            if (path.starts_with("basis/")) add(path.substr(6, path.find('/', 6) - 6), 1);
    }
}

const CellBatch::Argument& CellBatch::test() const {
    if (arguments_.empty()) throw Error(codes::pxf::missing_array, "the batch has no basis functions");
    return arguments_[test_];
}

const CellBatch::Argument& CellBatch::trial() const {
    test();
    return arguments_[trial_];
}

const CellBatch::Argument& CellBatch::argument(std::string_view field) const {
    const detail::Uncounted sdk;
    std::string have;
    for (const auto& a : arguments_) {
        if (a.field == field) return a;
        have += (have.empty() ? "" : ", ") + a.field;
    }
    throw Error(codes::pxf::missing_array, "the batch has no field " + std::string(field) + "; it has: " + have);
}

std::span<const std::int32_t> CellBatch::cells() const {
    const Array* a = find("cells");
    return a != nullptr ? a->span<std::int32_t>() : std::span<const std::int32_t>{};
}

view<const double, 2> CellBatch::weights_detj() const {
    const detail::Uncounted sdk;
    const auto [i, fresh] = computed_.try_emplace("wdet");
    if (fresh) {
        const auto w = at("weights").span<double>();
        const auto d = at("detj").span<double>();
        i->second.resize(d.size());
        for (std::size_t c = 0; c < ncells_; ++c)
            for (std::size_t q = 0; q < nqp_; ++q) i->second[c * nqp_ + q] = w[q] * d[c * nqp_ + q];
    }
    return view<const double, 2>(i->second.data(), ncells_, nqp_);
}

view<const double, 2> CellBatch::basis(std::string_view field) const {
    const detail::Uncounted sdk;
    return at("basis/" + argument(field).field + "/values").view<double, 2>();
}

view<const double, 4> CellBatch::gradients(const std::string& key, const Array& derivs, const Array& inverse) const {
    const auto D = derivs.view<double, 3>();
    const std::size_t L = D.extent(1);
    const auto [i, fresh] = computed_.try_emplace(key);
    if (fresh) {
        i->second.assign(ncells_ * nqp_ * L * gdim_, 0.0);
        const double* G = inverse.span<double>().data();
        double* g = i->second.data();
        for (std::size_t c = 0; c < ncells_; ++c)
            for (std::size_t q = 0; q < nqp_; ++q, G += dim_ * gdim_)
                for (std::size_t l = 0; l < L; ++l, g += gdim_)
                    for (std::size_t d = 0; d < dim_; ++d)
                        for (std::size_t x = 0; x < gdim_; ++x) g[x] += D(q, l, d) * G[d * gdim_ + x];
    }
    return view<const double, 4>(i->second.data(), ncells_, nqp_, L, gdim_);
}

view<const double, 4> CellBatch::grad_basis(std::string_view field) const {
    const detail::Uncounted sdk;
    const std::string at_ = "basis/" + argument(field).field + "/derivs";
    return gradients(at_, at(at_), at("jinv"));
}

view<const double, 3> CellBatch::coefficient(std::string_view name) const {
    const detail::Uncounted sdk;
    const Array& a = at("coefficients/" + std::string(name) + "/values");
    const std::size_t n = ncells_ * nqp_;
    return view<const double, 3>(a.span<double>().data(), ncells_, nqp_, n > 0 ? a.size() / n : 0);
}

view<const double, 4> CellBatch::grad_coefficient(std::string_view name) const {
    const detail::Uncounted sdk;
    const Array& a = at("coefficients/" + std::string(name) + "/grads");
    const std::size_t n = ncells_ * nqp_ * gdim_;
    return view<const double, 4>(a.span<double>().data(), ncells_, nqp_, n > 0 ? a.size() / n : 0, gdim_);
}

view<const double, 3> CellBatch::qp_state(std::string_view name) const {
    const detail::Uncounted sdk;
    const Array& a = at("qp_state/" + std::string(name));
    const std::size_t n = ncells_ * nqp_;
    return view<const double, 3>(a.span<double>().data(), ncells_, nqp_, n > 0 ? a.size() / n : 0);
}

FacetBatch::FacetBatch(Object o) : CellBatch(std::move(o), "FacetBatch") {}

view<const double, 2> FacetBatch::minus_basis(std::string_view field) const {
    const detail::Uncounted sdk;
    return at("minus/basis/" + argument(field).field + "/values").view<double, 2>();
}

view<const double, 4> FacetBatch::minus_grad_basis(std::string_view field) const {
    const detail::Uncounted sdk;
    const std::string at_ = "minus/basis/" + argument(field).field + "/derivs";
    return gradients(at_, at(at_), at("minus/jinv"));
}

// ------------------------------------------------------------- LocalOut

LocalOut::LocalOut(std::size_t cells, std::size_t rows, std::size_t cols, Kind kind, std::span<double> into)
    : cells_(cells), rows_(rows), cols_(cols), kind_(kind), into_(into) {}

std::span<double> LocalOut::part(Part& p, Kind kind, std::vector<std::size_t> shape, std::string_view unit) {
    if (p.used) return p.data;
    std::size_t n = 1;
    for (auto s : shape) n *= s;
    if (kind == kind_ && into_.data() != nullptr) {
        if (into_.size() != n)
            throw Error(codes::pxf::shape, "the kernel has room for " + std::to_string(into_.size()) +
                                               " values, the batch makes " + std::to_string(n));
        p.data = into_;
        std::fill(p.data.begin(), p.data.end(), 0.0);
    } else if (allocate) {
        p.data = allocate(n, std::string(unit));
    } else {
        p.own.assign(n, 0.0);
        p.data = p.own;
    }
    p.used = true;
    p.array = Array(DType::f64, std::move(shape), std::string(unit), reinterpret_cast<const std::byte*>(p.data.data()));
    return p.data;
}

view<double, 3> LocalOut::matrices(std::string_view unit) {
    const detail::Uncounted sdk;
    return view<double, 3>(part(m_, Kind::matrix, {cells_, rows_, cols_}, unit).data(), cells_, rows_, cols_);
}

view<double, 2> LocalOut::vectors(std::string_view unit) {
    const detail::Uncounted sdk;
    return view<double, 2>(part(v_, Kind::vector, {cells_, rows_}, unit).data(), cells_, rows_);
}

std::span<double> LocalOut::scalars() {
    const detail::Uncounted sdk;
    return part(s_, Kind::scalar, {cells_}, "1");
}

view<double, 3> LocalOut::state(std::string_view name) {
    const detail::Uncounted sdk;
    if (batch == nullptr) throw Error(codes::pxf::missing_array, "the batch has no qp_state fields");
    const auto old = batch->qp_state(name);
    const Array& a = batch->at("qp_state/" + std::string(name));
    Part& p = state_[std::string(name)];
    const bool first = !p.used;
    const auto to = part(p, Kind::state, {old.extent(0), old.extent(1), old.extent(2)}, a.unit());
    if (first) std::ranges::copy(a.span<double>(), to.begin());
    return view<double, 3>(to.data(), old.extent(0), old.extent(1), old.extent(2));
}

std::map<std::string, Array> LocalOut::state_arrays() const {
    std::map<std::string, Array> out;
    for (const auto& [name, p] : state_) out.emplace(name, p.array);
    return out;
}

// ---------------------------------------------------------- formulation

void Formulation::eval_facets(Ctx&, const FacetBatch&, LocalOut&) const { not_implemented("local_facets"); }
void Formulation::eval_action(Ctx&, const CellBatch&, std::span<const double>, LocalOut&) const {
    not_implemented("action");
}

json Formulation::dispatch(Ctx& ctx, const std::string& operation, const json& params) {
    const OperationSpec* op = formulation::spec().find(operation);
    if (op == nullptr) return Module::dispatch(ctx, operation, params);
    const In in(ctx, params);
    Out out(ctx, in, *op);
    const auto finish = [&](const CellBatch& b, std::size_t sides, auto&& eval) {
        using Kind = LocalOut::Kind;
        const std::string want = operation == "action" ? "vector" : b.meta().value("out", "");
        const Kind kind = want == "matrix"     ? Kind::matrix
                          : want == "vector"   ? Kind::vector
                          : want == "qp_state" ? Kind::state
                                               : Kind::any;
        LocalOut local(b.ncells(), sides * b.nrows(), sides * b.ncols(), kind);
        local.batch = &b;
        local.allocate = [&](std::size_t n, const std::string& unit) -> std::span<double> {
            return {reinterpret_cast<double*>(ctx.wire().alloc(n * sizeof(double), unit)), n};
        };
        HotPath hot(ctx, operation == "action"         ? "eval_action"
                               : operation == "local_facets" ? "eval_facets"
                                                             : "eval_cells");
        eval(local);
        hot.done();
        const json at = {{"cell_block", b.meta().value("cell_block", 0)}};
        if (const Array* a = local.matrix_array()) {
            Object o("LocalMatrices", at);
            o.set("values", *a);
            out.set("matrices", std::move(o));
        }
        if (const Array* a = local.vector_array()) {
            Object o("LocalVectors", at);
            o.set("values", *a);
            out.set("vectors", std::move(o));
        }
        if (operation != "local") return;
        std::vector<Object> fields;
        for (auto& [name, a] : local.state_arrays()) {
            Object o("Field", {{"location", "qp"}, {"name", name}});
            o.set("values", a);
            fields.push_back(std::move(o));
        }
        out.set("qp_state", std::move(fields));
    };
    if (operation == "local_facets") {
        const FacetBatch b(in.object("block"));
        finish(b, b.interior() ? 2 : 1, [&](LocalOut& l) { eval_facets(ctx, b, l); });
    } else {
        const CellBatch b(in.object("block"));
        if (operation == "action") {
            const Object u = in.object("u");
            finish(b, 1, [&](LocalOut& l) { eval_action(ctx, b, u.at("values").span<double>(), l); });
        } else {
            finish(b, 1, [&](LocalOut& l) { eval_cells(ctx, b, l); });
        }
    }
    return out.finish();
}

json Formulation::raw(Ctx& ctx, const std::string& method, const json& p) {
    if (method != "kernel.eval") throw UnknownMethod(method);
    const auto C = p.at("n_cells").get<std::size_t>(), Q = p.at("n_qp").get<std::size_t>();
    const auto dim = p.at("dim").get<std::size_t>(), gdim = p.at("gdim").get<std::size_t>();
    const Segments& mem = ctx.wire().link.segments;

    json meta = {{"cell_block", 0}, {"dim", dim}, {"gdim", gdim}, {"time", p.value("time", 0.0)}};
    Object o("CellBatch");
    // A buffer the form does not need is empty.
    const auto put = [&](const std::string& path, const std::string& name, std::vector<std::size_t> shape) {
        const Segment s = mem.get(name);
        if (s.size == 0) return;
        std::size_t n = sizeof(double);
        for (auto x : shape) n *= x;
        if (n != s.size)
            throw Error(codes::shm::bad_view, "kernel.eval: " + name + " has " + std::to_string(s.size) + " bytes, needs " +
                                                  std::to_string(n));
        o.set(path, Array(DType::f64, std::move(shape), "1", s.data));
    };
    put("weights", "qweights", {Q});
    put("x", "geom.x", {C, Q, gdim});
    put("detj", "geom.detj", {C, Q});
    put("jinv", "geom.jinv", {C, Q, dim, gdim});
    json arguments = json::array();
    std::size_t i = 0;
    for (const json& b : p.at("basis")) {
        const std::string n = std::to_string(i);
        const auto L = b.at("ndofs").get<std::size_t>();
        put("basis/" + n + "/values", "basis" + n + ".values", {Q, L});
        put("basis/" + n + "/derivs", "basis" + n + ".derivs", {Q, L, b.value("dim", dim)});
        for (const char* role : {"test", "trial"})
            if (p.contains(role) && p[role].is_number_integer() && p[role].get<std::size_t>() == i)
                arguments.push_back({{"field", n}, {"role", role}, {"block_size", b.value("block", 1)}});
        ++i;
    }
    if (!arguments.empty()) meta["arguments"] = std::move(arguments);
    for (std::size_t k = 0;; ++k) {
        const std::string n = std::to_string(k), name = "coef" + n;
        if (!mem.has(name + ".values")) break;
        const std::size_t s = mem.get(name + ".values").size / sizeof(double), g = mem.get(name + ".grads").size / sizeof(double);
        if (C * Q == 0) break;
        put("coefficients/" + n + "/values", name + ".values", {C, Q, s / (C * Q)});
        put("coefficients/" + n + "/grads", name + ".grads", {C, Q, g / (C * Q)});
    }
    o.edit_meta() = std::move(meta);

    const CellBatch batch(std::move(o));
    const std::string kind = p.at("out").get<std::string>();
    const Segment s = mem.get("out");
    using Kind = LocalOut::Kind;
    LocalOut out(C, kind == "scalar" ? 1 : batch.nrows(), batch.ncols(),
                 kind == "matrix" ? Kind::matrix : kind == "vector" ? Kind::vector : Kind::scalar,
                 {reinterpret_cast<double*>(s.data), s.size / sizeof(double)});
    HotPath hot(ctx, "eval_cells");
    eval_cells(ctx, batch, out);
    hot.done();
    return json::object();
}

}  // namespace fem
