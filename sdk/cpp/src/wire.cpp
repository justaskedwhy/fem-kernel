#include <fem/codes.hpp>
#include <fem/units.hpp>
#include <fem/wire.hpp>

#include <algorithm>
#include <cstring>

namespace fem {

// ------------------------------------------------------------- segments

void Segments::add(Segment s) {
    const std::scoped_lock g(lock_);
    live_[s.name] = std::move(s);
}

Segment Segments::get(const std::string& name) const {
    const std::scoped_lock g(lock_);
    const auto i = live_.find(name);
    if (i == live_.end()) throw Error(codes::pxf::bad_ref, "unknown segment " + name);
    return i->second;
}

bool Segments::has(const std::string& name) const {
    const std::scoped_lock g(lock_);
    return live_.contains(name);
}

void Segments::closed(const std::string& name) {
    const std::scoped_lock g(lock_);
    if (auto i = live_.find(name); i != live_.end()) {
        waiting_.push_back(std::move(i->second));
        live_.erase(i);
    }
}

void Segments::sweep() {
    const std::scoped_lock g(lock_);
    waiting_.clear();
}

void Segments::clear() {
    const std::scoped_lock g(lock_);
    live_.clear();
    waiting_.clear();
}

std::optional<std::pair<Segment, std::size_t>> Segments::locate(const void* p, std::size_t n) const {
    const auto at = reinterpret_cast<std::uintptr_t>(p);
    const std::scoped_lock g(lock_);
    for (const auto& [_, s] : live_) {
        const auto start = reinterpret_cast<std::uintptr_t>(s.data);
        if (start <= at && at + n <= start + s.size) return std::pair{s, at - start};
    }
    return std::nullopt;
}

std::size_t Segments::size() const {
    const std::scoped_lock g(lock_);
    return live_.size();
}

std::pair<std::string, std::size_t> Link::alloc(std::size_t bytes) {
    const json r = request("core.memory.alloc", {{"bytes", bytes}});
    return {r.at("segment").get<std::string>(), r.value("offset", std::size_t{0})};
}

void Link::hand_over(const std::string&) {}

void Link::cancel() {
    const std::scoped_lock g(stop_lock_);
    stop_.request_stop();
}

bool Link::cancelled() { return stop_token().stop_requested(); }

stop_token Link::stop_token() const {
    const std::scoped_lock g(stop_lock_);
    return stop_.get_token();
}

void Link::begin() {
    const std::scoped_lock g(stop_lock_);
    stop_ = stop_source{};
}

void service_failed(json error) {
    ServiceError e(std::move(error));
    if (e.is(codes::runtime::cancelled)) throw Cancelled();
    throw e;
}

// ----------------------------------------------------------------- wire

std::pair<std::string, std::size_t> parse_ref(const std::string& ref) {
    const auto slash = ref.rfind('/');
    if (ref.starts_with("shm://") && slash > 6 && slash + 1 < ref.size() &&
        ref.find_first_not_of("0123456789", slash + 1) == ref.npos)
        return {ref.substr(6, slash - 6), std::stoull(ref.substr(slash + 1))};
    throw Error(codes::pxf::bad_ref, "\"" + ref + "\" is not shm://<segment>/<offset>");
}

namespace {

std::size_t padded(std::size_t n) { return (n + alignment - 1) / alignment * alignment; }

}  // namespace

Object Wire::object(const json& header, std::string ref, json info) const {
    Object o(header.at("type").get<std::string>(), header.value("meta", json::object()));
    const auto arrays = header.find("arrays");
    if (arrays != header.end() && arrays->is_object()) {
        for (const auto& [path, h] : arrays->items()) {
            const auto [name, offset] = parse_ref(h.at("ref").get<std::string>());
            const Segment s = link.segments.get(name);
            std::string unit;
            if (const auto u = h.find("unit"); u != h.end() && u->is_string()) unit = u->get<std::string>();
            Array a(dtype(h.at("dtype").get<std::string>()), h.at("shape").get<std::vector<std::size_t>>(),
                    unit, s.data + offset);
            if (offset > s.size || a.nbytes() > s.size - offset)
                throw Error(codes::shm::bad_view, path + ": " + std::to_string(a.nbytes()) + " bytes at " +
                                                      std::to_string(offset) + " lie outside segment " + name +
                                                      " of " + std::to_string(s.size) + " bytes");
            a.ended_ = ended_;
            units_[a.data()] = std::move(unit);
            o.arrays_.emplace(path, std::move(a));
        }
    }
    o.ref_ = std::move(ref);
    o.header_ = header;
    o.info_ = std::move(info);
    return o;
}

std::optional<Object> Wire::answer(const json& r) const {
    if (!r.is_object() || !r.contains("header") || !r["header"].is_object()) return std::nullopt;
    json info = json::object();
    for (const auto& [k, v] : r.items())
        if (k != "ref" && k != "type" && k != "header") info[k] = v;
    return object(r["header"], r.value("ref", ""), std::move(info));
}

void Wire::end_call() {
    units_.clear();
    *ended_ = true;
    ended_ = std::make_shared<bool>(false);
}

json Wire::put(const Object& o) {
    // Its name may be that of another object by now.
    for (const auto& [_, a] : o.arrays_) a.check_life();
    if (!o.ref_.empty()) return {{"ref", o.ref_}};
    if (o.header_.is_object()) return {{"type", o.type_}, {"header", o.header_}};
    o.check();

    struct Place {
        std::string segment;
        std::size_t offset = 0;
    };
    std::map<std::string, Place> places;
    std::vector<std::pair<std::string, std::size_t>> copies;
    std::size_t total = 0;
    for (const auto& [path, a] : o.arrays_) {
        if (a.size() > 0) {
            const auto found = link.segments.locate(a.data(), a.nbytes());
            if (found && found->second % alignment == 0) {
                places[path] = {found->first.name, found->second};
                continue;
            }
        }
        copies.emplace_back(path, total);
        total += padded(a.nbytes());
    }
    if (!copies.empty()) {
        const auto [name, base] = link.alloc(std::max(total, alignment));
        std::byte* to = link.segments.get(name).data + base;
        for (const auto& [path, at] : copies) {
            const Array& a = o.arrays_.at(path);
            if (a.nbytes() > 0) std::memcpy(to + at, a.data(), a.nbytes());
            places[path] = {name, base + (a.nbytes() > 0 ? at : 0)};
        }
    }

    json arrays = json::object();
    for (const auto& [path, a] : o.arrays_) {
        const Place& p = places[path];
        json h = {{"dtype", name(a.dtype())},
                  {"shape", a.shape()},
                  {"nbytes", a.nbytes()},
                  {"ref", "shm://" + p.segment + "/" + std::to_string(p.offset)}};
        if (!a.unit().empty()) h["unit"] = a.unit();
        arrays[path] = std::move(h);
    }
    const std::string schema = o.type_ + "/" + std::string(type_spec(o.type_)->version);
    return {{"type", o.type_},
            {"schema", schema},
            {"header",
             {{"pxf_version", "1.0"},
              {"type", o.type_},
              {"schema", schema},
              {"meta", o.meta_},
              {"arrays", std::move(arrays)}}}};
}

std::byte* Wire::alloc(std::size_t bytes, std::string unit) {
    const auto [name, offset] = link.alloc(std::max(bytes, alignment));
    std::byte* p = link.segments.get(name).data + offset;
    units_[p] = std::move(unit);
    return p;
}

std::string Wire::unit_at(const void* p) const {
    // The last array that starts at or before p, when it is in the same segment.
    auto i = units_.upper_bound(p);
    if (i == units_.begin()) return {};
    --i;
    const auto a = link.segments.locate(p, 0), b = link.segments.locate(i->first, 0);
    return a && b && a->first.name == b->first.name ? i->second : std::string{};
}

// ------------------------------------------------------------- requests

json Request::encode(Wire& w, const Earlier& earlier) const {
    const auto one = [&](const Arg& a) -> json {
        if (a.pending_) {
            json r = earlier ? earlier(&a.entry_, nullptr, 0) : json(nullptr);
            if (r.is_null()) throw std::logic_error(method + ": a result of another batch, or of one that has ended; use its value()");
            return r;
        }
        if (a.raw_) {
            if (earlier)
                if (json r = earlier(nullptr, reinterpret_cast<const std::byte*>(a.data_), a.size_ * sizeof(double)); !r.is_null()) return r;
            std::string unit = w.unit_at(a.data_);
            Object v("Vector");
            v.set("values", Array(DType::f64, {a.size_}, unit.empty() ? "1" : std::move(unit),
                                  reinterpret_cast<const std::byte*>(a.data_)));
            return w.put(v);
        }
        if (a.object_) {
            if (earlier) {
                // An object over the memory of an earlier result is that result, when it
                // is one array; a part of a larger one has no values yet.
                for (const auto& [_, array] : a.object_->arrays_) {
                    json r = earlier(nullptr, array.data(), array.nbytes());
                    if (r.is_null()) continue;
                    if (a.object_->arrays_.size() == 1) return r;
                    throw std::logic_error(method + " in a batch uses a " + a.object_->type_ +
                                           " over an array that an earlier call writes, which is filled only when the "
                                           "batch has run: make the call after the batch");
                }
            }
            json r = w.put(*a.object_);
            return r.contains("ref") ? r["ref"] : r;
        }
        return a.name_;
    };
    json p = params;
    for (const auto& [name, a] : objects) p[name] = one(a);
    for (const auto& [name, list] : terms) {
        json l = json::array();
        for (const Term& t : list) l.push_back(json::array({t.c, one(t.x)}));
        p[name] = std::move(l);
    }
    for (const auto& [name, table] : tables) {
        json m = json::object();
        for (const auto& [k, a] : table) m[k] = one(a);
        p[name] = std::move(m);
    }
    return p;
}

void copy_out(const Object& from, std::span<double> to, const std::string& method) {
    const auto v = from.at("values").span<double>();
    if (v.size() != to.size())
        throw Error(codes::pxf::shape, method + ": out has " + std::to_string(to.size()) + " entries, the result " +
                                           std::to_string(v.size()));
    if (v.data() != to.data() && !v.empty()) std::memcpy(to.data(), v.data(), v.size_bytes());
}

void bad_answer(const std::string& method, const std::string& why) {
    throw Error(codes::transport::bad_message, "the answer of " + method + ": " + why);
}

}  // namespace fem
