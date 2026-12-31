#include <fem/codes.hpp>
#include <fem/module.hpp>
#include <fem/transport.hpp>
#include <fem/version.hpp>

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>

namespace fem {

const OperationSpec* InterfaceSpec::find(std::string_view operation) const {
    for (const auto& o : operations)
        if (o.name == operation) return &o;
    return nullptr;
}

// ---------------------------------------------------------------- steps

json StepResult::to_json() const {
    static constexpr const char* names[] = {"accepted", "rejected", "stop"};
    json r = {{"status", names[static_cast<int>(status)]}};
    if (dt_next) r["dt_next"] = *dt_next;
    if (dt_taken) r["dt_taken"] = *dt_taken;
    if (!reason.empty()) r["reason"] = reason;
    return r;
}

namespace {

double size(const char* call, const char* name, double dt, bool zero = false) {
    if (std::isfinite(dt) && (dt > 0 || (zero && dt == 0))) return dt;
    throw Error(codes::step::bad_status,
                std::string(call) + ": " + name + " is " + (std::isnan(dt) ? "missing or not a number" : json(dt).dump()) +
                    "; give a size above zero");
}

}  // namespace

StepResult accept(const Accepted& a) {
    return {StepResult::Status::accepted, size("accept", "dt_next", a.dt_next), size("accept", "dt_taken", a.dt_taken), {}};
}
StepResult reject(double dt_next, std::string reason) {
    return {StepResult::Status::rejected, size("reject", "dt_next", dt_next), {}, std::move(reason)};
}
StepResult stop(std::string reason, std::optional<double> dt_taken) {
    if (dt_taken) size("stop", "dt_taken", *dt_taken, true);
    return {StepResult::Status::stop, {}, dt_taken, std::move(reason)};
}

// --------------------------------------------------------------- inputs

namespace {

const json none = nullptr;
const json no_inputs = json::object();

std::string item(const std::string& port, std::size_t i) {
    return i == 0 ? port : port + "[" + std::to_string(i) + "]";
}

}  // namespace

In::In(Ctx& ctx, const json& params) : ctx_(&ctx), params_(&params), inputs_(&no_inputs) {
    if (const auto i = params.find("inputs"); i != params.end() && i->is_object()) inputs_ = &*i;
}

std::optional<Object> In::find(const std::string& port) const {
    const auto i = inputs_->find(port);
    if (i == inputs_->end()) return std::nullopt;
    return ctx_->wire().object(i->at("header"));
}

Object In::object(const std::string& port) const {
    if (auto o = find(port)) return std::move(*o);
    throw Error(codes::host::port_type, "nothing is connected to the input " + port);
}

Array In::array(const std::string& port) const {
    const Object o = object(port);
    return o.has("values") ? o.at("values") : o.at("indices");
}

std::vector<Object> In::objects(const std::string& port) const {
    std::vector<Object> out;
    for (std::size_t i = 0;; ++i) {
        auto o = find(item(port, i));
        if (!o) return out;
        out.push_back(std::move(*o));
    }
}

const json& In::value(const std::string& name) const {
    const auto i = params_->find(name);
    return i == params_->end() ? none : *i;
}

// -------------------------------------------------------------- outputs

const PortSpec* Out::port(const std::string& name) const {
    const auto base = name.substr(0, name.find('['));
    for (const auto& p : op_->outputs)
        if (p.name == base) return &p;
    std::string have;
    for (const auto& p : op_->outputs) have += (have.empty() ? "" : ", ") + std::string(p.name);
    throw Error(codes::host::port_type, std::string(op_->name) + " has no output " + name + "; the outputs are: " +
                                            (have.empty() ? "none" : have));
}

void Out::set(const std::string& name, Object o) {
    const PortSpec* p = port(name);
    if (o.type() != p->type && !p->type.empty())
        throw Error(codes::host::port_type, "output " + name + " is a " + o.type() + ", must be " +
                                                std::string(p->type));
    vectors_.erase(name);
    objects_.insert_or_assign(name, std::move(o));
}

void Out::set(const std::string& name, std::vector<Object> list) {
    for (std::size_t i = 0; i < list.size(); ++i) set(item(name, i), std::move(list[i]));
}

void Out::set_array(const std::string& name, Array a) {
    Object o("Array");
    const bool index = a.dtype() == DType::i32;
    if (!index && a.unit().empty()) a = a.with_unit("1");
    o.set(index ? "indices" : "values", std::move(a));
    set(name, std::move(o));
}

std::span<double> Out::vector(const std::string& name, std::size_t n, const std::string& unit) {
    if (const auto i = vectors_.find(name); i != vectors_.end() && i->second.size() == n) return i->second;
    const Buffer<double> b = ctx_->alloc<double>({n}, unit.empty() ? "1" : unit);
    Object v("Vector");
    v.set("values", b);
    set(name, std::move(v));
    return vectors_[name] = b.span();
}

std::span<double> Out::vector_like(const std::string& name, const std::string& like) {
    if (const auto i = vectors_.find(name); i != vectors_.end()) return i->second;
    const Object o = in_->object(like);
    const Array& a = o.at("values");
    return vector(name, a.size(), a.unit());
}

json Out::finish(std::optional<StepResult> step) {
    using Status = StepResult::Status;
    const bool rejected = step && step->status == Status::rejected;
    if (rejected) objects_.clear();  // a rejected step has no new state
    if (step && step->status == Status::stop && !objects_.contains("state_new")) {
        // Stopping without a new state ends the run at the present one.
        if (!step->dt_taken) step->dt_taken = 0.0;
        const auto state = in_->objects("state");
        for (std::size_t i = 0; i < state.size(); ++i) objects_.insert_or_assign(item("state_new", i), state[i]);
    }
    json result = values_;
    if (step) result["result"] = step->to_json();
    json outputs = json::object();
    for (const auto& [name, o] : objects_) outputs[name] = ctx_->wire().put(o);
    if (!rejected) {
        for (const auto& p : op_->outputs) {
            const std::string name(p.name);
            if (p.optional || (p.list && name != "state_new") || outputs.contains(name) || result.contains(name)) continue;
            throw Error(codes::host::port_type, std::string(op_->name) + " set no " + name);
        }
    }
    result["outputs"] = std::move(outputs);
    if (!ctx_->metrics.empty()) {
        detail::check_finite(ctx_->metrics, "ctx.metrics");
        result["metrics"] = ctx_->metrics;
    }
    return result;
}

void OperationSpec::check(const json& given) const {
    const auto fits = [](const json& v, std::string_view type) {
        if (type.ends_with('?')) type.remove_suffix(1);
        if (type == "number") return v.is_number();
        if (type == "int") return v.is_number_integer();
        if (type == "string") return v.is_string();
        if (type == "string[]")
            return v.is_array() && std::all_of(v.begin(), v.end(), [](const json& x) { return x.is_string(); });
        return true;
    };
    const auto look = [&](std::string_view key, const auto& ok, std::string_view want) {
        const auto i = given.find(key);
        if (i == given.end() || i->is_null() || ok(*i)) return;
        throw Error(codes::schema::invalid,
                    std::string(name) + "." + std::string(key) + ": " + i->dump() + " is not a value of type " + std::string(want));
    };
    for (const auto& p : params) look(p.name, [&](const json& v) { return fits(v, p.type); }, p.type);
    for (const auto& p : inputs)
        if (!p.object && !p.list) look(p.name, [](const json& v) { return v.is_structured(); }, "table");
}

// --------------------------------------------------------------- module

json Module::dispatch(Ctx& ctx, const std::string& operation, const json& params) {
    const auto s = services_.find(operation);
    if (s == services_.end()) not_implemented(operation);
    const OperationSpec& op = service_specs_.at(operation);
    op.check(params);
    const In in(ctx, params);
    Out out(ctx, in, op);
    s->second(ctx, in, out);
    return out.finish();
}

json Module::raw(Ctx&, const std::string& method, const json&) { throw UnknownMethod(method); }

void Module::provide(const std::string& name, const std::map<std::string, std::string>& outputs,
                     std::function<void(Ctx&, const In&, Out&)> fn) {
    const auto keep = [&](std::string s) -> std::string_view {
        return *names_.emplace_back(std::make_unique<std::string>(std::move(s)));
    };
    OperationSpec op;
    op.name = keep(name);
    for (const auto& [port, type] : outputs) {
        PortSpec p;
        p.name = keep(port);
        p.optional = type.ends_with('?');
        p.list = type.find("[]") != type.npos;
        p.type = keep(type.substr(0, type.find_first_of("[?")));
        p.object = type_spec(p.type) != nullptr;
        op.outputs.push_back(p);
    }
    service_specs_[name] = std::move(op);
    services_[name] = std::move(fn);
}

void Module::hook(const std::string& name, std::function<void(Ctx&, const In&, Out&)> fn) {
    const OperationSpec* op = hook_specs().find(name);
    if (op == nullptr) throw Error(codes::host::manifest, "the kernel has no hook " + name);
    service_specs_[name] = *op;
    services_[name] = std::move(fn);
}

const InterfaceSpec& provider_spec() {
    static const InterfaceSpec s = {"provider", "provider/1.0", {}};
    return s;
}

const InterfaceSpec& Provider::interface() const { return provider_spec(); }

void Module::not_implemented(std::string_view operation) const {
    throw Error(codes::module::not_implemented, "this module has no operation " + std::string(operation));
}

// -------------------------------------------------------------- session

Session::Session(const ModuleInfo& info, Link& link, std::string transport)
    : info_(info), transport_(std::move(transport)), ctx_(std::make_unique<Ctx>(link)), module_(info.make()) {}

Session::~Session() = default;

json Session::initialize(const json& p) {
    const std::string api = p.value("kernel_api", std::string(kernel_api));
    if (api.substr(0, api.find('.')) != kernel_api.substr(0, kernel_api.find('.')))
        throw Error(codes::schema::unsupported_version, "the kernel speaks API " + api + ", this module's SDK " +
                                                            std::string(sdk_version) + " speaks " +
                                                            std::string(kernel_api))
            .hint("build the module with version " + api.substr(0, api.find('.')) + ".0 or newer of the C++ SDK");
    ctx_->threads_ = std::max(1, p.value("threads", 1));
    ctx_->dev_ = p.value("dev", false);
    ctx_->run_ = p.value("host", json::object()).value("run_id", "") + "\n" + p.value("instance", "");
    std::vector<std::string> operations = info_.operations();
    for (const auto& [name, _] : module_->services()) operations.push_back(name);
    const std::string id = info_.id;
    return {{"kernel_api", kernel_api},
            {"module", id.empty() ? p.value("module", "") : id},
            {"version", info_.version},
            {"interface", module_->interface().id},
            {"pxf", "1.0"},
            {"transport", transport_},
            {"sdk", "fem-sdk-cpp/" + std::string(sdk_version)},
            {"operations", std::move(operations)}};
}

void Session::shutdown() {
    if (std::exchange(shut_down_, true)) return;
    module_->shutdown(*ctx_);
}

void Session::hand_over(const json& output) {
    const auto header = output.find("header");
    if (header == output.end() || !header->contains("arrays")) return;
    std::set<std::string> names;
    for (const auto& [_, a] : header->at("arrays").items())
        names.insert(parse_ref(a.at("ref").get<std::string>()).first);
    for (const auto& n : names) ctx_->wire().link.hand_over(n);
}

json Session::handle(const std::string& method, const json& params) {
    Ctx& ctx = *ctx_;
    ctx.metrics = json::object();
    const ScratchScope scratch;
    struct Forget {
        Wire& w;
        ~Forget() { w.end_call(); }
    } const forget{ctx.wire()};

    if (method == "run") {
        const std::string operation = params.value("operation", "");
        if (const OperationSpec* op = module_->interface().find(operation)) op->check(params);
        json r = module_->dispatch(ctx, operation, params);
        if (const auto o = r.find("outputs"); o != r.end())
            for (const json& output : *o) hand_over(output);
        return r;
    }
    if (method == "initialize") return initialize(params);
    if (method == "configure") {
        module_->configure(ctx, Params(params));
    } else if (method == "shutdown") {
        shutdown();
    } else if (method == "checkpoint") {
        return {{"data", module_->checkpoint(ctx)}};
    } else if (method == "restore") {
        if (const auto d = params.find("data"); d != params.end() && !d->is_null()) module_->restore(ctx, *d);
    } else {
        return module_->raw(ctx, method, params);
    }
    return json::object();
}

}  // namespace fem
