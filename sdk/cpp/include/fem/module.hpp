#pragma once
/// What every module type shares. The generated base classes (`fem::Linalg`,
/// `fem::TimeIntegrator`, ...) derive from `fem::Module`.
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <fem_module.h>

#include <fem/ctx.hpp>

namespace fem {

/// One port of an operation.
struct PortSpec {
    std::string_view name;
    /// The PXF type; the first one where several are allowed.
    std::string_view type;
    bool list = false;
    bool optional = false;
    /// False: a JSON value next to the ports.
    bool object = true;
};

/// One param of an operation.
struct ParamSpec {
    std::string_view name;
    /// `number`, `int`, `string` or `string[]`.
    std::string_view type;
};

/// One operation of an interface.
struct OperationSpec {
    std::string_view name;
    bool required = false;
    std::vector<PortSpec> inputs;
    std::vector<PortSpec> outputs;
    std::vector<ParamSpec> params{};

    /// Throws `schema.invalid` when a param of a call has another type.
    void check(const json& params) const;
};

/// One module interface.
struct InterfaceSpec {
    std::string_view type;
    std::string_view id;
    std::vector<OperationSpec> operations;

    const OperationSpec* find(std::string_view operation) const;
};

/// The hooks of the kernel: fixed points inside a stage where it calls a module
/// (D-145). `find("output.interpolate")` has the signature of one.
const InterfaceSpec& hook_specs();

/// The answer of a time step (D-101, D-103).
struct StepResult {
    enum class Status { accepted, rejected, stop } status = Status::accepted;
    /// The size to try next.
    std::optional<double> dt_next{};
    /// The size used, when it is not the one asked for.
    std::optional<double> dt_taken{};
    std::string reason{};

    json to_json() const;
};

/// What `accept` needs, by name: one in the place of the other gives a wrong time
/// without a word.
struct Accepted {
    /// The size the step had, `in.dt()` or less.
    double dt_taken = std::numeric_limits<double>::quiet_NaN();
    /// The size to try next.
    double dt_next = std::numeric_limits<double>::quiet_NaN();
};

/// The step is good: `fem::accept({.dt_taken = dt, .dt_next = in.dt()})`. Both sizes are
/// needed; one that is missing, not above zero or not finite throws `step.bad_status`.
StepResult accept(const Accepted& sizes);
/// The step is not good enough: try again with `dt_next`, which is above zero and finite.
StepResult reject(double dt_next, std::string reason = {});
/// End the run here, as wanted (a steady state, an event). With a new state, `dt_taken` is the
/// size its step had, when that is not `in.dt()`. Without one, the run ends at the state that
/// the step began with.
StepResult stop(std::string reason = {}, std::optional<double> dt_taken = {});

/// The inputs of a call. The generated classes add a function per port and param.
class In {
public:
    In(Ctx& ctx, const json& params);

    /// Whether an object is connected to the port.
    bool has(const std::string& port) const { return inputs_->contains(port); }
    /// The object at a port. `std::nullopt` when the port is not connected.
    std::optional<Object> find(const std::string& port) const;
    /// The array at a port of type `Array`.
    Array array(const std::string& port) const;
    std::optional<Array> maybe_array(const std::string& port) const {
        if (!has(port)) return std::nullopt;
        return array(port);
    }
    /// The object at a port, or `host.port_type`.
    Object object(const std::string& port) const;
    /// All objects of a list port.
    std::vector<Object> objects(const std::string& port) const;
    /// A param of the call, or a JSON input; null when it was not given.
    const json& value(const std::string& name) const;

    template <class T>
    T param(const std::string& name, T fallback) const {
        const json& v = value(name);
        return v.is_null() ? std::move(fallback) : v.get<T>();
    }
    /// The unit of `t`, `dt` and the other times of the call, such as "s"; "1" in a
    /// problem without units.
    std::string time_unit() const { return param<std::string>("time_unit", "1"); }
    template <class T>
    std::optional<T> maybe(const std::string& port) const {
        auto o = find(port);
        if (!o) return std::nullopt;
        return T(std::move(*o));
    }
    template <class T>
    std::vector<T> list(const std::string& port) const {
        std::vector<T> out;
        for (auto& o : objects(port)) out.emplace_back(std::move(o));
        return out;
    }

private:
    Ctx* ctx_;
    const json* params_;
    const json* inputs_;
};

/// The outputs of a call. The generated classes add functions per port.
class Out {
public:
    Out(Ctx& ctx, const In& in, const OperationSpec& op) : ctx_(&ctx), in_(&in), op_(&op) {}

    /// Sets the object at a port.
    void set(const std::string& port, Object o);
    /// Sets the objects of a list port.
    void set(const std::string& port, std::vector<Object> list);
    /// Sets a port of type `Array`: values, or indices.
    void set_array(const std::string& port, Array a);
    /// Sets a JSON output, such as `files` of a writer.
    void value(const std::string& name, json v) { values_[name] = std::move(v); }

    /// A zeroed vector in kernel memory to fill in place.
    std::span<double> vector(const std::string& port, std::size_t n, const std::string& unit);
    /// The same with the size and unit of input `like`; asked twice, it is the
    /// same memory.
    std::span<double> vector_like(const std::string& port, const std::string& like);

    /// The result of the call: checks that nothing is missing.
    json finish(std::optional<StepResult> step = {});

private:
    const PortSpec* port(const std::string& name) const;

    Ctx* ctx_;
    const In* in_;
    const OperationSpec* op_;
    std::map<std::string, Object> objects_;
    std::map<std::string, std::span<double>> vectors_;
    json values_ = json::object();
};

/// The base of all module types. The kernel makes one object per slot and calls it
/// from one thread at a time; only `eval_cells`, `eval_facets` and `eval_action` of
/// a formulation may run on several threads at once.
class Module {
public:
    Module() = default;
    virtual ~Module() = default;
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;

    /// Once, before the first operation.
    virtual void configure(Ctx&, const Params&) {}
    /// Once, at the end of the run.
    virtual void shutdown(Ctx&) {}
    /// What to keep in a checkpoint, and what to do with it after a restart.
    virtual json checkpoint(Ctx&) { return nullptr; }
    virtual void restore(Ctx&, const json&) {}

    /// For the SDK: the interface, and the operations it can do.
    virtual const InterfaceSpec& interface() const = 0;
    virtual json dispatch(Ctx& ctx, const std::string& operation, const json& params);
    /// Requests of a tier-T2 kernel that are not operations (`kernel.eval`).
    virtual json raw(Ctx& ctx, const std::string& method, const json& params);

    const std::map<std::string, std::function<void(Ctx&, const In&, Out&)>>& services() const {
        return services_;
    }

protected:
    /// Declares a service of the module, as in `[[provides.service]]` of the
    /// manifest; call it in the constructor. `outputs` maps port names to types.
    void provide(const std::string& name, const std::map<std::string, std::string>& outputs,
                 std::function<void(Ctx&, const In&, Out&)> fn);

    /// Answers a hook of the kernel, as in `[[provides.hook]]` of the manifest; call it
    /// in the constructor. A module of any type can:
    /// `hook("output.interpolate", [](Ctx&, const In& in, Out& out) { ... })`.
    void hook(const std::string& name, std::function<void(Ctx&, const In&, Out&)> fn);

    [[noreturn]] void not_implemented(std::string_view operation) const;

private:
    std::map<std::string, std::function<void(Ctx&, const In&, Out&)>> services_;
    std::map<std::string, OperationSpec> service_specs_;
    /// Texts that the specs point to.
    std::vector<std::unique_ptr<std::string>> names_;
};

/// The base of modules that fill no stage (`type = "provider"`): they have only the
/// hooks and services that their constructor declares (D-145).
class Provider : public Module {
public:
    const InterfaceSpec& interface() const final;
    template <class X>
    static std::vector<std::string> implemented() {
        return {};
    }
};
const InterfaceSpec& provider_spec();

/// How a module is built and what it calls itself; `FEM_MODULE` fills it in.
struct ModuleInfo {
    std::unique_ptr<Module> (*make)();
    /// Operations the class has a function for.
    std::vector<std::string> (*operations)();
    const char* id;
    const char* version;
};

/// A module that is running, behind a kernel or a FakeKernel.
class Session {
public:
    Session(const ModuleInfo& info, Link& link, std::string transport);
    ~Session();

    /// Answers one request; throws `fem::Error`.
    json handle(const std::string& method, const json& params);
    /// Ends the module, the first time.
    void shutdown();

    Ctx& ctx() noexcept { return *ctx_; }
    Module& module() noexcept { return *module_; }

private:
    json initialize(const json& params);
    void hand_over(const json& output);

    ModuleInfo info_;
    std::string transport_;
    std::unique_ptr<Ctx> ctx_;
    std::unique_ptr<Module> module_;
    bool shut_down_ = false;
};

namespace detail {
/// Runs a T1 module until the kernel ends it; the exit code of `main`.
int serve(const ModuleInfo& info) noexcept;
/// Fills the table of a T2 module; the return code of `fem_module_open_v1`.
int open(const ModuleInfo& info, fem_module_v1* table) noexcept;
}  // namespace detail

}  // namespace fem

#ifndef FEM_MODULE_ID
#define FEM_MODULE_ID ""
#endif
#ifndef FEM_MODULE_VERSION
#define FEM_MODULE_VERSION "0.0.0"
#endif

#define FEM_MODULE_INFO_(X)                                                                       \
    ::fem::ModuleInfo{[]() -> std::unique_ptr<::fem::Module> { return std::make_unique<X>(); },   \
                      [] { return X::template implemented<X>(); }, FEM_MODULE_ID, FEM_MODULE_VERSION}

/// `FEM_MODULE(MySolver)`, once per module: makes the program of a T1 module or the
/// entry point of a T2 module, as `TIER` in CMake says.
#if defined(FEM_TIER_T1)
#define FEM_MODULE(X) \
    int main() { return ::fem::detail::serve(FEM_MODULE_INFO_(X)); }
#else
#define FEM_MODULE(X)                                                                          \
    extern "C" __attribute__((visibility("default"))) int fem_module_open_v1(fem_module_v1* out) {      \
        return ::fem::detail::open(FEM_MODULE_INFO_(X), out);                                  \
    }
#endif
