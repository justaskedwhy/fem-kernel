#pragma once
/// What a module's functions get: the context `ctx`.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <fem/allocs.hpp>
#include <fem/services.hpp>
#include <fem/stop_token.hpp>
#include <fem/wire.hpp>

namespace fem {

class Ctx;

namespace detail {
[[noreturn]] void lost(const json& value, const std::string& name, const char* why);

template <class T>
struct is_vector : std::false_type {};
template <class T, class A>
struct is_vector<std::vector<T, A>> : std::true_type {};

/// Throws when `T` cannot hold the number `v` as it is.
template <class T>
void check_number(const json& v, const std::string& name) {
    if constexpr (is_vector<T>::value) {
        if (v.is_array())
            for (std::size_t i = 0; i < v.size(); ++i)
                check_number<typename T::value_type>(v[i], name + "[" + std::to_string(i) + "]");
    } else if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
        if (v.is_boolean()) lost(v, name, "is true or false, and the module reads a number");
        if (!v.is_number()) return;
        if constexpr (std::is_integral_v<T>) {
            constexpr const char* range = "is out of the range of the integer that the module reads";
            const auto fits = [&](auto x) {
                using L = std::numeric_limits<T>;
                if constexpr (std::is_signed_v<decltype(x)>) {
                    if (x < 0) return std::is_signed_v<T> && x >= static_cast<std::int64_t>(L::min());
                }
                return static_cast<std::uint64_t>(x) <= static_cast<std::uint64_t>(L::max());
            };
            if (v.is_number_float()) {
                const double x = v.get<double>();
                if (x != std::trunc(x)) lost(v, name, "has a fraction, and the module reads an integer");
                if (!(std::abs(x) < 9.2e18) || !fits(static_cast<std::int64_t>(x))) lost(v, name, range);
            } else if (v.is_number_unsigned() ? !fits(v.get<std::uint64_t>()) : !fits(v.get<std::int64_t>())) {
                lost(v, name, range);
            }
        } else if (std::isfinite(v.get<double>()) && !std::isfinite(v.get<T>())) {
            lost(v, name, "is out of the range of the type that the module reads");
        } else if (v.is_number_integer() && std::abs(v.get<double>()) > 9007199254740992.0) {
            lost(v, name, "has more digits than a double can hold");
        }
    }
}
}  // namespace detail

/// A slot's params, as a problem file gives them.
class Params {
public:
    Params() = default;
    Params(json values) : values_(values.is_null() ? json::object() : std::move(values)) {}
    Params(std::initializer_list<std::pair<const std::string, json>> values) : values_(json::object()) {
        for (const auto& [k, v] : values) values_[k] = v;
    }

    bool has(const std::string& name) const { return values_.contains(name); }
    /// The param, or `fallback` when it is not given. Name the type, as in
    /// `get<double>("tol", 1.0)`: without it the fallback decides, and `1` asks for an int.
    template <class T>
    T get(const std::string& name, T fallback) const {
        return has(name) ? get<T>(name) : fallback;
    }
    /// The param, or `schema.invalid` when it is missing, of another type, or a number
    /// that a `T` cannot hold: one with a fraction for an int, a negative one for a size.
    template <class T>
    T get(const std::string& name) const {
        const auto i = values_.find(name);
        if (i == values_.end()) missing(name);
        detail::check_number<T>(*i, name);
        try {
            return i->template get<T>();
        } catch (const json::exception& e) {
            wrong(name, e.what());
        }
    }
    const json& values() const noexcept { return values_; }

private:
    [[noreturn]] static void missing(const std::string& name);
    [[noreturn]] static void wrong(const std::string& name, const std::string& why);
    json values_ = json::object();
};

namespace detail {
struct PendingState {
    bool done = false;
    json answer;
};
/// Throws when a number in it is not finite: JSON would send null in its place.
void check_finite(const json& value, const std::string& name);
}  // namespace detail

template <class T>
class Pending {
public:
    /// The answer, once the batch has run.
    T value() const {
        if (!state_->done)
            throw std::logic_error("the batch has not run yet, or this result was not kept: use b.keep(...)");
        return decode<T>(*wire_, method_, state_->answer);
    }
    EntryRef entry() const noexcept { return entry_; }

private:
    friend class Batch;
    Pending(Wire& w, std::string method, EntryRef entry, std::shared_ptr<detail::PendingState> s)
        : wire_(&w), method_(std::move(method)), entry_(entry), state_(std::move(s)) {}
    Wire* wire_;
    std::string method_;
    EntryRef entry_;
    std::shared_ptr<detail::PendingState> state_;
};

/// Several service calls in one round trip (D-100). They run in order when the
/// function given to `ctx.batch` returns, and stop at the first failure. An array given
/// as `out` has its values only then; until then it stands for the result in later calls.
class Batch {
public:
    template <class T>
    using result = Pending<T>;

    /// The services, as `ctx.core()`; each returns a `Pending`.
    Core<Batch> core() { return Core<Batch>(*this); }
    /// Calls a service by its full name, such as `ext.mylab.steel.density.eval`.
    template <class T = Object>
    Pending<T> ext(const std::string& method, const std::map<std::string, Arg>& objects = {},
                   const json& params = json::object()) {
        const detail::Uncounted sdk;
        return call<T>(ext_request(method, objects, params));
    }
    /// Keeps a result that only later calls of the batch use, so that its
    /// `value()` can be read after the batch too.
    template <class T>
    const Pending<T>& keep(const Pending<T>& p) {
        keep(p.entry());
        return p;
    }

    template <class T>
    Pending<T> call(const Request& r) {
        const std::size_t n = add(r);
        return Pending<T>(wire_, r.method, EntryRef{this, n}, entries_[n].state);
    }

private:
    friend class Ctx;
    struct Entry {
        json request;
        OutArg out;
        std::shared_ptr<detail::PendingState> state;
        bool used = false;
    };

    explicit Batch(Wire& w) : wire_(w) {}
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;

    static Request ext_request(const std::string& method, const std::map<std::string, Arg>& objects,
                               const json& params);
    std::size_t add(const Request& r);
    /// The entry that writes these numbers last, if any; throws for a part of them.
    std::optional<std::size_t> writer(const std::byte* p, std::size_t bytes, const std::string& method) const;
    void keep(EntryRef e);
    void run();

    Wire& wire_;
    std::vector<Entry> entries_;
    /// Start of an array = its bytes and the entry that writes it last.
    std::map<const std::byte*, std::pair<std::size_t, std::size_t>> writers_;
};

/// How serious a log line is.
enum class Level { error, warn, info, debug, trace };

/// The kernel as a module sees it.
class Ctx {
public:
    template <class T>
    using result = T;

    explicit Ctx(Link& link) : wire_(link), link_(link) {}
    Ctx(const Ctx&) = delete;
    Ctx& operator=(const Ctx&) = delete;

    /// The kernel's services: `ctx.core().linalg.solve(A, b)`. The manifest lists
    /// those the module uses in `[requires.services]`.
    Core<Ctx> core() { return Core<Ctx>(*this); }

    /// Calls a service of another module by its full name.
    template <class T = Object>
    T ext(const std::string& method, const std::map<std::string, Arg>& objects = {},
          const json& params = json::object()) {
        const detail::Uncounted sdk;
        return call<T>(Batch::ext_request(method, objects, params));
    }

    /// Several service calls in one round trip:
    ///
    ///     ctx.batch([&](fem::Batch& b) {
    ///         auto A = b.core().assemble.matrix("K");
    ///         b.core().linalg.solve(A, rhs, x);
    ///     });
    ///
    /// The calls run when the function returns, so `x` has its values only after the batch.
    /// Inside it `ctx.core()` is refused, because its calls would run before the batch.
    /// Returns what the function returns; a `Pending` in it has its value then.
    template <class F>
    auto batch(F&& build) {
        check_cancel();
        if (in_batch_) throw std::logic_error("a batch inside a batch would run before it: use the outer one");
        Batch b(wire_);
        const OpenBatch open(in_batch_);
        if constexpr (std::is_void_v<std::invoke_result_t<F&, Batch&>>) {
            build(b);
            in_batch_ = false;
            run(b);
        } else {
            auto r = build(b);
            in_batch_ = false;
            run(b);
            return r;
        }
    }

    /// Writable, zeroed kernel memory, valid until the call ends:
    /// `auto a = ctx.alloc<double>({n, 3}, "K")`.
    template <class T>
    Buffer<T> alloc(std::initializer_list<std::size_t> shape, std::string unit = "1") {
        const detail::Uncounted sdk;
        return alloc<T>(std::vector<std::size_t>(shape), std::move(unit));
    }
    template <class T>
    Buffer<T> alloc(std::vector<std::size_t> shape, std::string unit = "1") {
        const detail::Uncounted sdk;
        std::size_t n = sizeof(T);
        for (auto s : shape) n *= s;
        (void)dtype_of<T>();
        if (hot_ != nullptr) slow("ctx.alloc", "use ctx.scratch for working memory");
        return Buffer<T>(reinterpret_cast<T*>(wire_.alloc(n, unit)), std::move(shape), std::move(unit));
    }

    /// Working memory for the running call, not zeroed. Each thread has its own,
    /// and it is reused, so a hot loop allocates nothing after its first call.
    template <class T>
    std::span<T> scratch(std::size_t n) const {
        static_assert(std::is_trivially_destructible_v<T>);
        return {static_cast<T*>(scratch_bytes(n * sizeof(T))), n};
    }

    /// Tells the user how far the call is, from 0 to 1.
    void progress(double fraction, std::string_view message = {});
    void log(Level level, std::string_view message);
    void info(std::string_view message) { log(Level::info, message); }
    void warn(std::string_view message) { log(Level::warn, message); }

    /// Throws `Cancelled` when the call should stop: the user stopped the run, or its
    /// time is over. Service calls do this too; call it in long loops of your own, at
    /// least every second or so. Any thread of the module may.
    void check_cancel();
    /// For code that takes a token. In T1 it is set when the kernel cancels the call; in
    /// T2 only when `check_cancel` or a service call finds out.
    fem::stop_token stop_token() const { return link_.stop_token(); }

    /// Cores granted to this module (D-091), for OpenMP, TBB or `std::thread`.
    int threads() const noexcept { return threads_; }
    /// True in dev mode, where more is checked.
    bool dev() const noexcept { return dev_; }
    /// Numbers sent with the result: `ctx.metrics["newton_iters"] = 3`.
    json metrics = json::object();

    template <class T>
    T call(const Request& r) {
        const json answer = send(r);
        if (r.out.given()) {
            if (auto o = wire_.answer(answer)) copy_out(*o, r.out.span(), r.method);
        }
        return decode<T>(wire_, r.method, answer);
    }

    Wire& wire() noexcept { return wire_; }

private:
    friend class Session;
    friend struct ScratchScope;
    friend struct HotPath;
    /// In dev mode, says once that a function of the hot path does something slow.
    void slow(const std::string& what, const std::string& instead);
    /// Whether nobody said it in this run. The copies of a module that several threads
    /// call are one.
    bool first(const std::string& what) const;
    json send(const Request& r);
    void run(Batch& b);
    static void* scratch_bytes(std::size_t n);
    static void reset_scratch() noexcept;

    Wire wire_;
    Link& link_;
    int threads_ = 1;
    bool dev_ = false;
    /// The function given to `batch` runs.
    bool in_batch_ = false;
    struct OpenBatch {
        explicit OpenBatch(bool& open) : open_(open) { open_ = true; }
        ~OpenBatch() { open_ = false; }
        OpenBatch(const OpenBatch&) = delete;
        OpenBatch& operator=(const OpenBatch&) = delete;
        bool& open_;
    };
    /// In dev mode, the function of a formulation that runs.
    const char* hot_ = nullptr;
    /// The run and the name the module has in it.
    std::string run_;
};

/// Around the functions that the kernel calls for every batch of cells.
struct HotPath {
    HotPath(Ctx& ctx, const char* function) noexcept;
    ~HotPath();
    /// The function is through: says where it took memory from the heap, once for each
    /// place, when the module is built with the counter.
    void done();
    HotPath(const HotPath&) = delete;
    HotPath& operator=(const HotPath&) = delete;

private:
    Ctx& ctx_;
    bool counts_ = false;
};

/// Gives the scratch memory of this thread back at the end of a block.
struct ScratchScope {
    ScratchScope() noexcept { Ctx::reset_scratch(); }
    ~ScratchScope() { Ctx::reset_scratch(); }
    ScratchScope(const ScratchScope&) = delete;
    ScratchScope& operator=(const ScratchScope&) = delete;
};

}  // namespace fem
