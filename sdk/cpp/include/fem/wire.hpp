#pragma once
/// How objects and service calls travel. Modules use `Ctx` instead; this is the
/// layer the two tiers (socket and in-process) and the FakeKernel share.
#include <concepts>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <fem/object.hpp>
#include <fem/stop_token.hpp>

namespace fem {

/// Alignment of arrays in kernel memory.
inline constexpr std::size_t alignment = 64;

/// A piece of kernel memory this module can reach.
struct Segment {
    std::string name;
    std::byte* data = nullptr;
    std::size_t size = 0;
    /// Unmaps it (T1) when the last user is gone.
    std::shared_ptr<void> keep;
};

/// The segments by name. In T1 a reader thread adds and removes them.
class Segments {
public:
    void add(Segment s);
    /// The segment `name`, or `pxf.bad_ref`.
    Segment get(const std::string& name) const;
    bool has(const std::string& name) const;
    /// The kernel freed it. It stays mapped until the running call ends.
    void closed(const std::string& name);
    /// Unmaps what was closed; called between calls.
    void sweep();
    void clear();
    /// The segment that holds `n` bytes at `p`, and where in it.
    std::optional<std::pair<Segment, std::size_t>> locate(const void* p, std::size_t n) const;
    std::size_t size() const;

private:
    mutable std::mutex lock_;
    std::map<std::string, Segment> live_;
    std::vector<Segment> waiting_;
};

/// The other end of a module: the kernel over a socket (T1), the kernel in the
/// same process (T2), or a FakeKernel.
class Link {
public:
    virtual ~Link() = default;
    /// Asks and waits. Throws `ServiceError` when the kernel refuses and
    /// `Cancelled` when the call is cancelled.
    virtual json request(const std::string& method, const json& params) = 0;
    /// Tells something; there is no answer.
    virtual void notify(const std::string& method, const json& params) = 0;
    /// New zeroed memory: segment name and offset.
    virtual std::pair<std::string, std::size_t> alloc(std::size_t bytes);
    /// The memory `segment` holds an output of the call, which is over: the module
    /// may only read it from now on, where the operating system can see to that.
    virtual void hand_over(const std::string& segment);

    /// Stops the running call. Any thread may ask.
    void cancel();
    /// Whether the running call was stopped. Any thread may ask.
    virtual bool cancelled();
    fem::stop_token stop_token() const;
    /// A new call begins: it is not cancelled.
    void begin();

    Segments segments;

private:
    mutable std::mutex stop_lock_;
    stop_source stop_;
};

/// Splits `shm://<segment>/<offset>`.
std::pair<std::string, std::size_t> parse_ref(const std::string& ref);

/// Throws what a failed service call means: `Cancelled` or a `ServiceError`.
[[noreturn]] void service_failed(json error);

/// Turns C++ values into what the kernel reads, and back.
class Wire {
public:
    explicit Wire(Link& link) : link(link) {}

    /// The object a header describes, over the kernel's memory.
    Object object(const json& header, std::string ref = {}, json info = nullptr) const;
    /// The object in a service result or a port value; null `header` = none.
    std::optional<Object> answer(const json& result) const;
    /// An object as a port value. Arrays already in kernel memory stay where they
    /// are; the others are copied into one new segment.
    json put(const Object& o);

    /// New zeroed kernel memory. The unit is remembered for `unit_at`.
    std::byte* alloc(std::size_t bytes, std::string unit);
    /// The unit of the array that `p` lies in; empty when unknown.
    std::string unit_at(const void* p) const;
    /// The call is over: what came during it can no longer be read.
    void end_call();

    Link& link;

private:
    /// Address of an array in kernel memory = its unit.
    mutable std::map<const void*, std::string> units_;
    /// Shared by the arrays of the running call.
    std::shared_ptr<bool> ended_ = std::make_shared<bool>(false);
};

// ------------------------------------------------------------- arguments

class Batch;

/// The result of an earlier call of the same batch.
struct EntryRef {
    const Batch* batch = nullptr;
    std::size_t entry = 0;
};

/// The answer of a service called in a batch. It holds its value once the batch
/// has run; before that it can only be the argument of a later call.
template <class T>
class Pending;

/// An argument that is a kernel object: a `Vector` or another object, a vector of
/// numbers, the result of an earlier call of the batch, or the name of an operator
/// (`"M"`) or handle.
class Arg {
public:
    Arg() = default;
    Arg(const char* name) : name_(name) {}
    Arg(std::string name) : name_(std::move(name)) {}
    template <class O>
        requires std::derived_from<O, Object>
    Arg(const O& o) : object_(std::make_shared<Object>(o)) {}
    Arg(std::span<const double> v) : data_(v.data()), size_(v.size()), raw_(true) {}
    Arg(std::span<double> v) : Arg(std::span<const double>(v)) {}
    Arg(const Buffer<double>& v) : Arg(std::span<const double>(v)) {}
    Arg(const std::vector<double>& v) : Arg(std::span<const double>(v)) {}
    template <class T>
    Arg(const Pending<T>& p) : entry_(p.entry()), pending_(true) {}

    bool empty() const noexcept { return !raw_ && !pending_ && name_.empty() && !object_; }

private:
    friend class Batch;
    friend struct Request;

    std::string name_;
    std::shared_ptr<const Object> object_;
    const double* data_ = nullptr;
    std::size_t size_ = 0;
    bool raw_ = false;
    EntryRef entry_;
    bool pending_ = false;
};

/// One term `c * x` of a combination.
struct Term {
    double c;
    Arg x;
};

/// Where a service writes its vector: memory of `ctx.alloc`, an output such as
/// `out.u_new()`, or any other array of the right size.
class OutArg {
public:
    OutArg() = default;
    OutArg(std::span<double> v) : v_(v), given_(true) {}
    OutArg(const Buffer<double>& b) : OutArg(b.span()) {}
    OutArg(std::vector<double>& v) : OutArg(std::span<double>(v)) {}
    bool given() const noexcept { return given_; }
    std::span<double> span() const noexcept { return v_; }

private:
    std::span<double> v_;
    bool given_ = false;
};

/// One service call, before it is encoded.
struct Request {
    std::string method;
    /// Plain values.
    json params = json::object();
    std::vector<std::pair<std::string, Arg>> objects;
    std::vector<std::pair<std::string, std::vector<Term>>> terms;
    std::vector<std::pair<std::string, std::map<std::string, Arg>>> tables;
    OutArg out;

    explicit Request(std::string m) : method(std::move(m)) {}

    template <class T>
    Request& add(const char* name, const T& v) {
        params[name] = v;
        return *this;
    }
    template <class T>
    Request& add(const char* name, const std::optional<T>& v) {
        if (v) params[name] = *v;
        return *this;
    }
    Request& add(const char* name, const Arg& v) {
        if (!v.empty()) objects.emplace_back(name, v);
        return *this;
    }
    Request& add(const char* name, const std::vector<Term>& v) {
        terms.emplace_back(name, v);
        return *this;
    }
    Request& add(const char* name, const std::map<std::string, Arg>& v) {
        if (!v.empty()) tables.emplace_back(name, v);
        return *this;
    }
    Request& add(const OutArg& v) {
        out = v;
        return *this;
    }

    /// Gives the JSON of a batch result, or of an array (its start and bytes) that a
    /// call of the batch writes; null for anything else.
    using Earlier = std::function<json(const EntryRef*, const std::byte*, std::size_t)>;
    /// The params as JSON.
    json encode(Wire& w, const Earlier& earlier) const;
};

/// Reads a service result as a C++ value.
template <class T>
T decode(Wire& w, const std::string& method, const json& r);

/// Copies a service's vector into `out`, unless it is there already.
void copy_out(const Object& from, std::span<double> to, const std::string& method);

[[noreturn]] void bad_answer(const std::string& method, const std::string& why);

namespace detail {
template <class T>
struct is_optional : std::false_type {};
template <class T>
struct is_optional<std::optional<T>> : std::true_type {};
}  // namespace detail

template <class T>
T decode(Wire& w, const std::string& method, const json& r) {
    if constexpr (std::is_void_v<T>) {
        return;
    } else if constexpr (detail::is_optional<T>::value) {
        auto o = w.answer(r);
        if (!o) return std::nullopt;
        return typename T::value_type(std::move(*o));
    } else if constexpr (std::derived_from<T, Object>) {
        auto o = w.answer(r);
        if (!o) bad_answer(method, "no object");
        return T(std::move(*o));
    } else if constexpr (requires { T::parse(r, method); }) {
        return T::parse(r, method);
    } else {
        // One value in an object of one field: {"value": 3.5}.
        if (!r.is_object() || r.empty()) bad_answer(method, "no value");
        try {
            return r.begin()->get<T>();
        } catch (const json::exception& e) {
            bad_answer(method, e.what());
        }
    }
}

}  // namespace fem
