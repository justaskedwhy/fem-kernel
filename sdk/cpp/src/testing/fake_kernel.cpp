#include <fem/codes.hpp>
#include <fem/interfaces.hpp>
#include <fem/msg/check.hpp>
#include <fem/msg/envelope.hpp>
#include <fem/msg/error.hpp>
#include <fem/testing.hpp>
#include <fem/transport.hpp>
#include <fem/version.hpp>

#include "expr.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>

extern char** environ;

namespace fem::testing {

namespace {

/// [runtime] batch_max_entries and [time] max_rejects of the kernel.
constexpr std::size_t batch_max = 256;
constexpr int max_rejects = 20;
/// Of the kernel's Newton loop: a residual this much larger than the smallest one ends
/// it, and its line search halves a step this often.
constexpr double diverged = 1e10;
constexpr int halvings = 10;
/// How long a program may be silent.
constexpr int patience_ms = 60'000;

using Values = std::vector<double>;

template <class F>
void as_kernel(const std::string& what, F check) {
    try {
        check();
    } catch (const Error& e) {
        throw ProtocolError(what + " does not match its schema: " + e.message());
    }
}

/// The kernel's memory. A program can only share memory that has a descriptor.
class Memory final : public Link {
public:
    struct Piece {
        std::size_t size;
        int fd;
    };
    explicit Memory(bool shared) : shared_(shared) {}
    ~Memory() override { forget(); }

    json request(const std::string&, const json&) override { throw std::logic_error("the kernel asks itself nothing"); }
    void notify(const std::string&, const json&) override {}

    std::pair<std::string, std::size_t> alloc(std::size_t bytes) override {
        const std::string name = "fem-" + std::to_string(++count_);
        const std::size_t n = std::max(bytes, alignment);
        int fd = -1;
        if (shared_) {
            std::string path = (std::filesystem::temp_directory_path() / "fem-sdk-XXXXXX").string();
            fd = ::mkstemp(path.data());
            if (fd < 0) throw std::runtime_error("cannot make " + path);
            ::unlink(path.c_str());
            ::fcntl(fd, F_SETFD, FD_CLOEXEC);
            if (::ftruncate(fd, static_cast<off_t>(n)) != 0) throw std::runtime_error("cannot grow shared memory");
        }
        void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, shared_ ? MAP_SHARED : MAP_PRIVATE | MAP_ANON, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("cannot map memory");
        segments.add({name, static_cast<std::byte*>(p), n, std::shared_ptr<void>(p, [n](void* q) { ::munmap(q, n); })});
        pieces[name] = {n, fd};
        return {name, 0};
    }

    void forget() {
        for (const auto& [_, p] : pieces)
            if (p.fd >= 0) ::close(p.fd);
        pieces.clear();
        segments.clear();
    }

    std::map<std::string, Piece> pieces;

private:
    bool shared_;
    std::size_t count_ = 0;
};

/// What FakeKernel wants to know of the manifest: the services it lists, and whether
/// `output = "exact"`. A few lines of TOML, read by line.
struct Manifest {
    bool found = false;
    bool exact = false;
    /// It replaces the solve: a monolithic module, or one with a span.
    bool emits = false;
    std::set<std::string> services;
    /// The library or program of the first driver.
    std::string file;

    Manifest() = default;
    explicit Manifest(const std::filesystem::path& module) {
        if (load(given())) return;
        auto dir = std::filesystem::absolute(module).parent_path();
        for (int up = 0; up < 4 && !found; ++up, dir = dir.parent_path()) {
            load(dir / "fem-module.toml");
        }
    }

    /// The built file of the module in `folder`; any other path stays as it is.
    static std::string built(const std::string& folder) {
        const std::filesystem::path root(folder);
        if (!std::filesystem::is_directory(root)) return folder;
        Manifest m;
        if (!m.load(root / "fem-module.toml")) throw std::invalid_argument("no fem-module.toml in " + folder);
        if (m.file.empty()) throw std::invalid_argument("the manifest in " + folder + " names no library or program");
        const auto file = root / m.file;
        if (!std::filesystem::exists(file)) throw std::invalid_argument("no " + file.string() + "; build the module first");
        given() = (root / "fem-module.toml").string();
        return file.string();
    }

    /// Set by `fem_add_module_test`; otherwise the manifest is above the module's file.
    /// A function, because tests set it before this file's variables exist.
    static std::string& given() {
        static std::string path;
        return path;
    }

private:
    bool load(const std::filesystem::path& file) {
        std::ifstream in(file);
        if (!in) return false;
        found = true;
        std::string section;
        for (std::string line; std::getline(in, line);) read(line, section);
        return true;
    }
    void read(std::string line, std::string& section) {
        line.erase(std::remove_if(line.begin(), line.end(), [](unsigned char c) { return std::isspace(c); }), line.end());
        if (line.empty() || line[0] == '#') return;
        const auto eq = line.find('=');
        if (line[0] == '[') {
            section = line.substr(0, line.find('#'));
        } else if (section == "[requires.services]" && eq != line.npos) {
            std::string key = line.substr(0, eq);
            std::erase(key, '"');
            std::erase(key, '\'');
            services.insert(key);
        } else if (section == "[[entry.driver]]" && file.empty() &&
                   (line.starts_with("library=\"") || line.starts_with("command=[\""))) {
            const auto start = line.find('"') + 1;
            file = line.substr(start, line.find('"', start) - start);
        } else if (section == "[capabilities]" && line.starts_with("output=\"exact\"")) {
            exact = true;
        } else if (section.starts_with("[span") || (section == "[module]" && line.starts_with("type=\"monolithic\""))) {
            emits = true;
        }
    }
};

struct Entry {
    /// Name = vector; one given as `x` has the name x.
    std::map<std::string, Values> values;
    json step = nullptr, t = nullptr;
};

struct History {
    std::string name;
    std::size_t size;
    std::optional<std::size_t> capacity;
    /// The newest is the last.
    std::vector<Entry> entries{};

    /// Entry 0 is the newest.
    const Values& at(std::size_t k, const std::string& part) const {
        const auto& v = entries[entries.size() - 1 - k].values;
        const auto i = part.empty() ? v.begin() : v.find(part);
        if (i == v.end()) throw Error(codes::store::history_unknown, "the entries hold no " + part);
        return i->second;
    }
};

/// The module's error as a test wants it: a failed service call shows its reason.
[[noreturn]] void rethrow(const json& object) { throw Error(ServiceError(object)); }

json find_refs(const json& v, const std::function<json(const std::string&)>& f) {
    if (v.is_object()) {
        if (v.size() == 1 && v.contains("$ref")) return f(v["$ref"].get<std::string>());
        json o = json::object();
        for (const auto& [k, x] : v.items()) o[k] = find_refs(x, f);
        return o;
    }
    if (v.is_array()) {
        json a = json::array();
        for (const json& x : v) a.push_back(find_refs(x, f));
        return a;
    }
    return v;
}

Values values_of(const Object& o) {
    const auto s = o.at("values").span<double>();
    return {s.begin(), s.end()};
}

}  // namespace

detail::ManifestFile::ManifestFile(const char* path) { Manifest::given() = path; }

Given::Given(const Array& a) {
    Object o("Array");
    const bool index = a.dtype() == DType::i32;
    o.set(index ? "indices" : "values", !index && a.unit().empty() ? a.with_unit("1") : a);
    objects_.push_back(std::move(o));
}

const Object& Outcome::object(const std::string& port) const {
    const auto i = outputs.find(port);
    if (i == outputs.end()) throw std::out_of_range("the call returned no " + port);
    return i->second;
}
Values Outcome::vector(const std::string& port) const { return values_of(object(port)); }

Values ServiceArgs::vector(const std::string& name) const {
    const auto i = objects.find(name);
    if (i == objects.end()) throw std::out_of_range("the service got no object " + name);
    return values_of(i->second);
}

// ------------------------------------------------------------- the kernel

struct FakeKernel::Impl {
    Impl(FakeKernel& outer, const std::string& file, Options o)
        : outer(outer), options(o), shared(!file.ends_with(".so") && !file.ends_with(".dylib")), manifest(file),
          memory(shared), wire(memory) {}

    /// How the module is reached.
    struct Driver {
        virtual ~Driver() = default;
        virtual json call(const std::string& method, const json& params) = 0;
        virtual void released() {}
    };
    struct Library;
    struct Program;

    FakeKernel& outer;
    Options options;
    bool shared;
    Manifest manifest;
    Memory memory;
    Wire wire;
    std::unique_ptr<Driver> driver;
    json hello;

    std::map<std::string, Object> objects;
    std::map<std::string, Matrix> factors;
    std::map<std::string, History> histories;
    std::map<std::string, Object> cache;
    std::map<std::string, std::function<Reply(const ServiceArgs&)>> answers;
    std::size_t next = 0;
    std::vector<std::pair<std::string, json>> calls;
    std::vector<json> progress, logs;
    std::vector<std::pair<double, Values>> emitted;

    // ------------------------------------------------- talking

    json request(const std::string& method, const json& params) {
        json r;
        try {
            r = driver->call(method, params);
        } catch (const Error& e) {
            as_kernel("the error", [&] { msg::error::Document::parse(e.object(), "error"); });
            throw;
        }
        if (method == "run") as_kernel("the result of run", [&] { msg::envelope::RunResult::parse(r, "result"); });
        return r;
    }

    /// The objects and memory of a call end with it.
    void forget() {
        objects.clear();
        driver->released();
        memory.forget();
    }

    void notify(const std::string& method, const json& params) {
        if (method == "progress") {
            as_kernel(method, [&] { msg::envelope::ProgressParams::parse(params, method); });
            progress.push_back(params);
        } else if (method == "log") {
            as_kernel(method, [&] { msg::envelope::LogParams::parse(params, method); });
            logs.push_back(params);
        }
    }

    /// Answers a request of the module; throws the error it gets instead.
    json answer(const std::string& method, const json& params) {
        if (outer.cancel) throw Cancelled();
        if (method == "core.memory.alloc") return allocate(params.at("bytes").get<std::size_t>());
        if (method == "batch") return batch(params);
        try {
            return expose(service(method, params));
        } catch (const Error& e) {
            throw Error::from_object(wrapped(method, e));
        }
    }

    json allocate(std::size_t bytes) {
        const auto [name, offset] = memory.alloc(bytes);
        return {{"segment", name}, {"offset", offset}, {"len", bytes}};
    }

    static json wrapped(const std::string& method, const Error& e) {
        return {{"code", codes::host::service_failed.text},
                {"category", name(e.category())},
                {"message", method + " failed: " + e.message()},
                {"cause", e.object()}};
    }

    json batch(const json& params) {
        as_kernel("the batch", [&] { msg::envelope::BatchParams::parse(params, "batch"); });
        const json& entries = params.at("requests");
        if (entries.size() > batch_max)
            throw Error(codes::batch::too_many, std::to_string(entries.size()) + " entries, at most " + std::to_string(batch_max));
        std::map<std::string, std::string> made;
        std::set<std::string> used;
        json results = json::array();
        bool failed = false;
        for (const json& e : entries) {
            const auto id = e.at("id").get<std::string>(), method = e.at("method").get<std::string>();
            if (failed) {
                results.push_back({{"id", id}, {"status", "skipped"}});
                continue;
            }
            try {
                const json p = find_refs(e.value("params", json::object()), [&](const std::string& r) -> json {
                    if (!made.contains(r)) throw Error(codes::batch::bad_ref, "no earlier entry " + r);
                    used.insert(r);
                    return made[r];
                });
                json r = service(method, p);
                if (r.is_object() && r.contains("ref")) made[id] = r["ref"].get<std::string>();
                else if (r.is_object() && r.contains("handle")) made[id] = r["handle"].get<std::string>();
                results.push_back({{"id", id}, {"status", "ok"}, {"result", std::move(r)}});
            } catch (const Error& error) {
                failed = true;
                results.push_back({{"id", id}, {"status", "error"}, {"error", wrapped(method, error)}});
            }
        }
        for (std::size_t i = 0; i < results.size(); ++i) {
            json& r = results[i];
            const bool wanted = entries[i].value("keep", false) || !used.contains(r["id"].get<std::string>());
            if (r["status"] == "ok" && wanted) r["result"] = expose(r["result"]);
        }
        return {{"results", std::move(results)}};
    }

    // ------------------------------------------------- objects

    std::string keep(Object o) {
        const std::string id = "obj:" + std::to_string(++next);
        objects.insert_or_assign(id, std::move(o));
        return id;
    }

    /// Inline objects become `obj:<n>`, as in the kernel.
    json intern(const json& v) {
        if (v.is_object()) {
            if (v.contains("header")) {
                Object o = wire.object(v["header"]);
                as_kernel("an object", [&] { o.check(); });
                return keep(o.copy());
            }
            json o = json::object();
            for (const auto& [k, x] : v.items()) o[k] = intern(x);
            return o;
        }
        if (v.is_array()) {
            json a = json::array();
            for (const json& x : v) a.push_back(intern(x));
            return a;
        }
        return v;
    }

    const Object& known(const json& ref) {
        const auto i = ref.is_string() ? objects.find(ref.get<std::string>()) : objects.end();
        if (i == objects.end()) throw Error(codes::batch::bad_ref, "no object " + ref.dump());
        return i->second;
    }

    /// Adds the header to the object of a result.
    json expose(json r) {
        if (r.is_structured())
            for (auto& v : r) v = expose(std::move(v));
        if (!r.is_object() || !r.contains("ref") || !r["ref"].is_string()) return r;
        const auto i = objects.find(r["ref"].get<std::string>());
        if (i == objects.end()) return r;
        const json o = wire.put(i->second);
        r["type"] = o["type"];
        r["header"] = o["header"];
        return r;
    }

    Object output(const json& r) {
        Object o = r.contains("header") ? wire.object(r["header"]) : known(r.at("ref"));
        as_kernel("an output", [&] { o.check(); });
        return o.copy();
    }

    // ------------------------------------------------- services

    json service(const std::string& method, const json& given) {
        const json p = intern(given);
        bool core = false;
        as_kernel(method, [&] { core = msg::check_service(method, &p, nullptr); });
        const bool always = method == "core.log.message" || method == "core.log.progress";
        if (!always && manifest.found && !manifest.services.contains(method))
            throw Error(codes::host::service_missing, method + " is not in [requires.services] of the manifest")
                .hint("add \"" + method + "\" = \"^1\"");
        calls.emplace_back(method, p);
        json r;
        if (const auto a = answers.find(method); a != answers.end()) {
            ServiceArgs args{p, {}};
            if (p.is_object())
                for (const auto& [k, v] : p.items())
                    if (v.is_string() && objects.contains(v.get<std::string>())) args.objects.emplace(k, known(v));
            Reply reply = a->second(args);
            if (auto* o = std::get_if<Object>(&reply)) r = {{"ref", keep(std::move(*o))}};
            else r = std::get<json>(std::move(reply));
        } else {
            r = built_in(method, p);
        }
        if (core) as_kernel("the answer to " + method, [&] { msg::check_service(method, nullptr, &r); });
        return r;
    }

    json vector(Values v, const std::string& unit = "1") { return {{"ref", keep(Vector(std::move(v), unit))}}; }

    const System& system() const {
        if (!outer.system) throw std::logic_error("set FakeKernel::system first, for example to systems::scalar_decay()");
        return *outer.system;
    }

    Values arg(const json& p, const char* name) { return values_of(known(p.at(name))); }

    /// Constrained dofs: identity rows and columns in matrices, 0 in vectors.
    Matrix fold(Matrix a) const {
        for (const auto& [d, _] : system().constraints) {
            for (std::size_t i = 0; i < a.n; ++i) a(i, d) = a(d, i) = 0.0;
            a(d, d) = 1.0;
        }
        return a;
    }
    Values fold(Values v) const {
        for (const auto& [d, _] : system().constraints) v.at(d) = 0.0;
        return v;
    }

    Matrix matrix(const json& op) {
        const auto name = op.get<std::string>();
        if (name.starts_with("obj:")) return Matrix::from(CsrMatrix(known(op)));
        const auto all = system().operators();
        const auto i = all.find(name);
        if (i == all.end()) {
            std::string have;
            for (const auto& [k, _] : all) have += (have.empty() ? "" : ", ") + k;
            throw Error(codes::plan::time_system, "no operator " + name + "; there are: " + have);
        }
        return i->second;
    }
    json csr(const Matrix& m) { return {{"ref", keep(m.csr())}}; }

    std::vector<std::size_t> free_dofs(std::size_t n) const {
        std::vector<std::size_t> v;
        for (std::size_t i = 0; i < n; ++i)
            if (!outer.system || !outer.system->constraints.contains(i)) v.push_back(i);
        return v;
    }

    static double constrained(const std::function<double(double)>& f, double t, std::int64_t derivative) {
        constexpr double h = 1e-4;
        if (derivative == 0) return f(t);
        if (derivative == 1) return (f(t + h) - f(t - h)) / (2 * h);
        return (f(t + h) - 2 * f(t) + f(t - h)) / (h * h);
    }

    History& history(const json& p) {
        const auto i = histories.find(p.at("handle").get<std::string>());
        if (i == histories.end()) throw Error(codes::store::history_unknown, "no history " + p["handle"].dump());
        return i->second;
    }

    /// The time a service works at, which has no default when time runs.
    void need_time(const std::string& method, const json& p) {
        if (p.contains("t") || !outer.system || outer.system->orders().at(0) == 0.0) return;
        throw Error(codes::batch::type_mismatch,
                    method + " needs a time in a problem with [time]: give t, such as t + dt for the end of the step");
    }

    json built_in(const std::string& method, const json& p) {
        const std::string s = method.starts_with("core.") ? method.substr(5) : "";
        if (s == "assemble.force" || s == "assemble.jacobian" || s == "constraints.values" || s == "nonlinear.solve" ||
            s == "output.emit" || (s == "constraints.apply" && !p.value("homogeneous", false)))
            need_time(method, p);
        const double t = p.value("t", 0.0);
        const std::string constraints = p.value("constraints", "homogeneous");
        if (constraints != "homogeneous" && constraints != "none")
            throw Error(codes::transport::bad_message,
                        method + ": constraints is \"homogeneous\" or \"none\"" +
                            (constraints == "fold" ? "; \"fold\" is called \"homogeneous\" now" : ""));
        const bool folded = constraints == "homogeneous";
        const std::string mode = p.value("mode", "matrix");
        if (s == "assemble.matrix") return csr(folded ? fold(matrix(p["op"])) : matrix(p["op"]));
        if (s == "assemble.combination") {
            Matrix sum(system().size());
            for (const json& term : p["terms"]) {
                const Matrix m = matrix(term[1]);
                for (std::size_t i = 0; i < sum.a.size(); ++i) sum.a[i] += term[0].get<double>() * m.a.at(i);
            }
            if (mode != "action") return csr(fold(std::move(sum)));
            if (!p.contains("x")) throw Error(codes::batch::type_mismatch, "mode = action needs x");
            return vector(fold(sum.times(arg(p, "x"))));
        }
        if (s == "assemble.term") return term(p);
        if (s == "form.eval") return {{"values", expression(p)}};
        if (s == "nonlinear.solve") return newton(p);
        if (s == "assemble.action") {
            Values y = matrix(p["op"]).times(arg(p, "x"));
            for (double& v : y) v *= p.value("scale", 1.0);
            return vector(fold(std::move(y)));
        }
        if (s == "assemble.force") {
            const std::size_t n = system().size();
            const Values u = p.contains("u") ? arg(p, "u") : Values(n, 0.0);
            Values r = system().rhs ? system().rhs(t, u) : Values(n, 0.0);
            for (double& v : r) v = -v;  // the force is minus the rest of the left side
            return vector(folded ? fold(std::move(r)) : r);
        }
        if (s == "assemble.jacobian") {
            const Matrix j = system().jacobian ? system().jacobian(t, arg(p, "u")) : Matrix(system().size());
            return mode == "action" ? vector(fold(j.times(arg(p, "v")))) : csr(fold(j));
        }
        if (s == "assemble.lumped") {
            const Matrix a = matrix(p["op"]);
            if (p.value("method", "row_sum") == "hrz") {
                double all = 0, trace = 0;
                for (double v : a.a) all += v;
                Values d(a.n);
                for (std::size_t i = 0; i < a.n; ++i) trace += d[i] = a(i, i);
                for (double& v : d) v *= all / trace;
                return vector(std::move(d));
            }
            return vector(fold(a).times(Values(a.n, 1.0)));
        }
        if (s == "vector.combine") {
            Values sum;
            std::string unit = "1";
            for (const json& term : p["terms"]) {
                const Object& o = known(term[1]);
                const Values x = values_of(o);
                if (sum.empty()) {
                    sum.assign(x.size(), 0.0);
                    unit = o.at("values").unit();
                }
                if (x.size() != sum.size()) throw Error(codes::batch::type_mismatch, "vectors of different lengths");
                for (std::size_t i = 0; i < x.size(); ++i) sum[i] += term[0].get<double>() * x[i];
            }
            return vector(std::move(sum), unit);
        }
        if (s == "vector.dot") {
            const Values x = arg(p, "x"), y = arg(p, "y");
            double d = 0;
            for (auto i : free_dofs(x.size())) d += x[i] * y.at(i);
            return {{"value", d}};
        }
        if (s == "vector.norm") return {{"value", norm(p)}};
        if (s == "linalg.factorize") {
            const std::string h = "h:" + std::to_string(++next);
            factors.emplace(h, matrix(p["a"]));
            return {{"handle", h}};
        }
        if (s == "linalg.solve") {
            const bool a = p.contains("a");
            if (!a && !p.contains("handle")) throw Error(codes::batch::type_mismatch, "core.linalg.solve needs a or handle");
            if (!a && !factors.contains(p["handle"].get<std::string>()))
                throw Error(codes::batch::bad_ref, "no handle " + p["handle"].dump());
            json r = vector((a ? matrix(p["a"]) : factors.at(p["handle"].get<std::string>())).solve(arg(p, "b")));
            r["report"] = {{"converged", true}, {"iterations", 1}, {"method", "FakeKernel"}};
            return r;
        }
        if (s == "linalg.matvec") {
            const CsrMatrix a(known(p["a"]));
            Values y(a.rows());
            a.multiply(arg(p, "x"), y);
            return vector(std::move(y));
        }
        if (s == "constraints.apply") {
            Values x = arg(p, "x");
            for (const auto& [d, f] : system().constraints)
                x.at(d) = p.value("homogeneous", false) ? 0.0 : constrained(f, t, p.value("derivative", 0));
            return vector(std::move(x), known(p["x"]).at("values").unit());
        }
        if (s == "constraints.values") {
            Values dofs, v;
            for (const auto& [d, f] : system().constraints) {
                dofs.push_back(static_cast<double>(d));
                v.push_back(constrained(f, t, p.value("derivative", 0)));
            }
            json r = vector(std::move(v));
            r["dofs"] = keep(Vector(std::move(dofs), "1"));
            return r;
        }
        if (s == "output.emit") {
            if (manifest.found && !manifest.emits)
                throw Error(codes::batch::type_mismatch,
                            "core.output.emit is for a module that replaces the solve, one of type monolithic or with a "
                            "span: the kernel writes the outputs of the steps itself");
            if (!emitted.empty() && !(t > emitted.back().first))
                throw Error(codes::batch::type_mismatch, "core.output.emit at t = " + json(t).dump() + " after one at t = " +
                                                             json(emitted.back().first).dump() + ": the times must increase");
            emitted.emplace_back(t, arg(p, "u"));
            return json::object();
        }
        if (s == "cache.put") {
            // As in the kernel, what is there stays.
            return {{"stored", cache.try_emplace(p["key"].dump(), known(p["x"])).second}};
        }
        if (s == "cache.get") {
            const auto i = cache.find(p["key"].dump());
            if (i == cache.end()) return {{"hit", false}};
            return {{"hit", true}, {"ref", keep(i->second)}};
        }
        if (s == "log.message" || s == "log.progress") {
            (s == "log.message" ? logs : progress).push_back(p);
            return json::object();
        }
        if (s.starts_with("history.")) return history_service(s.substr(8), p);
        throw Error(codes::host::service_missing,
                    "FakeKernel has no " + method + "; give it one with k.answer(\"" + method + "\", ...)");
    }

    json term(const json& p) {
        const auto plain = [](std::string s) {
            std::erase_if(s, [](unsigned char c) { return std::isspace(c); });
            return s;
        };
        const auto text = p.at("term").get<std::string>();
        const bool vector_wanted = p.value("out", "matrix") == "vector";
        System::Given given;
        const json named = p.value("coefficients", json::object());
        for (const auto& [n, v] : named.items()) given[n] = values_of(known(v));
        for (const auto& [name, t] : system().terms) {
            if (plain(name) != plain(text)) continue;
            const Matrix* m = std::get_if<Matrix>(&t);
            const Values* v = std::get_if<Values>(&t);
            const auto* fm = std::get_if<std::function<Matrix(const System::Given&)>>(&t);
            const auto* fv = std::get_if<std::function<Values(const System::Given&)>>(&t);
            if (vector_wanted != (v != nullptr || fv != nullptr))
                throw Error(codes::batch::type_mismatch, "\"" + text + "\" is not a " + (vector_wanted ? "vector" : "matrix"));
            if (vector_wanted) return vector(fold(v != nullptr ? *v : (*fv)(given)));
            return csr(fold(m != nullptr ? *m : (*fm)(given)));
        }
        throw Error(codes::form::parse_, "System::terms has no \"" + text + "\"");
    }

    Values expression(const json& p) {
        const auto text = p.at("expr").get<std::string>();
        std::map<std::string, Values> vars;
        if (p.contains("of")) vars[p["of"].get<std::string>()] = p.value("at", Values{});
        const json more = p.value("vars", json::object());
        for (const auto& [n, v] : more.items()) vars[n] = v.get<Values>();
        std::size_t n = 1;
        for (const auto& [_, v] : vars) n = std::max(n, v.size());
        for (const auto& [name, v] : vars)
            if (v.size() != 1 && v.size() != n)
                throw Error(codes::batch::type_mismatch,
                            name + " has " + std::to_string(v.size()) + " values, others have " + std::to_string(n));
        const auto fail = [&](const std::string& what) {
            throw Error(codes::batch::type_mismatch, "\"" + text + "\" depends on " + what);
        };
        Values out;
        for (std::size_t i = 0; i < n; ++i) {
            double value = 0;
            // Position and time; the coefficients of the problem know only these.
            const std::function<const double*(const std::string&)> place = [&](const std::string& name) -> const double* {
                const bool time = name == "t";
                if (!time && name != "x" && name != "y" && name != "z") return nullptr;
                const auto v = vars.find(name);
                if (time && p.contains("t")) value = p["t"].get<double>();
                else if (time) fail("the time: give t");
                else if (v == vars.end()) fail(name + ": give its values in vars");
                else value = v->second[v->second.size() == 1 ? 0 : i];
                return &value;
            };
            out.push_back(evaluate(text, [&](const std::string& name) -> const double* {
                if (const auto v = vars.find(name); v != vars.end()) return &v->second[v->second.size() == 1 ? 0 : i];
                if (outer.system) {
                    const auto& all = outer.system->coefficients;
                    if (const auto c = all.find(name); c != all.end()) {
                        const auto* number = std::get_if<double>(&c->second);
                        value = number != nullptr ? *number : evaluate(std::get<std::string>(c->second), place);
                        return &value;
                    }
                }
                return place(name);
            }));
        }
        return out;
    }

    /// The kernel's Newton loop, on the stationary equation or on that of a step (D-101).
    json newton(const json& p) {
        const System& s = system();
        const bool transient = s.orders().at(0) > 0, given = p.contains("terms") || p.contains("b");
        if (transient && !given)
            throw Error(codes::batch::type_mismatch, "with time derivatives core.nonlinear.solve needs terms and b");
        if (!transient && given)
            throw Error(codes::batch::type_mismatch, "terms and b are for problems with time derivatives");
        const std::size_t n = s.size();
        const double t = p.value("t", 0.0), atol = p.value("atol", 0.0), rtol = p.value("rtol", 1e-10);
        const auto most = p.value("max_iterations", std::size_t{25}), every = p.value("jacobian_every", std::size_t{1});
        const bool search = p.value("line_search", false);
        Matrix linear(n);
        const auto add = [&](double c, const Matrix& m) {
            for (std::size_t i = 0; i < linear.a.size(); ++i) linear.a[i] += c * m.a.at(i);
        };
        if (!transient) add(1.0, matrix("K"));
        const json terms = p.value("terms", json::array());
        for (const json& k : terms) add(k[0].get<double>(), matrix(k[1]));
        const Values known_part = p.contains("b") ? arg(p, "b") : Values(n, 0.0);

        const auto free = free_dofs(n);
        const auto fixed = [&](Values u) {
            for (const auto& [d, f] : s.constraints) u.at(d) = f(t);
            return u;
        };
        const auto residual = [&](const Values& u) {
            Values r = linear.times(u);
            const Values more = s.rhs ? s.rhs(t, u) : Values(n, 0.0);
            double sum = 0;
            for (std::size_t i = 0; i < n; ++i) r[i] += known_part.at(i) + more.at(i);
            for (auto i : free) sum += r[i] * r[i];
            return std::pair{r, std::sqrt(sum)};
        };
        const auto moved = [&](const Values& u, double w, const Values& du) {
            Values v = u;
            for (std::size_t i = 0; i < n; ++i) v[i] += w * du[i];
            return fixed(std::move(v));
        };
        Values u = fixed(arg(p, "u"));
        auto [r, norm] = residual(u);
        Values norms{norm};
        Matrix j;
        bool converged = true;
        // Numbers as large as those of b cancel; no less than their round-off is left.
        double size = 0;
        for (auto i : free) size += known_part[i] * known_part[i];
        const double enough = std::max(atol + rtol * norm, 1e-14 * std::sqrt(size));
        while (!(norm <= enough || (norms.size() > 1 && norm == 0.0))) {
            const std::size_t k = norms.size() - 1;
            if (k >= 3 && norm <= 1e-6 * norms.front() && norm > 0.5 * norms[k - 3]) break;  // round-off keeps it there
            if (k == most) {
                if (!p.value("allow_failure", false))
                    throw Error(codes::nonlinear::not_converged,
                                "Newton did not converge in " + std::to_string(k) + " iterations: the residual went from " +
                                    json(norms.front()).dump() + " to " + json(norm).dump())
                        .hint("allow_failure = true returns the last one, with converged false");
                converged = false;
                break;
            }
            if (j.n == 0 || k % every == 0) {
                j = linear;
                if (s.jacobian) {
                    const Matrix more = s.jacobian(t, u);
                    for (std::size_t i = 0; i < j.a.size(); ++i) j.a[i] += more.a.at(i);
                }
                j = fold(std::move(j));
            }
            for (double& v : r) v = -v;
            const Values du = j.solve(fold(std::move(r)));
            const Values old = u;
            u = moved(old, 1.0, du);
            std::tie(r, norm) = residual(u);
            // Smaller by a little, for the length of the step (Armijo).
            double w = 1.0;
            for (int half = 0; search && half < halvings; ++half) {
                if (norm <= enough || norm <= (1.0 - 1e-4 * w) * norms.back()) break;
                w *= 0.5;
                Values other = moved(old, w, du);
                auto [r2, norm2] = residual(other);
                if (!(norm <= norm2)) u = std::move(other), r = std::move(r2), norm = norm2;
            }
            const double least = *std::min_element(norms.begin(), norms.end());
            norms.push_back(norm);
            if (!std::isfinite(norm) || (norm > diverged * least && norm > atol && least > 0))
                throw Error(codes::nonlinear::diverged, "Newton diverged in iteration " + std::to_string(k + 1) +
                                                            ": the residual went from " + std::to_string(least) + " to " +
                                                            std::to_string(norm));
        }
        json answer = vector(std::move(u), s.unit);
        answer["converged"] = converged;
        answer["iterations"] = norms.size() - 1;
        answer["residuals"] = norms;
        return answer;
    }

    double norm(const json& p) {
        const Values x = arg(p, "x");
        const std::string kind = p.value("kind", "l2");
        const auto free = free_dofs(x.size());
        double sum = 0;
        if (kind == "max") {
            for (auto i : free) sum = std::max(sum, std::abs(x[i]));
            return sum;
        }
        const auto per_dof = [&](const char* name, double all) {
            return p.contains(name) ? arg(p, name) : Values(x.size(), all);
        };
        const Values ref = per_dof("ref", 0.0);
        const Values atol = per_dof("atol_dofs", p.value("atol", 0.0)), rtol = per_dof("rtol_dofs", p.value("rtol", 0.0));
        for (auto i : free) {
            double v = x[i];
            if (kind == "wrms") {
                const double w = atol.at(i) + rtol.at(i) * std::abs(ref.at(i));
                if (w > 0) v /= w;
            }
            sum += v * v;
        }
        return std::sqrt(kind == "wrms" ? sum / static_cast<double>(std::max<std::size_t>(free.size(), 1)) : sum);
    }

    json history_service(const std::string& verb, const json& p) {
        if (verb == "open") {
            const auto name = p.at("name").get<std::string>();
            for (const auto& [h, e] : histories)
                if (e.name == name) return {{"handle", h}};
            History e{name, p.contains("len") ? p["len"].get<std::size_t>() : system().size(), {}};
            if (p.contains("capacity")) e.capacity = p["capacity"].get<std::size_t>();
            const std::string h = "h:" + std::to_string(++next);
            histories.emplace(h, std::move(e));
            return {{"handle", h}};
        }
        History& h = history(p);
        if (verb == "append") {
            Entry e;
            if (p.contains("x") == p.contains("values"))
                throw Error(codes::schema::invalid, "an entry is x or values, one of them");
            if (p.contains("x")) e.values["x"] = arg(p, "x");
            const json named = p.value("values", json::object());
            for (const auto& [n, v] : named.items()) e.values[n] = values_of(known(v));
            for (const auto& [n, x] : e.values)
                if (x.size() != h.size)
                    throw Error(codes::store::history_shape, std::to_string(x.size()) + " values, the history has " +
                                                                 std::to_string(h.size));
            if (h.capacity && h.entries.size() >= *h.capacity)
                throw Error(codes::store::history_full, h.name + " holds " + std::to_string(*h.capacity) + " entries");
            e.step = p.value("step", json());
            e.t = p.value("t", json());
            h.entries.push_back(std::move(e));
            return json::object();
        }
        const std::size_t have = h.entries.size();
        const auto out_of_range = [&](std::size_t n) {
            throw Error(codes::store::history_range, "entry " + std::to_string(n) + " of " + std::to_string(have));
        };
        if (verb == "read") {
            const auto k = p.at("k").get<std::size_t>(), count = p.value("count", std::size_t{1});
            if (k + count > have) out_of_range(k + count - 1);
            json entries = json::array();
            for (std::size_t i = k; i < k + count; ++i) {
                const Entry& e = h.entries[have - 1 - i];
                json one = {{"k", i}, {"values", json::object()}};
                std::vector<std::string> names;
                for (const auto& [n, _] : e.values) names.push_back(n);
                for (const auto& n : p.value("names", names)) one["values"][n] = vector(h.at(i, n));
                if (!e.step.is_null()) one["step"] = e.step;
                if (!e.t.is_null()) one["t"] = e.t;
                entries.push_back(std::move(one));
            }
            const json first = entries[0]["values"].begin().value();
            return {{"ref", first["ref"]}, {"entries", std::move(entries)}};
        }
        if (verb == "combine") {
            const auto w = p.at("weights").get<Values>();
            const auto first = p.value("first", std::size_t{0});
            if (first + w.size() > have) out_of_range(first + w.size());
            Values y(h.size, 0.0);
            for (std::size_t i = 0; i < w.size(); ++i)
                for (std::size_t j = 0; j < y.size(); ++j) y[j] += w[i] * h.at(first + i, p.value("name", ""))[j];
            return vector(std::move(y));
        }
        if (verb == "drop_oldest" || verb == "drop_newest") {
            const auto n = static_cast<std::ptrdiff_t>(std::min(p.at("n").get<std::size_t>(), have));
            if (verb == "drop_oldest") h.entries.erase(h.entries.begin(), h.entries.begin() + n);
            else h.entries.erase(h.entries.end() - n, h.entries.end());
            return json::object();
        }
        if (verb == "times") {
            Values times;
            std::vector<std::uint64_t> steps;
            for (auto e = h.entries.rbegin(); e != h.entries.rend(); ++e) {
                times.push_back(e->t.is_null() ? 0.0 : e->t.get<double>());
                steps.push_back(e->step.is_null() ? 0 : e->step.get<std::uint64_t>());
            }
            return {{"times", times}, {"steps", steps}};
        }
        if (verb == "info") {
            return {{"entries", have}, {"len", h.size}, {"bytes_ram", 8 * have * h.size}, {"bytes_disk", 0}};
        }
        if (verb == "close") {
            histories.erase(p.at("handle").get<std::string>());
            return json::object();
        }
        throw Error(codes::host::service_missing, "FakeKernel has no core.history." + verb);
    }
};

// --------------------------------------------------- T2: a shared library

struct FakeKernel::Impl::Library final : Driver {
    Library(Impl& k, const std::string& file) : kernel(k) {
        lib = ::dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (lib == nullptr) throw std::runtime_error(::dlerror());
        const auto open = reinterpret_cast<int (*)(fem_module_v1*)>(::dlsym(lib, "fem_module_open_v1"));
        if (open == nullptr) throw std::runtime_error(file + " exports no fem_module_open_v1; is FEM_MODULE(...) missing?");
        if (const int rc = open(&table); rc != 0) throw std::runtime_error("fem_module_open_v1 returned " + std::to_string(rc));
        if (table.abi_version != FEM_ABI_VERSION || table.call == nullptr)
            throw ProtocolError("the module was built for version " + std::to_string(table.abi_version) +
                                " of the module ABI, this SDK has version " + std::to_string(FEM_ABI_VERSION));
        if (table.struct_size != sizeof(fem_module_v1))
            throw ProtocolError("the module's table has " + std::to_string(table.struct_size) + " bytes instead of " +
                                std::to_string(sizeof(fem_module_v1)));
    }
    ~Library() override {
        if (table.close != nullptr) table.close(table.state);
        ::dlclose(lib);
    }

    json call(const std::string& method, const json& params) override {
        const Buffers in(kernel.memory);
        return call(method, params, in.list);
    }

    json call(const std::string& method, const json& params, const std::vector<fem_buffer>& bufs) {
        const fem_host_api api{FEM_ABI_VERSION, sizeof(fem_host_api), this, service, batch, alloc, log, free_result, is_cancelled};
        const std::string text = params.dump();
        fem_result out{};
        pending = nullptr;
        const int rc = table.call(table.state, &api, method.c_str(), text.c_str(), bufs.data(), bufs.size(), &out);
        const std::string reply = out.json != nullptr ? out.json : "";
        if (table.free_result != nullptr) table.free_result(table.state, &out);
        kept.clear();
        if (pending) std::rethrow_exception(pending);
        const json r = reply.empty() ? json::object() : json::parse(reply, nullptr, false);
        if (r.is_discarded()) throw ProtocolError("the answer to " + method + " is not JSON: " + reply);
        if (rc != 0) {
            as_kernel("the error", [&] { msg::error::Document::parse(r, "error"); });
            rethrow(r);
        }
        return r;
    }

    /// The kernel's memory as the module sees it.
    struct Buffers {
        explicit Buffers(const Memory& m) {
            for (const auto& [name, p] : m.pieces)
                list.push_back({name.c_str(), reinterpret_cast<std::uint8_t*>(m.segments.get(name).data), p.size, 0});
        }
        std::vector<fem_buffer> list;
    };
    struct Kept {
        std::string text;
        Buffers bufs;
    };

    static int reply(Library& me, fem_result* out, const std::function<json()>& f) noexcept {
        int rc = 0;
        try {
            json r;
            try {
                r = f();
            } catch (const Error& e) {
                r = e.object();
                rc = 1;
            }
            auto k = std::make_unique<Kept>(Kept{r.dump(), Buffers(me.kernel.memory)});
            *out = {k->text.c_str(), k->bufs.list.data(), k->bufs.list.size(), nullptr};
            me.kept.push_back(std::move(k));
        } catch (...) {
            // A mistake of the test or the module; it goes on when the call is over.
            if (!me.pending) me.pending = std::current_exception();
            *out = {};
            rc = 2;
        }
        return rc;
    }
    static int service(void* cx, const char* name, const char* args, fem_result* out) {
        auto& me = *static_cast<Library*>(cx);
        return reply(me, out, [&] { return me.kernel.answer(name, json::parse(args)); });
    }
    static int batch(void* cx, const char* args, fem_result* out) { return service(cx, "batch", args, out); }
    static int alloc(void* cx, std::size_t bytes, fem_buffer* out) {
        auto& me = *static_cast<Library*>(cx);
        try {
            const std::string name = me.kernel.memory.alloc(bytes).first;
            const auto p = me.kernel.memory.pieces.find(name);
            *out = {p->first.c_str(), reinterpret_cast<std::uint8_t*>(me.kernel.memory.segments.get(name).data), bytes, 1};
            return 0;
        } catch (...) {
            return 1;
        }
    }
    static void log(void* cx, std::int32_t level, const char* message) {
        static constexpr const char* levels[] = {"error", "warn", "info", "debug", "trace"};
        static_cast<Library*>(cx)->kernel.logs.push_back({{"level", levels[std::clamp(level, 0, 4)]}, {"message", message}});
    }
    static void free_result(void*, fem_result* r) { *r = {}; }
    static int is_cancelled(void* cx) { return static_cast<Library*>(cx)->kernel.outer.cancel ? 1 : 0; }

    Impl& kernel;
    void* lib = nullptr;
    fem_module_v1 table{FEM_ABI_VERSION, sizeof(fem_module_v1), nullptr, nullptr, nullptr, nullptr};
    std::vector<std::unique_ptr<Kept>> kept;
    std::exception_ptr pending;
};

// --------------------------------------------------------- T1: a program

struct FakeKernel::Impl::Program final : Driver {
    Program(Impl& k, const std::string& file) : kernel(k) {
        int ends[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, ends) != 0) throw std::runtime_error("no socket pair");
        fd = ends[0];
        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
        std::vector<std::string> env;
        for (char** e = environ; *e != nullptr; ++e)
            if (std::strncmp(*e, "FEM_SOCKET", 10) != 0) env.emplace_back(*e);
        env.push_back("FEM_SOCKET_FD=" + std::to_string(ends[1]));
        std::vector<char*> envp;
        for (auto& e : env) envp.push_back(e.data());
        envp.push_back(nullptr);
        std::string path = file;
        char* argv[] = {path.data(), nullptr};
        const int e = ::posix_spawn(&pid, file.c_str(), nullptr, nullptr, argv, envp.data());
        ::close(ends[1]);
        if (e != 0) {
            ::close(fd);
            throw std::runtime_error("cannot start " + file + ": " + std::strerror(e));
        }
    }
    ~Program() override {
        ::close(fd);
        // It ends when the socket closes; a module that does not is stopped.
        for (int i = 0; i < 200; ++i) {
            if (::waitpid(pid, nullptr, WNOHANG) != 0) return;
            ::usleep(10'000);
        }
        ::kill(pid, SIGKILL);
        ::waitpid(pid, nullptr, 0);
    }

    json call(const std::string& method, const json& params) override {
        const std::int64_t id = ++last_id;
        share();
        send({{"jsonrpc", "2.0"}, {"id", id}, {"method", method}, {"params", params}});
        bool cancelled = false;
        for (;;) {
            const json m = read();
            as_kernel("a message", [&] { msg::envelope::Document::parse(m, "message"); });
            if (!m.contains("method")) {
                if (m.at("id") != id) throw ProtocolError("an answer to " + m["id"].dump() + ", which nobody asked");
                if (m.contains("error")) {
                    const json data = m["error"].value("data", json(nullptr));
                    as_kernel("the error", [&] { msg::error::Document::parse(data, "error"); });
                    rethrow(data);
                }
                return m.value("result", json(nullptr));
            }
            const auto name = m["method"].get<std::string>();
            const json p = m.value("params", json::object());
            if (!m.contains("id")) {
                kernel.notify(name, p);
                continue;
            }
            if (kernel.outer.cancel) {
                if (!cancelled) send({{"jsonrpc", "2.0"}, {"method", "$/cancel"}, {"params", {{"id", id}}}});
                cancelled = true;
                continue;
            }
            json r = {{"jsonrpc", "2.0"}, {"id", m["id"]}};
            try {
                r["result"] = kernel.answer(name, p);
            } catch (const Error& e) {
                r["error"] = {{"code", rpc_number(e.category())}, {"message", e.message()}, {"data", e.object()}};
            }
            share();
            send(r);
        }
    }

    void released() override {
        for (const auto& name : sent) send({{"jsonrpc", "2.0"}, {"method", "$/segment_closed"}, {"params", {{"name", name}}}});
        sent.clear();
    }

    /// Sends the descriptors of memory the module does not know yet.
    void share() {
        for (const auto& [name, p] : kernel.memory.pieces) {
            if (!sent.insert(name).second) continue;
            send({{"jsonrpc", "2.0"}, {"method", "$/segment_open"}, {"params", {{"name", name}, {"len", p.size}, {"sealed", false}}}},
                 p.fd);
        }
    }

    void send(const json& m, int pass = -1) {
        const std::string f = encode_frame(m);
        std::size_t at = 0;
        while (at < f.size()) {
            iovec io{const_cast<char*>(f.data()) + at, f.size() - at};
            msghdr h{};
            h.msg_iov = &io;
            h.msg_iovlen = 1;
            alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
            if (pass >= 0 && at == 0) {
                h.msg_control = control;
                h.msg_controllen = sizeof control;
                cmsghdr* c = CMSG_FIRSTHDR(&h);
                c->cmsg_level = SOL_SOCKET;
                c->cmsg_type = SCM_RIGHTS;
                c->cmsg_len = CMSG_LEN(sizeof(int));
                std::memcpy(CMSG_DATA(c), &pass, sizeof(int));
            }
#ifdef MSG_NOSIGNAL
            const ssize_t n = ::sendmsg(fd, &h, MSG_NOSIGNAL);
#else
            const ssize_t n = ::sendmsg(fd, &h, 0);
#endif
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) gone();
            at += static_cast<std::size_t>(n);
        }
    }

    json read() {
        while (ready.empty()) {
            pollfd p{fd, POLLIN, 0};
            const int k = ::poll(&p, 1, patience_ms);
            if (k < 0 && errno == EINTR) continue;
            if (k == 0) throw std::runtime_error("the module has been silent for a minute");
            char buf[1 << 14];
            const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
            if (n <= 0) gone();
            for (json& m : frames.feed({buf, static_cast<std::size_t>(n)})) ready.push_back(std::move(m));
        }
        json m = std::move(ready.front());
        ready.erase(ready.begin());
        return m;
    }

    [[noreturn]] void gone() { throw Error(codes::transport::closed, "the module's program ended during a call"); }

    Impl& kernel;
    int fd = -1;
    pid_t pid = 0;
    std::int64_t last_id = 0;
    std::set<std::string> sent;
    FrameReader frames;
    std::vector<json> ready;
};

// ------------------------------------------------------------- FakeKernel

FakeKernel::FakeKernel(std::string file, json params) : FakeKernel(std::move(file), std::move(params), Options{}) {}

FakeKernel::FakeKernel(std::string file, json params, Options o) {
    file = Manifest::built(file);
    impl_ = std::make_unique<Impl>(*this, file, o);
    if (impl_->shared) impl_->driver = std::make_unique<Impl::Program>(*impl_, file);
    else impl_->driver = std::make_unique<Impl::Library>(*impl_, file);
    static std::atomic<unsigned> runs{0};
    const std::string run = "fake-" + std::to_string(++runs);
    impl_->hello = impl_->request("initialize", {{"kernel_api", kernel_api},
                                                 {"pxf", {"1.0"}},
                                                 {"transports", {"shm", "file"}},
                                                 {"host", {{"threads", o.threads}, {"run_id", run}}},
                                                 {"module", "test"},
                                                 {"instance", "test"},
                                                 {"threads", o.threads},
                                                 {"dev", o.dev}});
    as_kernel("the answer to initialize", [&] { msg::envelope::InitializeResult::parse(impl_->hello, "initialize"); });
    configure(params);
}

FakeKernel::~FakeKernel() = default;

void FakeKernel::configure(const json& params) {
    impl_->request("configure", params.is_null() ? json::object() : params);
    impl_->forget();
}

void FakeKernel::answer(const std::string& service, std::function<Reply(const ServiceArgs&)> f) {
    impl_->answers[service] = std::move(f);
}

Outcome FakeKernel::call(const std::string& operation, const Inputs& inputs) {
    Impl& k = *impl_;
    const auto id = k.hello.at("interface").get<std::string>();
    const InterfaceSpec* spec = interface_spec(id.substr(0, id.find('/')));
    const OperationSpec* op = spec != nullptr ? spec->find(operation) : nullptr;
    if (op == nullptr) op = hook_specs().find(operation);
    const auto port = [](const std::vector<PortSpec>& ports, const std::string& name) -> const PortSpec* {
        for (const auto& p : ports)
            if (p.name == name.substr(0, name.find('['))) return &p;
        return nullptr;
    };
    struct Forget {
        Impl& k;
        ~Forget() {
            try {
                k.forget();
            } catch (...) {  // the module is gone; the call said so
            }
        }
    } const forget{k};

    json params = {{"operation", operation}, {"inputs", json::object()}};
    for (const auto& [name, g] : inputs) {
        const PortSpec* p = op != nullptr ? port(op->inputs, name) : nullptr;
        if (g.plain_) {
            if (p != nullptr && p->object) throw std::invalid_argument(operation + ": " + name + " must be an object");
            params[name] = g.value_;
            continue;
        }
        if (op != nullptr && p == nullptr) throw std::invalid_argument(operation + " has no input " + name);
        for (std::size_t i = 0; i < g.objects_.size(); ++i) {
            const Object& o = g.objects_[i];
            if (p != nullptr && !p->type.empty() && o.type() != p->type)
                throw std::invalid_argument(operation + ": " + name + " wants a " + std::string(p->type) + ", got a " + o.type());
            params["inputs"][i == 0 ? name : name + "[" + std::to_string(i) + "]"] = k.wire.put(o);
        }
    }
    for (const char* time : {"t", "t0", "dt"})
        if (params.contains(time) && !params.contains("time_unit")) params["time_unit"] = system ? system->time_unit : "1";
    const json r = k.request("run", params);
    Outcome out;
    for (const auto& [name, v] : r.items())
        if (name != "outputs" && name != "metrics") out.values[name] = v;
    out.metrics = r.value("metrics", json::object());
    const json outputs = r.value("outputs", json::object());
    for (const auto& [name, v] : outputs.items()) {
        Object o = k.output(v);
        if (op != nullptr) {
            const PortSpec* p = port(op->outputs, name);
            if (p == nullptr) throw ProtocolError(operation + " returned " + name + ", which is no output of it");
            if (!p->type.empty() && o.type() != p->type)
                throw ProtocolError(operation + ": the output " + name + " is a " + o.type() + ", must be a " + std::string(p->type));
        }
        out.outputs.emplace(name, std::move(o));
    }
    return out;
}

namespace {

/// The sizes in the answer of a step, as the kernel checks them.
void check_step(const json& step, const std::string& status, double dt, double tol) {
    const auto look = [&](const char* name, double least, double most, const std::string& want) {
        const auto i = step.find(name);
        const bool number = i != step.end() && i->is_number();
        const double x = number ? i->get<double>() : 0.0;
        if (number && std::isfinite(x) && x >= least && x <= most) return;
        throw Error(codes::step::bad_status, "step returned " + status + ", and " + name + " " +
                                                 (number ? "= " + i->dump() : "is missing or not a number") + ": give " + want);
    };
    constexpr double tiny = std::numeric_limits<double>::denorm_min(), any = std::numeric_limits<double>::max();
    if (status != "stop") look("dt_next", tiny, any, "the size of the next step, above zero");
    if (status == "accepted" || (status == "stop" && step.contains("dt_taken")))
        look("dt_taken", status == "stop" ? 0.0 : tiny, dt * (1 + 1e-9) + tol,
             "the size of the step it took, above zero and at most dt = " + json(dt).dump());
}

}  // namespace

Run FakeKernel::integrate(double t_end, double dt0, const Values& u0, const Values& v0, double t0, Values outputs) {
    Impl& k = *impl_;
    const System& s = k.system();
    const std::size_t n = s.size(), count = s.states();
    std::vector<Values> state(count, Values(n, 0.0));
    state[0] = u0;
    if (count > 1 && !v0.empty()) state[1] = v0;
    for (const auto& x : state)
        if (x.size() != n) throw std::invalid_argument("the system has " + std::to_string(n) + " dofs, the start " + std::to_string(x.size()));

    json atoms = json::array();
    const auto orders = s.orders();
    for (std::size_t i = 0; i < orders.size(); ++i) {
        const std::string name = !s.classical() ? "atom" + std::to_string(i) : orders[i] == 0.0 ? "K" : i == 0 ? "M" : "C";
        atoms.push_back({{"order", orders[i]}, {"matrix", name}});
    }
    json meta = {{"atoms", atoms},
                 {"densities", json::array()},
                 {"classical", s.classical()},
                 {"max_order", orders[0]},
                 {"initial", count},
                 {"field_split", {{{"field", "u"}, {"start", 0}, {"size", n}, {"units", s.unit}}}},
                 {"constraints", {{"constrained", s.constraints.size()}, {"time_varying", !s.constraints.empty()}}}};
    if (s.rhs) meta["force"] = {{"nonlinear", static_cast<bool>(s.jacobian)}};
    call("init", {{"t0", t0}, {"t_end", t_end}, {"dt0", dt0}, {"system", TimeSystem::with_meta(meta)}});

    // As in the kernel: times closer than this are the same time.
    const double tol = 1e-12 * std::abs(t_end - t0)
        + 4 * std::numeric_limits<double>::epsilon() * std::max(std::abs(t0), std::abs(t_end));
    std::sort(outputs.begin(), outputs.end());
    Run run;
    run.t = {t0};
    run.u = {state[0]};
    run.states = {state};
    double t = t0, dt = dt0;
    int refused = 0;
    while (t < t_end - tol) {
        double next = t_end;
        for (double x : outputs)
            if (x > t + tol && x < next) next = x;
        const auto before = k.histories;
        std::vector<Vector> in;
        for (const auto& x : state) in.emplace_back(x, s.unit);
        const Outcome r = call("step", {{"state", in}, {"t", t}, {"dt", dt}, {"t_next_output", next}, {"t_end", t_end}});
        const json& step = r.values.at("result");
        const std::string status = step.at("status").get<std::string>();
        check_step(step, status, dt, tol);
        if (status == "rejected") {
            ++run.rejects;
            k.histories = before;
            if (++refused > max_rejects)
                throw Error(codes::step::rejected_too_often, std::to_string(refused) + " steps in a row at t = " + std::to_string(t));
            dt = step.at("dt_next").get<double>();
        } else {
            refused = 0;
            const double now = t + step.value("dt_taken", dt);
            if (now > t_end + tol) throw Error(codes::step::past_end, "stepped to t = " + std::to_string(now));
            if (k.manifest.exact && now > next + tol)
                throw Error(codes::step::output_time_missed, "stepped from " + std::to_string(t) + " over " + std::to_string(next));
            for (std::size_t i = 0; i < count; ++i) {
                state[i] = r.vector(i == 0 ? "state_new" : "state_new[" + std::to_string(i) + "]");
                if (state[i].size() != n) throw Error(codes::host::port_type, "a step must return vectors of " + std::to_string(n));
            }
            t = now;
            run.t.push_back(t);
            run.u.push_back(state[0]);
            run.states.push_back(state);
            dt = step.value("dt_next", dt);
            if (status == "stop") {
                run.stopped = true;
                run.reason = step.value("reason", "");
                break;
            }
        }
    }
    return run;
}

Values FakeKernel::eval_cells(const CellBatch& batch, const json& params) { return eval(batch, params, "matrices"); }
Values FakeKernel::eval_vectors(const CellBatch& batch, const json& params) { return eval(batch, params, "vectors"); }

Values FakeKernel::eval(const CellBatch& b, const json& params, const char* port) {
    Impl& k = *impl_;
    if (!params.empty()) configure(params);
    Object plain = static_cast<const Object&>(b);
    const Values found = call("local", {{"block", plain}}).vector(port);
    auto* lib = dynamic_cast<Impl::Library*>(k.driver.get());
    if (lib == nullptr) return found;

    // The same through kernel.eval, which the kernel uses for whole meshes.
    std::map<std::string, Values> data;
    const auto take = [&](const std::string& name, const std::string& path) {
        const Array* a = b.find(path);
        data[name] = a != nullptr ? Values(a->span<double>().begin(), a->span<double>().end()) : Values{};
    };
    take("qweights", "weights");
    take("geom.x", "x");
    take("geom.detj", "detj");
    take("geom.jinv", "jinv");
    take("basis0.values", "basis/" + b.test_field() + "/values");
    take("basis0.derivs", "basis/" + b.test_field() + "/derivs");
    std::size_t i = 0;
    for (const json& n : b.meta().value("coefficients", json::array())) {
        take("coef" + std::to_string(i) + ".values", "coefficients/" + n.get<std::string>() + "/values");
        take("coef" + std::to_string(i++) + ".grads", "coefficients/" + n.get<std::string>() + "/grads");
    }
    if (i > 0) return found;  // kernel.eval gives coefficients by number, the module may ask by name
    data["out"] = Values(found.size(), 7.0);  // must be overwritten
    std::vector<fem_buffer> bufs;
    for (auto& [name, v] : data)
        bufs.push_back({name.c_str(), reinterpret_cast<std::uint8_t*>(v.data()), 8 * v.size(), name == "out" ? 1 : 0});
    lib->call("kernel.eval",
              {{"n_cells", b.ncells()},
               {"n_qp", b.nqp()},
               {"gdim", b.gdim()},
               {"dim", b.dim()},
               {"out", std::string(port) == "matrices" ? "matrix" : "vector"},
               {"len", found.size()},
               {"time", b.time()},
               {"basis", {{{"ndofs", b.nbasis()}, {"block", b.block_size()}, {"dim", b.dim()}}}},
               {"test", 0},
               {"trial", 0}},
              bufs);
    near(data["out"], found, 1e-14);
    return found;
}

json FakeKernel::checkpoint() { return impl_->request("checkpoint", json::object()); }
void FakeKernel::restore(const json& data) { impl_->request("restore", data); }
void FakeKernel::shutdown() { impl_->request("shutdown", json::object()); }

bool FakeKernel::in_process() const { return !impl_->shared; }
const json& FakeKernel::hello() const { return impl_->hello; }
const std::vector<std::pair<std::string, json>>& FakeKernel::calls() const { return impl_->calls; }
const std::vector<json>& FakeKernel::progress() const { return impl_->progress; }
const std::vector<json>& FakeKernel::logs() const { return impl_->logs; }
const std::vector<std::pair<double, Values>>& FakeKernel::emitted() const { return impl_->emitted; }

}  // namespace fem::testing
