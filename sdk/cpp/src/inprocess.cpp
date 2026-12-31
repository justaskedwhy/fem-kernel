/// Tier T2: the module inside the kernel's process, behind the C table of
/// `fem_module.h`. No exception leaves these functions.
#include <fem/codes.hpp>
#include <fem/module.hpp>

#include <cstdlib>
#include <cstring>

namespace fem {

namespace {

class HostLink final : public Link {
public:
    json request(const std::string& method, const json& params) override {
        const fem_host_api& h = host();
        const std::string args = params.dump(-1, ' ', false, json::error_handler_t::replace);
        fem_result r{};
        const int rc = method == "batch" ? h.batch(h.cx, args.c_str(), &r)
                                         : h.service(h.cx, method.c_str(), args.c_str(), &r);
        json answer = r.json != nullptr ? json::parse(r.json) : json(nullptr);
        // Valid until the call ends, as nothing is given back before.
        add(r.bufs, r.nbufs);
        if (rc != 0) {
            if (!answer.is_object())
                answer = {{"code", codes::host::service_failed.text},
                          {"category", "internal"},
                          {"message", method + " failed"}};
            service_failed(std::move(answer));
        }
        return answer;
    }

    void notify(const std::string& method, const json& params) override {
        if (method == "progress") {
            request("core.log.progress", params);
            return;
        }
        static constexpr const char* levels[] = {"error", "warn", "info", "debug", "trace"};
        int level = 2;
        for (int i = 0; i < 5; ++i)
            if (params.value("level", "info") == levels[i]) level = i;
        host().log(host().cx, level, params.value("message", "").c_str());
    }

    /// Nobody tells a T2 module, so it asks.
    bool cancelled() override {
        if (Link::cancelled()) return true;
        if (api == nullptr || api->is_cancelled(api->cx) == 0) return false;
        cancel();
        return true;
    }

    std::pair<std::string, std::size_t> alloc(std::size_t bytes) override {
        fem_buffer b{};
        if (host().alloc(host().cx, bytes, &b) != 0)
            throw Error(codes::module::out_of_memory, "the kernel gave no memory for " + std::to_string(bytes) + " bytes");
        add(&b, 1);
        return {b.name, 0};
    }

    void add(const fem_buffer* b, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i)
            segments.add({b[i].name, reinterpret_cast<std::byte*>(b[i].ptr), b[i].len, nullptr});
    }

    const fem_host_api* api = nullptr;

private:
    const fem_host_api& host() const {
        if (api == nullptr) throw Error(codes::host::service_failed, "the kernel can only be asked during a call");
        return *api;
    }
};

struct Instance {
    explicit Instance(const ModuleInfo& info) : session(info, link, "T2") {}
    HostLink link;
    Session session;
};

int fail(fem_result* out) noexcept {
    try {
        const std::string text = current_error_object().dump(-1, ' ', false, json::error_handler_t::replace);
        out->json = ::strdup(text.c_str());
    } catch (...) {
        out->json = nullptr;
    }
    return 1;
}

int call(void* state, const fem_host_api* host, const char* method, const char* params, const fem_buffer* bufs,
         std::size_t nbufs, fem_result* out) {
    auto& me = *static_cast<Instance*>(state);
    int rc = 0;
    try {
        if (host->abi_version != FEM_ABI_VERSION || host->struct_size != sizeof(fem_host_api))
            throw Error(codes::host::abi_version,
                        "the kernel has version " + std::to_string(host->abi_version) +
                            " of the module ABI, this module version " + std::to_string(FEM_ABI_VERSION));
        me.link.api = host;
        me.link.begin();
        me.link.add(bufs, nbufs);
        const json p = params != nullptr && *params != '\0' ? json::parse(params) : json::object();
        const json r = me.session.handle(method, p);
        out->json = ::strdup(r.dump(-1, ' ', false, json::error_handler_t::replace).c_str());
    } catch (...) {
        rc = fail(out);
    }
    me.link.segments.clear();
    me.link.api = nullptr;
    return rc;
}

void free_result(void*, fem_result* r) {
    std::free(const_cast<char*>(r->json));
    *r = {};
}

void close(void* state) {
    auto* me = static_cast<Instance*>(state);
    try {
        me->session.module().shutdown(me->session.ctx());
    } catch (...) {  // nobody is left to tell
    }
    delete me;
}

}  // namespace

int detail::open(const ModuleInfo& info, fem_module_v1* t) noexcept {
    // The first two fields are at the same place in every version; the rest of
    // the kernel's table may be shorter than ours.
    if (t->abi_version != FEM_ABI_VERSION || t->struct_size != sizeof(fem_module_v1)) {
        t->abi_version = FEM_ABI_VERSION;
        return 0;
    }
    try {
        *t = {FEM_ABI_VERSION, sizeof(fem_module_v1), new Instance(info), call, free_result, close};
        return 0;
    } catch (...) {
        return 1;
    }
}

}  // namespace fem
