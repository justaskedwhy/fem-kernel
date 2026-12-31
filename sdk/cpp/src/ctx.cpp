#include <fem/codes.hpp>
#include <fem/ctx.hpp>

#include <cmath>
#include <cstdio>
#include <deque>
#include <mutex>
#include <set>

#include <dlfcn.h>

namespace fem {

void Params::missing(const std::string& name) {
    throw Error(codes::schema::invalid, "the param \"" + name + "\" is required");
}

void Params::wrong(const std::string& name, const std::string& why) {
    throw Error(codes::schema::invalid, "the param \"" + name + "\" is of another type: " + why);
}

void detail::lost(const json& v, const std::string& name, const char* why) {
    throw Error(codes::schema::invalid, "the param \"" + name + "\" = " + v.dump() + " " + why)
        .hint("in the module, name the type of the param: get<double>(\"" + name + "\", 1.0)");
}

void detail::check_finite(const json& v, const std::string& name) {
    if (v.is_number_float() && !std::isfinite(v.get<double>()))
        throw Error(codes::transport::bad_message,
                    name + " is " + (std::isnan(v.get<double>()) ? "not a number" : "infinite") + ", which cannot be sent");
    if (v.is_array())
        for (std::size_t i = 0; i < v.size(); ++i) check_finite(v[i], name + "[" + std::to_string(i) + "]");
    if (v.is_object())
        for (const auto& [k, x] : v.items()) check_finite(x, name + "." + k);
}

// ---------------------------------------------------------------- batch

Request Batch::ext_request(const std::string& method, const std::map<std::string, Arg>& objects,
                           const json& params) {
    Request r(method);
    r.params = params;
    for (const auto& [k, a] : objects) r.add(k.c_str(), a);
    return r;
}

std::size_t Batch::add(const Request& r) {
    const auto earlier = [&](const EntryRef* e, const std::byte* p, std::size_t bytes) -> json {
        std::size_t n = 0;
        if (e != nullptr) {
            if (e->batch != this) return nullptr;
            n = e->entry;
        } else {
            // An array an earlier call writes is that call's result until the end.
            const auto w = writer(p, bytes, r.method);
            if (!w) return nullptr;
            n = *w;
        }
        entries_[n].used = true;
        return {{"$ref", "r" + std::to_string(n)}};
    };
    std::optional<std::size_t> before;
    const std::byte* const to = reinterpret_cast<const std::byte*>(r.out.span().data());
    if (r.out.given()) before = writer(to, r.out.span().size_bytes(), r.method);
    const std::size_t n = entries_.size();
    json params = r.encode(wire_, earlier);
    detail::check_finite(params, r.method);
    Entry e;
    e.request = {{"id", "r" + std::to_string(n)}, {"method", r.method}, {"params", std::move(params)}};
    e.out = r.out;
    e.state = std::make_shared<detail::PendingState>();
    entries_.push_back(std::move(e));
    if (r.out.given()) {
        if (before) entries_[*before].out = {};
        writers_[to] = {r.out.span().size_bytes(), n};
    }
    return n;
}

std::optional<std::size_t> Batch::writer(const std::byte* p, std::size_t bytes, const std::string& method) const {
    if (bytes == 0) return std::nullopt;
    for (const auto& [start, w] : writers_) {
        if (start == p && w.first == bytes) return w.second;
        if (p < start + w.first && start < p + bytes)
            throw std::logic_error(method +
                                   " in a batch uses a part of an array that an earlier call writes, which is filled "
                                   "only when the batch has run: give the whole array, or make the call after the batch");
    }
    return std::nullopt;
}

void Batch::keep(EntryRef e) {
    if (e.batch != this) throw std::logic_error("keep: a result of another batch");
    entries_[e.entry].request["keep"] = true;
}

void Batch::run() {
    if (entries_.empty()) return;
    json list = json::array();
    for (Entry& e : entries_) {
        if (e.out.given() && e.used) e.request["keep"] = true;
        list.push_back(e.request);
    }
    const json answer = wire_.link.request("batch", {{"requests", std::move(list)}});
    const json& results = answer.at("results");
    for (std::size_t i = 0; i < results.size() && i < entries_.size(); ++i) {
        const json& r = results[i];
        const std::string status = r.value("status", "");
        if (status == "error") service_failed(r.at("error"));
        if (status != "ok") continue;
        Entry& e = entries_[i];
        e.state->answer = r.value("result", json(nullptr));
        // Only the kernel's name of it comes back when later calls used it up.
        const json& a = e.state->answer;
        e.state->done = !(a.is_object() && a.contains("ref") && !a.contains("header"));
    }
    for (const Entry& e : entries_) {
        if (!e.out.given()) continue;
        const std::string method = e.request["method"].get<std::string>();
        const auto o = wire_.answer(e.state->answer);
        if (!o) bad_answer(method, "no vector for out");
        copy_out(*o, e.out.span(), method);
    }
}

// ------------------------------------------------------------------ ctx

bool Ctx::first(const std::string& what) const {
    static std::mutex lock;
    static std::set<std::string> said;
    const std::lock_guard<std::mutex> own(lock);
    return said.insert(run_ + "\n" + what).second;
}

void Ctx::slow(const std::string& what, const std::string& instead) {
    const detail::Uncounted sdk;
    // The warning is a call too.
    const char* const hot = std::exchange(hot_, nullptr);
    const std::string function = hot;
    if (first(function + " " + what))
        warn(function + " calls " + what + ", and the kernel calls " + function + " for every batch of cells; " + instead);
    hot_ = hot;
}

HotPath::HotPath(Ctx& ctx, const char* function) noexcept : ctx_(ctx) {
    if (!ctx.dev_) return;
    ctx.hot_ = function;
    if (detail::alloc_counter == nullptr) return;
    detail::AllocSite before[detail::alloc_sites];
    detail::alloc_counter->take(before);
    counts_ = !detail::alloc_counter->set(true);
}

HotPath::~HotPath() {
    if (counts_) detail::alloc_counter->set(false);
    ctx_.hot_ = nullptr;
}

void HotPath::done() {
    if (!counts_) return;
    counts_ = false;
    detail::alloc_counter->set(false);
    detail::AllocSite sites[detail::alloc_sites];
    const std::size_t n = detail::alloc_counter->take(sites);
    const std::string function = ctx_.hot_;
    for (std::size_t i = 0; i < n; ++i) {
        std::string at;
        if (Dl_info file{}; ::dladdr(sites[i].caller, &file) != 0 && file.dli_fname != nullptr) {
            // The byte before belongs to the call itself.
            char offset[32];
            std::snprintf(offset, sizeof offset, "0x%zx",
                          static_cast<std::size_t>(static_cast<const char*>(sites[i].caller) -
                                                   static_cast<const char*>(file.dli_fbase)) - 1);
            at = "; `addr2line -Cfipe " + std::string(file.dli_fname) + " " + offset + "` shows where";
        }
        if (!ctx_.first(function + " new" + at)) continue;
        const std::string times = sites[i].times == 1 ? "once" : std::to_string(sites[i].times) + " times";
        ctx_.warn(function + " allocates memory " + times + " in one place, and the kernel calls " + function +
                  " for every batch of cells; use ctx.scratch for working memory" + at);
    }
}

json Ctx::send(const Request& r) {
    const detail::Uncounted sdk;
    if (in_batch_)
        throw std::logic_error(r.method +
                               " inside a batch would run before the calls of the batch: use b.core() or b.ext(...), "
                               "or move this call out of the batch");
    check_cancel();
    if (hot_ != nullptr) slow(r.method, "ask for it once, in configure, and keep the answer");
    try {
        const json params = r.encode(wire_, nullptr);
        detail::check_finite(params, r.method);
        return link_.request(r.method, params);
    } catch (const Cancelled&) {
        link_.cancel();
        throw;
    }
}

void Ctx::run(Batch& b) {
    const detail::Uncounted sdk;
    if (hot_ != nullptr) slow("ctx.batch", "ask for it once, in configure, and keep the answers");
    try {
        b.run();
    } catch (const Cancelled&) {
        link_.cancel();
        throw;
    }
}

void Ctx::check_cancel() {
    if (link_.cancelled()) throw Cancelled();
}

void Ctx::progress(double fraction, std::string_view message) {
    const detail::Uncounted sdk;
    json p = {{"fraction", std::clamp(fraction, 0.0, 1.0)}};
    if (!message.empty()) p["message"] = message;
    link_.notify("progress", p);
}

void Ctx::log(Level level, std::string_view message) {
    const detail::Uncounted sdk;
    static constexpr std::string_view names[] = {"error", "warn", "info", "debug", "trace"};
    link_.notify("log", {{"level", names[static_cast<int>(level)]}, {"message", message}});
}

// -------------------------------------------------------------- scratch

namespace {

/// Blocks are never moved or freed while the thread lives, so spans stay valid
/// until the reset.
struct Arena {
    struct Block {
        std::unique_ptr<std::max_align_t[]> data;
        std::size_t size;  // bytes
    };
    std::deque<Block> blocks;
    std::size_t block = 0, used = 0;

    void* get(std::size_t n) {
        n = (n + alignof(std::max_align_t) - 1) / alignof(std::max_align_t) * alignof(std::max_align_t);
        for (; block < blocks.size(); ++block, used = 0) {
            if (blocks[block].size - used >= n) {
                void* p = reinterpret_cast<std::byte*>(blocks[block].data.get()) + used;
                used += n;
                return p;
            }
        }
        std::size_t size = std::max<std::size_t>(n, 1 << 16);
        if (!blocks.empty()) size = std::max(size, 2 * blocks.back().size);
        blocks.push_back({std::unique_ptr<std::max_align_t[]>(new std::max_align_t[size / sizeof(std::max_align_t) + 1]),
                          size});
        used = n;
        return blocks.back().data.get();
    }
};

thread_local Arena arena;

}  // namespace

void* Ctx::scratch_bytes(std::size_t n) {
    const detail::Uncounted sdk;
    return arena.get(n);
}
void Ctx::reset_scratch() noexcept { arena.block = arena.used = 0; }

}  // namespace fem
