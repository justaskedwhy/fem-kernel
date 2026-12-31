#include <fem/codes.hpp>
#include <fem/module.hpp>
#include <fem/transport.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace fem {

namespace {

/// JSON-RPC's number for an unknown method.
constexpr int method_not_found = -32601;
/// How long a call may go on after the kernel is gone.
constexpr std::chrono::seconds orphan_grace{5};
constexpr std::size_t max_fds = 64;

[[noreturn]] void os_error(const Code& code, const std::string& what) {
    throw Error(code, what + ": " + std::strerror(errno));
}

void close_on_exec(int fd) { ::fcntl(fd, F_SETFD, ::fcntl(fd, F_GETFD) | FD_CLOEXEC); }

json error_of(const json& e) {
    if (const auto d = e.find("data"); d != e.end() && d->is_object() && d->contains("code")) return *d;
    return {{"code", codes::host::service_failed.text},
            {"category", "internal"},
            {"message", e.value("message", "the request failed")}};
}

json rpc_error(const json& object, bool unknown_method) {
    return {{"code", unknown_method ? method_not_found : rpc_number(category(object.value("category", "internal")))},
            {"message", object.value("message", "")},
            {"data", object}};
}

}  // namespace

std::string encode_frame(const json& message) {
    const std::string body = message.dump(-1, ' ', false, json::error_handler_t::replace);
    if (body.size() > max_frame)
        throw Error(codes::transport::frame_too_large, "a message of " + std::to_string(body.size()) +
                                                           " bytes is over the limit of " + std::to_string(max_frame))
            .hint("large data travels in arrays, not in params");
    std::string f;
    f.reserve(4 + body.size());
    for (int i = 0; i < 4; ++i) f += static_cast<char>((body.size() >> (8 * i)) & 0xff);
    return f + body;
}

std::vector<json> FrameReader::feed(std::string_view data) {
    buf_ += data;
    std::vector<json> out;
    std::size_t at = 0;
    while (buf_.size() - at >= 4) {
        std::size_t n = 0;
        for (int i = 0; i < 4; ++i) n |= static_cast<std::size_t>(static_cast<unsigned char>(buf_[at + i])) << (8 * i);
        if (n > max_frame) throw Error(codes::transport::frame_too_large, "a frame of " + std::to_string(n) + " bytes");
        if (buf_.size() - at < 4 + n) break;
        json m = json::parse(buf_.begin() + static_cast<std::ptrdiff_t>(at + 4),
                             buf_.begin() + static_cast<std::ptrdiff_t>(at + 4 + n), nullptr, false);
        if (m.is_discarded()) throw Error(codes::transport::bad_message, "a frame is not JSON");
        if (!m.is_object()) throw Error(codes::transport::bad_message, "a message must be a JSON object");
        out.push_back(std::move(m));
        at += 4 + n;
    }
    buf_.erase(0, at);
    return out;
}

UnknownMethod::UnknownMethod(const std::string& method)
    : Error(codes::module::not_implemented, "this module has no method " + method) {}

Segment map_segment(const std::string& name, std::size_t size, bool sealed, int fd) {
    const std::size_t n = std::max<std::size_t>(size, 1);
    void* p = ::mmap(nullptr, n, sealed ? PROT_READ : PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    const int e = errno;
    ::close(fd);
    errno = e;
    if (p == MAP_FAILED) os_error(codes::shm::os, "cannot map segment " + name);
    return {name, static_cast<std::byte*>(p), size, std::shared_ptr<void>(p, [n](void* q) { ::munmap(q, n); })};
}

int kernel_socket() {
    if (const char* fd = std::getenv("FEM_SOCKET_FD")) {
        const int n = std::atoi(fd);
        close_on_exec(n);
        return n;
    }
    const char* path = std::getenv("FEM_SOCKET");
    if (path == nullptr) return -1;
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    if (std::strlen(path) >= sizeof a.sun_path) {
        errno = ENAMETOOLONG;
        os_error(codes::transport::closed, path);
    }
    std::strcpy(a.sun_path, path);
    const int s = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0 || ::connect(s, reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0)
        os_error(codes::transport::closed, "cannot connect to the kernel");
    close_on_exec(s);
    return s;
}

// ----------------------------------------------------------- connection

Connection::Connection(int fd) : fd_(fd) {
#ifdef SO_NOSIGPIPE
    const int on = 1;
    ::setsockopt(fd_, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
#endif
    reader_ = std::thread([this] { read(); });
}

Connection::~Connection() {
    close();
    ::close(fd_);
}

void Connection::close() {
    {
        const std::scoped_lock g(lock_);
        closed_ = true;
    }
    ::shutdown(fd_, SHUT_RDWR);
    if (reader_.joinable()) reader_.join();
}

void Connection::send(const std::string& frame) {
#ifdef MSG_NOSIGNAL
    constexpr int flags = MSG_NOSIGNAL;
#else
    constexpr int flags = 0;
#endif
    const std::scoped_lock g(send_lock_);
    std::size_t at = 0;
    while (at < frame.size()) {
        const ssize_t n = ::send(fd_, frame.data() + at, frame.size() - at, flags);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) os_error(codes::transport::closed, "the kernel closed the connection");
        at += static_cast<std::size_t>(n);
    }
}

json Connection::request(const std::string& method, const json& params) {
    Waiting w;
    std::int64_t id = 0;
    {
        const std::scoped_lock g(lock_);
        if (closed_ || stop_token().stop_requested()) throw Cancelled();
        id = ++next_id_;
        waiting_[id] = &w;
    }
    try {
        send(encode_frame({{"jsonrpc", "2.0"}, {"id", id}, {"method", method}, {"params", params}}));
    } catch (...) {
        const std::scoped_lock g(lock_);
        waiting_.erase(id);
        throw;
    }
    std::unique_lock g(lock_);
    changed_.wait(g, [&] { return w.done || w.cancelled; });
    waiting_.erase(id);
    if (!w.done) throw Cancelled();
    g.unlock();
    if (const auto e = w.answer.find("error"); e != w.answer.end()) service_failed(error_of(*e));
    return w.answer.value("result", json(nullptr));
}

void Connection::notify(const std::string& method, const json& params) {
    send(encode_frame({{"jsonrpc", "2.0"}, {"method", method}, {"params", params}}));
}

void Connection::hand_over(const std::string& segment) {
    if (!segments.has(segment)) return;
    const Segment s = segments.get(segment);
    if (s.data != nullptr) ::mprotect(s.data, std::max<std::size_t>(s.size, 1), PROT_READ);
}

void Connection::serve(const std::function<json(const std::string&, const json&)>& handler) {
    for (;;) {
        json m;
        bool cancelled = false;
        {
            std::unique_lock g(lock_);
            changed_.wait(g, [&] { return !calls_.empty() || closed_; });
            if (calls_.empty()) return;
            m = std::move(calls_.front());
            calls_.pop_front();
            current_ = m["id"];
            begin();
            cancelled = cancelled_.contains(current_);
        }
        const std::string method = m["method"].get<std::string>();
        json reply = {{"jsonrpc", "2.0"}, {"id", m["id"]}};
        std::string frame;
        try {
            if (cancelled) throw Cancelled();
            const json none = json::object();
            const auto p = m.find("params");
            reply["result"] = handler(method, p != m.end() && p->is_object() ? *p : none);
            frame = encode_frame(reply);
        } catch (const UnknownMethod& e) {
            reply["error"] = rpc_error(e.object(), true);
        } catch (...) {
            reply["error"] = rpc_error(current_error_object(), false);
        }
        if (reply.contains("error")) {
            reply.erase("result");
            frame = encode_frame(reply);
        }
        {
            const std::scoped_lock g(lock_);
            cancelled_.erase(current_);
            current_ = nullptr;
        }
        segments.sweep();
        try {
            send(frame);
        } catch (const Error&) {
            return;
        }
        if (method == "shutdown") return;
    }
}

void Connection::read() {
    FrameReader frames;
    std::deque<int> fds;
    std::vector<char> buf(1 << 16);
    try {
        for (;;) {
            iovec io{buf.data(), buf.size()};
            alignas(cmsghdr) char control[CMSG_SPACE(max_fds * sizeof(int))];
            msghdr h{};
            h.msg_iov = &io;
            h.msg_iovlen = 1;
            h.msg_control = control;
            h.msg_controllen = sizeof control;
#ifdef MSG_CMSG_CLOEXEC
            const ssize_t n = ::recvmsg(fd_, &h, MSG_CMSG_CLOEXEC);
#else
            const ssize_t n = ::recvmsg(fd_, &h, 0);
#endif
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) break;
            for (cmsghdr* c = CMSG_FIRSTHDR(&h); c != nullptr; c = CMSG_NXTHDR(&h, c)) {
                if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) continue;
                const std::size_t count = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                for (std::size_t i = 0; i < count; ++i) {
                    int fd = -1;
                    std::memcpy(&fd, CMSG_DATA(c) + i * sizeof(int), sizeof(int));
                    close_on_exec(fd);
                    fds.push_back(fd);
                }
            }
            if (n == 0) break;
            for (json& m : frames.feed({buf.data(), static_cast<std::size_t>(n)})) route(std::move(m), fds);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fem-sdk: the connection to the kernel broke: %s\n", e.what());
    }
    for (int fd : fds) ::close(fd);
    end();
}

void Connection::route(json m, std::deque<int>& fds) {
    const std::string method = m.value("method", "");
    const json p = m.value("params", json::object());
    if (method.empty()) {
        const std::scoped_lock g(lock_);
        const auto w = m["id"].is_number_integer() ? waiting_.find(m["id"].get<std::int64_t>()) : waiting_.end();
        if (w == waiting_.end()) return;  // the call it belonged to was cancelled
        w->second->answer = std::move(m);
        w->second->done = true;
        changed_.notify_all();
    } else if (method == "$/segment_open") {
        const std::string name = p.at("name").get<std::string>();
        if (fds.empty()) throw Error(codes::transport::fd_pass, "segment " + name + " has no descriptor");
        const int fd = fds.front();
        fds.pop_front();
        segments.add(map_segment(name, p.at("len").get<std::size_t>(), p.value("sealed", false), fd));
    } else if (method == "$/segment_closed") {
        segments.closed(p.at("name").get<std::string>());
    } else if (method == "$/cancel") {
        const std::scoped_lock g(lock_);
        const json id = p.value("id", current_);
        cancelled_.insert(id);
        if (id != current_ || current_.is_null()) return;
        cancel();
        for (auto& [_, w] : waiting_) w->cancelled = true;
        changed_.notify_all();
    } else if (m.contains("id")) {
        const std::scoped_lock g(lock_);
        calls_.push_back(std::move(m));
        changed_.notify_all();
    }
}

void Connection::end() {
    const std::scoped_lock g(lock_);
    const bool gone = !closed_;
    closed_ = true;
    cancel();
    for (auto& [_, w] : waiting_) w->cancelled = true;
    changed_.notify_all();
    if (gone && !current_.is_null()) {
        // Nobody waits for this call any more: do not compute forever.
        std::thread([] {
            std::this_thread::sleep_for(orphan_grace);
            std::_Exit(1);
        }).detach();
    }
}

// ---------------------------------------------------------------- tiers

int detail::serve(const ModuleInfo& info) noexcept {
    try {
        const int fd = kernel_socket();
        if (fd < 0) {
            std::fprintf(stderr,
                         "This is a FEM module: the kernel starts it, for example with\n"
                         "`fem run problem.toml --module-dir <the folder that holds the module>`.\n"
                         "To try it alone, use fem::testing::FakeKernel.\n");
            return 2;
        }
        // Ctrl-C reaches the whole process group; the kernel stops its modules.
        std::signal(SIGINT, SIG_IGN);
        Connection c(fd);
        Session s(info, c, "T1");
        c.serve([&](const std::string& method, const json& params) { return s.handle(method, params); });
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fem-sdk: %s\n", e.what());
        return 1;
    }
}

}  // namespace fem
