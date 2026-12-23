// The module's end of the socket, against a kernel made by hand.
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <thread>

#include <fem/codes.hpp>
#include <fem/testing.hpp>
#include <fem/transport.hpp>

using fem::json;

namespace {

struct Kernel {
    Kernel() {
        int ends[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, ends) != 0) throw std::runtime_error("no socket pair");
        fd = ends[0];
        const timeval patience{10, 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &patience, sizeof patience);
        conn = std::make_unique<fem::Connection>(ends[1]);
        module = std::thread([this] {
            conn->serve([this](const std::string& m, const json& p) { return answer(m, p); });
        });
    }
    ~Kernel() {
        ::close(fd);
        module.join();
    }

    json answer(const std::string& method, const json& p) {
        if (method == "echo") return p;
        if (method == "sum") {
            const fem::Segment s = conn->segments.get(p["name"]);
            double sum = 0;
            for (std::size_t i = 0; i < s.size / 8; ++i) sum += reinterpret_cast<const double*>(s.data)[i];
            return sum;
        }
        if (method == "ask") {
            conn->notify("log", {{"level", "info"}, {"message", "asking the kernel"}});
            return conn->request("core.test.double", p);
        }
        throw fem::UnknownMethod(method);
    }

    void send(const json& m, int pass = -1) {
        const std::string f = fem::encode_frame(m);
        iovec io{const_cast<char*>(f.data()), f.size()};
        msghdr h{};
        h.msg_iov = &io;
        h.msg_iovlen = 1;
        alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
        if (pass >= 0) {
            h.msg_control = control;
            h.msg_controllen = sizeof control;
            cmsghdr* c = CMSG_FIRSTHDR(&h);
            c->cmsg_level = SOL_SOCKET;
            c->cmsg_type = SCM_RIGHTS;
            c->cmsg_len = CMSG_LEN(sizeof(int));
            std::memcpy(CMSG_DATA(c), &pass, sizeof(int));
        }
        FEM_CHECK(::sendmsg(fd, &h, 0) == static_cast<ssize_t>(f.size()));
    }
    void call(int id, const std::string& method, const json& params) {
        send({{"jsonrpc", "2.0"}, {"id", id}, {"method", method}, {"params", params}});
    }
    void tell(const std::string& method, const json& params, int pass = -1) {
        send({{"jsonrpc", "2.0"}, {"method", method}, {"params", params}}, pass);
    }
    json read() {
        while (ready.empty()) {
            char b[4096];
            const ssize_t n = ::recv(fd, b, sizeof b, 0);
            if (n <= 0) throw fem::testing::Failure("the module did not answer");
            for (json& m : frames.feed({b, static_cast<std::size_t>(n)})) ready.push_back(std::move(m));
        }
        json m = ready.front();
        ready.erase(ready.begin());
        return m;
    }

    int fd = -1;
    std::unique_ptr<fem::Connection> conn;
    std::thread module;
    fem::FrameReader frames;
    std::vector<json> ready;
};

int shared(const std::vector<double>& v) {
    std::string path = (std::filesystem::temp_directory_path() / "fem-test-XXXXXX").string();
    const int fd = ::mkstemp(path.data());
    ::unlink(path.c_str());
    const auto n = static_cast<ssize_t>(8 * v.size());
    FEM_CHECK(::write(fd, v.data(), v.size() * 8) == n);
    return fd;
}

}  // namespace

FEM_TEST(echo_and_errors) {
    Kernel k;
    k.call(1, "echo", {{"x", {1, "é"}}});
    FEM_CHECK(k.read()["result"] == json({{"x", {1, "é"}}}));
    k.call(2, "nothing", json::object());
    FEM_CHECK(k.read()["error"]["code"] == -32601);
    k.call(3, "sum", {{"name", "fem-none"}});
    FEM_CHECK(k.read()["error"]["data"]["code"] == "pxf.bad_ref");
}

FEM_TEST(shared_memory) {
    Kernel k;
    const int fd = shared({1.0, 2.0, 3.0});
    k.tell("$/segment_open", {{"name", "fem-1"}, {"len", 24}, {"sealed", true}}, fd);
    ::close(fd);
    k.call(1, "sum", {{"name", "fem-1"}});
    FEM_CHECK(k.read()["result"] == 6.0);
    k.tell("$/segment_closed", {{"name", "fem-1"}});
    k.call(2, "sum", {{"name", "fem-1"}});
    FEM_CHECK(k.read().contains("error"));
}

FEM_TEST(a_call_that_calls_back) {
    Kernel k;
    k.call(1, "ask", {{"x", 21}});
    FEM_CHECK(k.read()["method"] == "log");
    const json q = k.read();
    FEM_CHECK(q["method"] == "core.test.double");
    k.send({{"jsonrpc", "2.0"}, {"id", q["id"]}, {"result", 42}});
    FEM_CHECK(k.read() == json({{"jsonrpc", "2.0"}, {"id", 1}, {"result", 42}}));
}

FEM_TEST(cancel_ends_a_waiting_call) {
    Kernel k;
    k.call(5, "ask", {{"x", 1}});
    k.read(), k.read();
    k.tell("$/cancel", {{"id", 5}});
    FEM_CHECK(k.read()["error"]["data"]["code"] == fem::codes::runtime::cancelled.text);
    k.call(6, "echo", json::object());
    FEM_CHECK(k.read()["result"] == json::object());
}

FEM_TEST(service_errors_reach_the_module) {
    Kernel k;
    k.call(1, "ask", {{"x", 1}});
    k.read();
    const json q = k.read();
    k.send({{"jsonrpc", "2.0"}, {"id", q["id"]},
            {"error", {{"code", -32005}, {"message", "no"},
                       {"data", {{"code", "linalg.singular"}, {"category", "numerical"}, {"message", "no"}}}}}});
    // The module lets it pass, so it comes back as the module's own error.
    FEM_CHECK(k.read()["error"]["data"]["code"] == "linalg.singular");
}

FEM_TEST(frames_that_are_too_large) {
    const std::string head("\0\0\x10\x01", 4);  // 17 MiB
    FEM_CHECK_ERROR(fem::FrameReader().feed(head), fem::codes::transport::frame_too_large);
    FEM_CHECK_ERROR(fem::encode_frame({{"x", std::string(fem::max_frame, 'a')}}), fem::codes::transport::frame_too_large);
}

FEM_TEST(objects_check_their_bounds) {
    struct Nothing : fem::Link {
        json request(const std::string&, const json&) override { return nullptr; }
        void notify(const std::string&, const json&) override {}
    } link;
    alignas(64) std::byte memory[64] = {};
    link.segments.add({"fem-1", memory, sizeof memory, nullptr});
    const fem::Wire wire(link);
    const auto vector = [&](int n) {
        return json{{"type", "Vector"}, {"version", "1.0"}, {"meta", json::object()},
                    {"arrays", {{"values", {{"dtype", "f64"}, {"shape", {n}}, {"unit", "1"}, {"ref", "shm://fem-1/0"}}}}}};
    };
    FEM_CHECK(wire.object(vector(8)).at("values").size() == 8);
    FEM_CHECK_ERROR(wire.object(vector(9)), fem::codes::shm::bad_view);
}

FEM_TEST_MAIN
