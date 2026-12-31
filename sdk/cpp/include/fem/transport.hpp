#pragma once
/// Tier T1 on the wire (D-081): u32 length + JSON frames on a Unix socket, JSON-RPC
/// both ways, and shared-memory descriptors next to the frames.
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <fem/wire.hpp>

namespace fem {

inline constexpr std::size_t max_frame = 16 * 1024 * 1024;

/// One frame: the length as little-endian u32, then the JSON text.
std::string encode_frame(const json& message);

/// Cuts a byte stream into messages.
class FrameReader {
public:
    std::vector<json> feed(std::string_view data);

private:
    std::string buf_;
};

/// Asked for a method this side does not have.
class UnknownMethod : public Error {
public:
    explicit UnknownMethod(const std::string& method);
};

/// Maps a received descriptor and closes it; `sealed` memory is read-only.
Segment map_segment(const std::string& name, std::size_t size, bool sealed, int fd);

/// The module's end of the socket. A reader thread takes every frame, so that
/// memory and cancel messages are handled while a call computes.
class Connection final : public Link {
public:
    /// Owns the descriptor.
    explicit Connection(int fd);
    ~Connection() override;

    json request(const std::string& method, const json& params) override;
    void notify(const std::string& method, const json& params) override;
    void hand_over(const std::string& segment) override;

    /// Answers requests, one at a time, until `shutdown` or the end of the kernel.
    void serve(const std::function<json(const std::string&, const json&)>& handler);
    void close();

private:
    struct Waiting {
        bool done = false;
        bool cancelled = false;
        json answer;
    };

    void send(const std::string& frame);
    void read();
    void route(json m, std::deque<int>& fds);
    void end();

    int fd_;
    std::mutex send_lock_;
    std::mutex lock_;
    std::condition_variable changed_;
    std::int64_t next_id_ = 0;
    std::map<std::int64_t, Waiting*> waiting_;
    std::deque<json> calls_;
    json current_ = nullptr;
    std::set<json> cancelled_;
    bool closed_ = false;
    std::thread reader_;
};

/// The socket the kernel gave this process, or -1.
int kernel_socket();

}  // namespace fem
