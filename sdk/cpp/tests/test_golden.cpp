// The examples in schemas/examples, which the kernel's own tests read too.
#include <fstream>
#include <iterator>
#include <set>

#include <fem/msg/check.hpp>
#include <fem/msg/envelope.hpp>
#include <fem/msg/error.hpp>
#include <fem/msg/iface.hpp>
#include <fem/msg/lock.hpp>
#include <fem/msg/manifest.hpp>
#include <fem/msg/problem.hpp>
#include <fem/msg/run.hpp>
#include <fem/testing.hpp>
#include <fem/transport.hpp>

using fem::json;

namespace {

std::string slurp(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(std::string("cannot read ") + path);
    return {std::istreambuf_iterator<char>(in), {}};
}
const json& golden() {
    static const json all = json::parse(slurp(FEM_GOLDEN));
    return all;
}

/// Reads and writes `data` with the type of its area.
json round_trip(const std::string& area, const json& data) {
    using namespace fem::msg;
    if (area == "batch") return envelope::BatchParams::parse(data, area).to_json();
    if (area == "error") return error::Document::parse(data, area).to_json();
    if (area == "iface") return iface::Document::parse(data, area).to_json();
    if (area == "lock") return lock::Document::parse(data, area).to_json();
    if (area == "manifest") return manifest::Document::parse(data, area).to_json();
    if (area == "msg") return envelope::Document::parse(data, area).to_json();
    if (area == "problem") return problem::Document::parse(data, area).to_json();
    if (area == "run") return run::Document::parse(data, area).to_json();
    throw std::logic_error("no type for the area " + area);
}

/// Documents that only the kernel reads and writes, and lists of requests.
bool not_for_modules(const std::string& area) {
    return area == "services" || area == "attestation" || area == "conformance";
}

bool refused(const std::function<void()>& f) {
    try {
        f();
    } catch (const fem::Error&) {
        return true;
    }
    return false;
}

}  // namespace

FEM_TEST(valid_examples_survive_a_round_trip) {
    int n = 0;
    for (const json& e : golden()["valid"]) {
        const std::string area = e["area"], at = area + "/" + e["name"].get<std::string>();
        if (not_for_modules(area)) continue;
        ++n;
        const json back = round_trip(area, e["data"]);
        if (back != e["data"]) throw fem::testing::Failure(at + ": " + json::diff(e["data"], back).dump());
    }
    FEM_CHECK(n > 10);
}

FEM_TEST(invalid_examples_are_refused) {
    int n = 0;
    for (const json& e : golden()["invalid"]) {
        const std::string area = e["area"], at = area + "/" + e["name"].get<std::string>();
        if (not_for_modules(area)) continue;
        ++n;
        if (!refused([&] { round_trip(area, e["data"]); })) throw fem::testing::Failure(at + " was accepted");
    }
    FEM_CHECK(n > 10);
}

FEM_TEST(service_requests) {
    for (const char* kind : {"valid", "invalid"})
        for (const json& e : golden()[kind]) {
            if (e["area"] != "services") continue;
            for (const json& r : e["data"]) {
                const bool bad = refused([&] { FEM_CHECK(fem::msg::check_service(r["method"], &r["params"], nullptr)); });
                if (bad != (std::string(kind) == "invalid")) throw fem::testing::Failure(std::string(kind) + ": " + r.dump());
            }
        }
}

// ----------------------------------------------------------- recorded frames

FEM_TEST(frames_in_any_pieces) {
    const std::string raw = slurp(FEM_FRAMES);
    for (const std::size_t chunk : {std::size_t{1}, std::size_t{7}, std::size_t{4096}, raw.size()}) {
        fem::FrameReader reader;
        std::vector<json> found;
        for (std::size_t i = 0; i < raw.size(); i += chunk)
            for (json& m : reader.feed(std::string_view(raw).substr(i, chunk))) found.push_back(std::move(m));
        const json& frames = golden()["frames"];
        FEM_CHECK(found.size() == frames.size());
        for (std::size_t i = 0; i < found.size(); ++i) FEM_CHECK(found[i] == frames[i]["message"]);
    }
}

FEM_TEST(the_sdk_writes_frames_the_kernel_reads) {
    // The keys may come in another order than in the recording, so what counts is the
    // length in front and the message behind it.
    for (const json& f : golden()["frames"]) {
        const std::string frame = fem::encode_frame(f["message"]);
        std::size_t n = 0;
        for (int i = 0; i < 4; ++i) n |= static_cast<std::size_t>(static_cast<unsigned char>(frame[static_cast<std::size_t>(i)])) << (8 * i);
        FEM_CHECK(n + 4 == frame.size());
        FEM_CHECK(json::parse(frame.substr(4)) == f["message"]);
    }
}

FEM_TEST(frame_messages_match_their_schemas) {
    using namespace fem::msg::envelope;
    const std::map<std::string, std::function<void(const json&)>> bodies{
        {"InitializeParams", [](const json& b) { InitializeParams::parse(b, "body"); }},
        {"InitializeResult", [](const json& b) { InitializeResult::parse(b, "body"); }},
        {"RunParams", [](const json& b) { RunParams::parse(b, "body"); }},
        {"RunResult", [](const json& b) { RunResult::parse(b, "body"); }},
        {"BatchParams", [](const json& b) { BatchParams::parse(b, "body"); }},
        {"BatchResult", [](const json& b) { BatchResult::parse(b, "body"); }},
        {"LogParams", [](const json& b) { LogParams::parse(b, "body"); }},
        {"ProgressParams", [](const json& b) { ProgressParams::parse(b, "body"); }},
        {"CancelParams", [](const json& b) { CancelParams::parse(b, "body"); }},
        {"SegmentOpenParams", [](const json& b) { SegmentOpenParams::parse(b, "body"); }},
        {"SegmentClosedParams", [](const json& b) { SegmentClosedParams::parse(b, "body"); }},
    };
    for (const json& f : golden()["frames"]) {
        const json& m = f["message"];
        FEM_CHECK(Document::parse(m, "message").to_json() == m);
        if (!f.contains("schema")) continue;
        const auto body = bodies.find(f["schema"].get<std::string>());
        if (body == bodies.end()) throw fem::testing::Failure("no type for " + f["schema"].dump());
        body->second(m.contains("method") ? m["params"] : m["result"]);
    }
}

FEM_TEST_MAIN
