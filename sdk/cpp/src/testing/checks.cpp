#include <fem/testing.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>

namespace fem::testing {

namespace {

struct Test {
    const char* name;
    void (*run)();
};

std::vector<Test>& tests() {
    static std::vector<Test> all;
    return all;
}

struct Skipped {
    std::string why;
};

std::string number(double x) {
    char b[32];
    std::snprintf(b, sizeof b, "%.17g", x);
    return b;
}

std::string place(const char* file, int line) { return std::string(file) + ":" + std::to_string(line) + ": "; }

}  // namespace

void near(std::span<const double> found, std::span<const double> expected, double tolerance) {
    if (found.size() != expected.size())
        throw Failure("found " + std::to_string(found.size()) + " values, expected " + std::to_string(expected.size()));
    double scale = 1.0, worst = -1.0;
    std::size_t at = 0;
    for (double x : expected) scale = std::max(scale, std::abs(x));
    for (std::size_t i = 0; i < found.size(); ++i) {
        const double d = std::abs(found[i] - expected[i]);
        if (std::isnan(d) || d > worst) worst = d, at = i;
        if (std::isnan(d)) break;
    }
    if (found.empty() || worst <= tolerance * scale) return;
    throw Failure("entry " + std::to_string(at) + " is " + number(found[at]) + ", expected " + number(expected[at]) +
                  " within " + number(tolerance * scale));
}

void near(const std::vector<double>& found, const std::vector<double>& expected, double tolerance) {
    near(std::span<const double>(found), std::span<const double>(expected), tolerance);
}

void near(const Array& found, std::span<const double> expected, double tolerance) {
    near(found.span<double>(), expected, tolerance);
}

void near(double found, double expected, double tolerance) {
    near(std::span<const double>(&found, 1), std::span<const double>(&expected, 1), tolerance);
}

void skip(const std::string& why) { throw Skipped{why}; }

void detail::check(bool ok, const char* text, const char* file, int line) {
    if (!ok) throw Failure(place(file, line) + text);
}

void detail::check_error(const std::function<void()>& f, std::string_view code, const char* file, int line) {
    try {
        f();
    } catch (const Error& e) {
        if (e.code() == code) return;
        throw Failure(place(file, line) + "expected the error " + std::string(code) + ", found " + e.what());
    }
    throw Failure(place(file, line) + "expected the error " + std::string(code) + ", found none");
}

detail::Registration::Registration(const char* name, void (*run)()) { tests().push_back({name, run}); }

int detail::run(int argc, char** argv) {
    int failed = 0, ran = 0;
    for (const Test& t : tests()) {
        bool wanted = argc < 2;
        for (int i = 1; i < argc; ++i) wanted = wanted || std::strstr(t.name, argv[i]) != nullptr;
        if (!wanted) continue;
        ++ran;
        std::string why;
        try {
            t.run();
            std::printf("ok      %s\n", t.name);
            continue;
        } catch (const Skipped& s) {
            std::printf("skipped %s: %s\n", t.name, s.why.c_str());
            continue;
        } catch (const std::exception& e) {
            why = e.what();
        } catch (...) {
            why = "unknown exception";
        }
        std::printf("FAILED  %s: %s\n", t.name, why.c_str());
        ++failed;
    }
    std::printf("%d tests, %d failed\n", ran, failed);
    return failed > 0 || ran == 0 ? 1 : 0;
}

}  // namespace fem::testing
