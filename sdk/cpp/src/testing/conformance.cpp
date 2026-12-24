// `fem test`, from a C++ test.
#include <sys/wait.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

#include <fem/testing.hpp>

namespace fem::testing {

namespace {

/// One argument for the shell.
std::string quoted(const std::string& s) {
    std::string q = "'";
    for (const char c : s) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return q + "'";
}

void run(const std::string& arguments) {
    const char* fem = std::getenv("FEM");
    const std::string program = fem != nullptr && *fem != '\0' ? fem : "fem";
    std::FILE* pipe = ::popen((quoted(program) + " test " + arguments + " 2>&1").c_str(), "r");
    if (pipe == nullptr) throw std::runtime_error("cannot start " + program);
    std::string said;
    std::array<char, 4096> part{};
    while (const std::size_t n = std::fread(part.data(), 1, part.size(), pipe)) said.append(part.data(), n);
    const int status = ::pclose(pipe);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 127)
        throw std::runtime_error("conformance() needs the fem program: put it on PATH or set FEM\n" + said);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) throw Failure("fem test " + arguments + " failed:\n" + said);
}

}  // namespace

void conformance(const std::string& folder, const std::string& level, bool examples) {
    const std::string where = quoted(std::filesystem::absolute(folder).string());
    run("--conformance " + where + " --level " + quoted(level));
    if (examples) run("--examples " + where);
}

}  // namespace fem::testing
