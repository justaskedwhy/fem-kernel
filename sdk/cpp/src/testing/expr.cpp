#include "expr.hpp"

#include <fem/codes.hpp>

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <vector>

namespace fem::testing {

namespace {

class Parser {
public:
    Parser(const std::string& text, const std::function<const double*(const std::string&)>& name)
        : text_(text), name_(name) {}

    double all() {
        const double v = value(0);
        if (peek() != '\0') fail("unexpected text after the expression");
        return v;
    }

private:
    [[noreturn]] void fail(const std::string& why) const {
        throw Error(codes::form::parse_, "\"" + text_ + "\": " + why);
    }
    char peek() {
        while (at_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[at_]))) ++at_;
        return at_ < text_.size() ? text_[at_] : '\0';
    }
    void expect(char c) {
        if (peek() != c) fail(std::string("expected '") + c + "'");
        ++at_;
    }

    /// A value and the operators that bind it at least as strongly as `least`.
    double value(int least) {
        double left = operand();
        for (;;) {
            const char op = peek();
            const int binds = op == '+' || op == '-' ? 1 : op == '*' || op == '/' ? 3 : op == '^' ? 7 : -1;
            if (binds < 0 || binds < least) return left;
            ++at_;
            // ^ is right associative and above the minus sign: -x^2 = -(x^2).
            const double right = value(op == '^' ? 6 : binds + 1);
            if (op == '+') left += right;
            else if (op == '-') left -= right;
            else if (op == '*') left *= right;
            else if (op == '/') left /= right;
            else left = std::pow(left, right);
        }
    }

    double operand() {
        const char c = peek();
        if (c == '\0') fail("unexpected end of expression");
        if (c == '-' || c == '+') {
            ++at_;
            const double v = value(5);
            return c == '-' ? -v : v;
        }
        if (c == '(') {
            ++at_;
            const double v = value(0);
            expect(')');
            return v;
        }
        const auto next = at_ + 1 < text_.size() ? static_cast<unsigned char>(text_[at_ + 1]) : 0;
        if (std::isdigit(static_cast<unsigned char>(c)) || (c == '.' && std::isdigit(next))) return number();
        if (!std::isalpha(static_cast<unsigned char>(c)) && c != '_') fail(std::string("unexpected '") + c + "'");
        std::string name;
        while (at_ < text_.size() && (std::isalnum(static_cast<unsigned char>(text_[at_])) || text_[at_] == '_'))
            name += text_[at_++];
        if (const double* v = name_(name)) return *v;
        if (name == "pi") return std::numbers::pi;
        return call(name);
    }

    double number() {
        const std::size_t start = at_;
        const auto digit = [&](std::size_t i) { return i < text_.size() && std::isdigit(static_cast<unsigned char>(text_[i])); };
        while (digit(at_) || (at_ < text_.size() && text_[at_] == '.')) ++at_;
        if (at_ < text_.size() && (text_[at_] == 'e' || text_[at_] == 'E')) {
            std::size_t i = at_ + 1;
            if (i < text_.size() && (text_[i] == '+' || text_[i] == '-')) ++i;
            if (digit(i)) {
                while (digit(i)) ++i;
                at_ = i;
            }
        }
        const std::string s = text_.substr(start, at_ - start);
        if (s.find('.') != s.rfind('.')) fail("bad number '" + s + "'");
        return std::strtod(s.c_str(), nullptr);
    }

    double call(const std::string& f) {
        const std::size_t count = f == "exp" || f == "log" || f == "sqrt" || f == "sin" || f == "cos" || f == "abs" ? 1
                                  : f == "min" || f == "max" || f == "pow" || f == "atan2"                          ? 2
                                  : f == "ifelse"                                                                   ? 3
                                                                                                                    : 0;
        if (count == 0) fail("unknown name '" + f + "'");
        expect('(');
        std::vector<double> v{value(0)};
        while (peek() == ',') {
            ++at_;
            v.push_back(value(0));
        }
        expect(')');
        if (v.size() != count) fail(f + " takes " + std::to_string(count) + " argument(s), got " + std::to_string(v.size()));
        if (f == "exp") return std::exp(v[0]);
        if (f == "log") return std::log(v[0]);
        if (f == "sqrt") return std::sqrt(v[0]);
        if (f == "sin") return std::sin(v[0]);
        if (f == "cos") return std::cos(v[0]);
        if (f == "abs") return std::abs(v[0]);
        if (f == "min") return std::fmin(v[0], v[1]);
        if (f == "max") return std::fmax(v[0], v[1]);
        if (f == "pow") return std::pow(v[0], v[1]);
        if (f == "atan2") return std::atan2(v[0], v[1]);
        return v[0] > 0.0 ? v[1] : v[2];
    }

    const std::string& text_;
    const std::function<const double*(const std::string&)>& name_;
    std::size_t at_ = 0;
};

}  // namespace

double evaluate(const std::string& text, const std::function<const double*(const std::string&)>& name) {
    return Parser(text, name).all();
}

}  // namespace fem::testing
