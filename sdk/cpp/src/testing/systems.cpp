#include <fem/codes.hpp>
#include <fem/testing.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace fem::testing {

extern const char* const fixture_systems;

namespace {

const nlohmann::json& pack() {
    static const nlohmann::json all = nlohmann::json::parse(fixture_systems);
    return all;
}

const nlohmann::json& find(const char* kind, const std::string& name) {
    std::string known;
    for (const auto& s : pack().at(kind)) {
        if (s.at("name") == name) return s;
        known += (known.empty() ? "" : ", ") + s.at("name").get<std::string>();
    }
    throw std::invalid_argument("no system '" + name + "'; there are " + known);
}

Matrix dense(const nlohmann::json& rows) {
    Matrix m(rows.size());
    for (std::size_t i = 0; i < m.n; ++i)
        for (std::size_t j = 0; j < m.n; ++j) m(i, j) = rows.at(i).at(j).get<double>();
    return m;
}

}  // namespace

Matrix::Matrix(std::initializer_list<std::initializer_list<double>> rows) : Matrix(rows.size()) {
    std::size_t i = 0;
    for (const auto& r : rows) {
        if (r.size() != n) throw std::invalid_argument("the matrix is not square");
        std::copy(r.begin(), r.end(), a.begin() + static_cast<std::ptrdiff_t>(n * i++));
    }
}

Matrix Matrix::identity(std::size_t n) {
    Matrix m(n);
    for (std::size_t i = 0; i < n; ++i) m(i, i) = 1.0;
    return m;
}

Matrix Matrix::from(const CsrMatrix& c) {
    if (c.rows() != c.cols()) throw std::invalid_argument("the matrix is not square");
    Matrix m(c.rows());
    const auto start = c.indptr();
    for (std::size_t i = 0; i < m.n; ++i)
        for (auto k = start[i]; k < start[i + 1]; ++k)
            m(i, static_cast<std::size_t>(c.indices()[static_cast<std::size_t>(k)])) += c.data()[static_cast<std::size_t>(k)];
    return m;
}

CsrMatrix Matrix::csr(const std::string& unit) const {
    std::vector<std::int64_t> start{0};
    std::vector<std::int32_t> col;
    std::vector<double> val;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if ((*this)(i, j) == 0.0) continue;
            col.push_back(static_cast<std::int32_t>(j));
            val.push_back((*this)(i, j));
        }
        start.push_back(static_cast<std::int64_t>(col.size()));
    }
    return CsrMatrix::build(n, n, std::move(start), std::move(col), Array(std::move(val), unit));
}

std::vector<double> Matrix::times(std::span<const double> x) const {
    if (x.size() != n) throw Error(codes::pxf::shape, "a matrix of " + std::to_string(n) + " times " + std::to_string(x.size()) + " values");
    std::vector<double> y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) y[i] += (*this)(i, j) * x[j];
    return y;
}

std::vector<double> Matrix::solve(std::vector<double> b) const {
    if (b.size() != n) throw Error(codes::pxf::shape, "a matrix of " + std::to_string(n) + ", a right side of " + std::to_string(b.size()));
    Matrix m = *this;
    // Gauss elimination with row exchange.
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        for (std::size_t i = k + 1; i < n; ++i)
            if (std::abs(m(i, k)) > std::abs(m(p, k))) p = i;
        if (m(p, k) == 0.0) throw Error(codes::linalg::singular, "no pivot in column " + std::to_string(k));
        if (p != k) {
            for (std::size_t j = 0; j < n; ++j) std::swap(m(p, j), m(k, j));
            std::swap(b[p], b[k]);
        }
        for (std::size_t i = k + 1; i < n; ++i) {
            const double f = m(i, k) / m(k, k);
            for (std::size_t j = k; j < n; ++j) m(i, j) -= f * m(k, j);
            b[i] -= f * b[k];
        }
    }
    for (std::size_t i = n; i-- > 0;) {
        for (std::size_t j = i + 1; j < n; ++j) b[i] -= m(i, j) * b[j];
        b[i] /= m(i, i);
    }
    return b;
}

// --------------------------------------------------------------- System

std::size_t System::size() const {
    if (matrices.empty()) throw std::invalid_argument("the system has no matrices");
    const std::size_t n = matrices.begin()->second.n;
    for (const auto& [_, m] : matrices)
        if (m.n != n) throw std::invalid_argument("the matrices have different sizes");
    return n;
}

std::vector<double> System::orders() const {
    std::vector<double> v;
    for (auto i = matrices.rbegin(); i != matrices.rend(); ++i) v.push_back(i->first);
    return v;
}

bool System::classical() const {
    return std::all_of(matrices.begin(), matrices.end(),
                       [](const auto& m) { return m.first == 0.0 || m.first == 1.0 || m.first == 2.0; });
}

std::size_t System::states() const { return static_cast<std::size_t>(std::max(1.0, std::ceil(orders().at(0)))); }

std::map<std::string, Matrix> System::operators() const {
    std::map<std::string, Matrix> out;
    const auto all = orders();
    for (std::size_t i = 0; i < all.size(); ++i) {
        const std::string name = !classical() ? "atom" + std::to_string(i) : all[i] == 0.0 ? "K" : i == 0 ? "M" : "C";
        out.emplace(name, matrices.at(all[i]));
    }
    return out;
}

LinearSystem systems::linear(const std::string& name) {
    const auto& s = find("linear", name);
    LinearSystem out{dense(s.at("matrix")), s.at("rhs").get<std::vector<double>>(), {}, s.at("symmetric"), s.at("positive_definite")};
    if (!s.at("solution").is_null()) out.solution = s.at("solution").get<std::vector<double>>();
    return out;
}

EigenProblem systems::eigen(const std::string& name) {
    const auto& s = find("eigen", name);
    EigenProblem out{dense(s.at("k")), {}, {}, s.at("symmetric")};
    out.m = s.at("m").is_null() ? Matrix::identity(out.k.n) : dense(s.at("m"));
    for (const auto& v : s.at("values")) out.values.emplace_back(v.at(0).get<double>(), v.at(1).get<double>());
    return out;
}

System systems::scalar_decay(double rate) {
    System s;
    s.matrices = {{1.0, Matrix{{1.0}}}, {0.0, Matrix{{rate}}}};
    s.exact = [rate](double t) { return std::vector<double>{std::exp(-rate * t)}; };
    return s;
}

System systems::harmonic_oscillator(double omega) {
    System s;
    s.matrices = {{2.0, Matrix{{1.0}}}, {0.0, Matrix{{omega * omega}}}};
    s.exact = [omega](double t) { return std::vector<double>{std::cos(omega * t)}; };
    return s;
}

System systems::heat_1d(std::size_t n) {
    const double h = 1.0 / static_cast<double>(n + 1);
    const auto tridiagonal = [n](double d, double e) {
        Matrix m(n);
        for (std::size_t i = 0; i < n; ++i) {
            m(i, i) = d;
            if (i > 0) m(i, i - 1) = m(i - 1, i) = e;
        }
        return m;
    };
    System s;
    s.matrices = {{1.0, tridiagonal(4 * h / 6, h / 6)}, {0.0, tridiagonal(2 / h, -1 / h)}};
    const double c = std::cos(std::numbers::pi * h), rate = 6 / (h * h) * (1 - c) / (2 + c);
    s.exact = [n, h, rate](double t) {
        std::vector<double> u(n);
        for (std::size_t i = 0; i < n; ++i)
            u[i] = std::sin(std::numbers::pi * h * static_cast<double>(i + 1)) * std::exp(-rate * t);
        return u;
    };
    return s;
}

System systems::fractional_relaxation(double alpha, double rate) {
    if (!(alpha > 0.0 && alpha < 1.0)) throw std::invalid_argument("alpha must lie between 0 and 1");
    System s;
    s.matrices = {{alpha, Matrix{{1.0}}}, {0.0, Matrix{{rate}}}};
    s.exact = [alpha, rate](double t) {
        const double z = rate * std::pow(t, alpha);
        if (alpha == 0.5) return std::vector<double>{std::exp(z * z) * std::erfc(z)};
        if (z > 5) throw std::invalid_argument("rate t^alpha is too large for the series");
        long double sum = 0.0L;
        for (int k = 0; k * alpha + 1 < 170; ++k) {
            const long double term = std::pow(static_cast<long double>(z), k) / std::tgamma(static_cast<long double>(k * alpha + 1));
            sum += k % 2 != 0 ? -term : term;
            if (term < 1e-19L && k > z) break;
        }
        return std::vector<double>{static_cast<double>(sum)};
    };
    return s;
}

}  // namespace fem::testing
