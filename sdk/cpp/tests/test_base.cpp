// Units, errors, params, objects and the helpers for tests themselves.
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>

#include <fem/sdk.hpp>
#include <fem/testing.hpp>

using fem::json;
namespace codes = fem::codes;

FEM_TEST(units_follow_the_kernel) {
    FEM_CHECK(fem::Unit("N/m^2") == fem::Unit("Pa"));
    FEM_CHECK(!(fem::Unit("mm") == fem::Unit("m")));
    FEM_CHECK(fem::Unit("m") * fem::Unit("m") == fem::Unit("m").pow(2));
    FEM_CHECK((fem::Unit("m") / fem::Unit("m")).dimensionless());
    FEM_CHECK_ERROR(fem::Unit("no_such_unit"), codes::units::unknown_symbol);
    FEM_CHECK_ERROR(fem::check_units(fem::Unit("m"), fem::Unit("s"), "length"), codes::units::mismatch);
    fem::UnitTable table({{"ksi", "1000 lbf/in^2"}});
    FEM_CHECK(!table.parse("ksi").dimensionless());
}

FEM_TEST(quantities) {
    const fem::Quantity q("200e9 Pa");
    FEM_CHECK(q.value == 200e9 && q.unit == "Pa");
    FEM_CHECK(q.in("N/m^2") == 200e9);
    FEM_CHECK_ERROR(q.in("GPa"), codes::units::mismatch);
    FEM_CHECK(fem::Quantity("3").unit == "1");
}

FEM_TEST(errors_keep_their_cause) {
    try {
        try {
            throw fem::Error(codes::linalg::singular, "no pivot", {{"row", 3}});
        } catch (const fem::Error&) {
            throw fem::Error("mylab.step.failed", fem::Category::numerical, "the step failed").hint("smaller dt");
        }
    } catch (const fem::Error& e) {
        const json o = e.object();
        FEM_CHECK(o["code"] == "mylab.step.failed" && o["hint"] == "smaller dt");
        FEM_CHECK(o["cause"]["code"] == "linalg.singular" && o["cause"]["details"]["row"] == 3);
    }
}

FEM_TEST(params_say_what_is_wrong) {
    const fem::Params p{{"k", 2.0}, {"name", "x"}};
    FEM_CHECK(p.get<double>("k") == 2.0 && p.get("n", 7) == 7);
    FEM_CHECK_ERROR(p.get<double>("name"), codes::schema::invalid);
    FEM_CHECK_ERROR(p.get<double>("missing"), codes::schema::invalid);
}

FEM_TEST(params_lose_nothing) {
    const fem::Params p{{"tol", 0.001}, {"two", 2.0},  {"neg", -1}, {"big", 1e12}, {"yes", true},
                        {"n", 300},     {"l", {1, 2.5}}, {"huge", 9223372036854775807}, {"x", 1e300}};
    FEM_CHECK_ERROR(p.get("tol", 1), codes::schema::invalid);  // the fallback asks for an int
    FEM_CHECK(p.get<double>("tol", 1.0) == 0.001);
    FEM_CHECK(p.get<int>("two") == 2 && p.get<int>("neg") == -1 && p.get<std::int64_t>("big") == 1000000000000);
    FEM_CHECK(p.get<double>("n") == 300.0 && p.get<bool>("yes") && p.get<std::uint16_t>("n") == 300);
    FEM_CHECK_ERROR(p.get<std::size_t>("neg"), codes::schema::invalid);
    FEM_CHECK_ERROR(p.get<int>("big"), codes::schema::invalid);
    FEM_CHECK_ERROR(p.get<std::uint8_t>("n"), codes::schema::invalid);
    FEM_CHECK_ERROR(p.get<int>("yes"), codes::schema::invalid);
    FEM_CHECK_ERROR(p.get<std::vector<int>>("l"), codes::schema::invalid);
    FEM_CHECK(p.get<std::vector<double>>("l")[1] == 2.5);
    FEM_CHECK_ERROR(p.get<double>("huge"), codes::schema::invalid);
    FEM_CHECK(p.get<std::int64_t>("huge") == 9223372036854775807);
    FEM_CHECK_ERROR(p.get<float>("x"), codes::schema::invalid);
}

FEM_TEST(objects_check_themselves) {
    const auto a = fem::CsrMatrix::build(2, 2, std::vector<std::int64_t>{0, 1, 2}, std::vector<std::int32_t>{0, 1},
                                         fem::Array({2.0, 4.0}, "N/m"));
    a.check();
    FEM_CHECK(a.rows() == 2 && a.nnz() == 2);
    std::vector<double> y(2);
    a.multiply(std::vector<double>{1.0, 1.0}, y);
    FEM_CHECK(y[0] == 2.0 && y[1] == 4.0);

    // One row start too few, a column that does not exist, and no unit.
    FEM_CHECK_ERROR(fem::CsrMatrix::build(2, 2, std::vector<std::int64_t>{0, 2}, std::vector<std::int32_t>{0, 1},
                                          fem::Array({2.0, 4.0}, "1")).check(), codes::pxf::shape);
    FEM_CHECK_ERROR(fem::CsrMatrix::build(2, 2, std::vector<std::int64_t>{0, 1, 2}, std::vector<std::int32_t>{0, 5},
                                          fem::Array({2.0, 4.0}, "1")).check(), codes::pxf::index_range);
    FEM_CHECK_ERROR(fem::Vector(std::vector<double>{1.0}, "").check(), codes::pxf::unit_missing);
    FEM_CHECK_ERROR(fem::Mesh(fem::Vector(std::vector<double>{1.0}, "m")), codes::host::port_type);
}

FEM_TEST(copies_outlive_their_source) {
    std::vector<double> memory{1.0, 2.0};
    const fem::Array a(fem::DType::f64, {2}, "m", reinterpret_cast<const std::byte*>(memory.data()));
    const fem::Array kept = a.copy();
    memory[0] = 9.0;
    FEM_CHECK(a.span<double>()[0] == 9.0 && kept.span<double>()[0] == 1.0 && kept.unit() == "m");
}

FEM_TEST(views_check_their_indices_in_a_debug_build) {
    std::vector<double> four(4);
    const fem::view<double, 2> a(four.data(), 2, 2);
    a(1, 1) = 3.0;
    FEM_CHECK(four[3] == 3.0 && a.extent(1) == 2);
    const std::experimental::mdspan<double, std::experimental::dextents<std::size_t, 2>> plain = a;
    FEM_CHECK(plain(1, 1) == 3.0);
#ifndef NDEBUG
    // The same place as (1, 1).
    FEM_CHECK_ERROR(a(0, 3), codes::pxf::index_range);
    FEM_CHECK_ERROR(a(-1, 0), codes::pxf::index_range);
    try {
        a(0, 3) = 1.0;
    } catch (const fem::Error& e) {
        FEM_CHECK(e.message() == "index 3 on axis 1, which has 2 entries");
    }
#endif
}

FEM_TEST(systems_have_the_solutions_they_claim) {
    using namespace fem::testing;
    const auto residual = [](const System& s, const std::vector<double>& u, const std::vector<double>& du) {
        std::vector<double> r = s.matrices.at(0).times(u), m = s.matrices.at(1).times(du);
        for (std::size_t i = 0; i < r.size(); ++i) r[i] += m[i];
        return r;
    };
    for (const System& s : {systems::scalar_decay(2.0), systems::heat_1d(8)}) {
        constexpr double h = 1e-5, t = 0.05;
        auto a = s.exact(t - h), b = s.exact(t + h);
        for (std::size_t i = 0; i < a.size(); ++i) b[i] = (b[i] - a[i]) / (2 * h);
        near(residual(s, s.exact(t), b), std::vector<double>(a.size(), 0.0), 1e-7);
    }
    near(systems::harmonic_oscillator(2.0).exact(0.3), {std::cos(0.6)}, 1e-15);
    // E_(1/2)(-1) = e erfc(1)
    near(systems::fractional_relaxation().exact(1.0), {std::exp(1.0) * std::erfc(1.0)}, 1e-12);
}

FEM_TEST(systems_of_the_fixture_pack) {
    using namespace fem::testing;
    for (const char* name : {"laplace_2d", "convection_diffusion", "saddle_point"}) {
        const LinearSystem s = systems::linear(name);
        near(s.matrix.solve(s.rhs), s.solution.value(), 1e-12);
    }
    const LinearSystem open = systems::linear("pure_neumann");
    FEM_CHECK(!open.solution && open.symmetric && !open.positive_definite);
    const EigenProblem string = systems::eigen("string");
    FEM_CHECK(string.k.n == 10 && string.values.size() == 10 && string.symmetric);
    // The first mode is a sine: K x = l M x.
    std::vector<double> x(10);
    for (std::size_t i = 0; i < 10; ++i) x[i] = std::sin(std::acos(-1.0) * static_cast<double>(i + 1) / 11.0);
    auto mx = string.m.times(x);
    for (double& v : mx) v *= string.values[0].real();
    near(string.k.times(x), mx, 1e-12);
    FEM_CHECK(systems::eigen("ring").values.back() == std::complex<double>(3.0, 0.0));
    bool refused = false;
    try {
        systems::linear("nope");
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    FEM_CHECK(refused);
}

FEM_TEST(reference_batches) {
    using namespace fem::testing;
    near(reference("inner(grad(u), grad(v))*dx", unit_square_p1_batch()), laplace_p1_reference(), 1e-14);
    for (const char* cell : {"tri", "quad", "tet", "hex"}) {
        // The rows of a stiffness matrix add up to zero.
        const auto b = random_batch(cell, 3, 1);
        const auto k = reference("inner(grad(u), grad(v))*dx", b);
        const std::size_t n = b.nrows();
        FEM_CHECK(k.size() == 3 * n * n);
        for (std::size_t i = 0; i < k.size(); i += n) {
            double sum = 0;
            for (std::size_t j = 0; j < n; ++j) sum += k[i + j];
            near(sum, 0.0, 1e-12);
        }
    }
}

FEM_TEST(meshes_of_the_fixture_pack) {
    using namespace fem::testing;
    const auto names = fixtures::names();
    FEM_CHECK(names.size() == 12);
    for (const std::string& name : names) {
        const fem::Mesh m = fixtures::mesh(name);
        m.check();
        if (name == "square_polygon") continue;  // no reference shape
        double size = 0;
        for (std::size_t block = 0; block < m.num_blocks(); ++block) {
            fixtures::BatchOptions o;
            o.block = block;
            o.coefficients["c"] = [](std::array<double, 3> x) { return std::vector<double>{1 + 2 * x[0]}; };
            for (int order : {1, 2}) {
                const auto b = fixtures::cell_batch(name, order, o);
                b.check();
                const auto w = b.weights_detj();
                if (order == 2) continue;
                for (std::size_t c = 0; c < b.ncells(); ++c)
                    for (std::size_t q = 0; q < b.nqp(); ++q) {
                        size += w(c, q);
                        if (name == "annulus_p2") continue;
                        near(b.coefficient("c")(c, q, 0), 1 + 2 * b.qp_coords()(c, q, 0), 1e-13);
                        if (m.dim() == m.gdim()) near(b.grad_coefficient("c")(c, q, 0, 0), 2.0, 1e-12);
                    }
            }
        }
        const double expected = name == "annulus_p2"   ? 2.356194
                                : name == "shell_quad" ? 1.570796
                                : name == "wire_line"  ? 6.362265
                                                       : 1.0;
        near(size, expected, 2e-2);
    }
}

// One number has no axis of its own in what the kernel sends, and it says which term it
// wants, at which time.
FEM_TEST(a_batch_has_the_shapes_of_the_kernel) {
    using namespace fem::testing;
    fixtures::BatchOptions o;
    o.coefficients["k"] = [](std::array<double, 3>) { return std::vector<double>{2.0}; };
    o.coefficients["f"] = [](std::array<double, 3> x) { return std::vector<double>{x[0], x[1], 1.0}; };
    o.state["a"] = {1.5};
    o.state["m"] = {1, 2, 3, 4, 5, 6};
    const auto plain = fixtures::cell_batch("square_quad", 1, o);
    FEM_CHECK(plain.term() == "rest" && !plain.dt() && !plain.step());
    o.term = "dt";
    o.time = 0.4;
    o.dt = 0.1;
    o.step = 3;
    const auto b = fixtures::cell_batch("square_quad", 1, o);
    FEM_CHECK(b.term() == "dt" && b.time() == 0.4 && b.dt() == 0.1 && b.step() == 3);
    const auto rank = [&](const char* name) { return b.arrays().at(name).shape().size(); };
    FEM_CHECK(rank("coefficients/k/values") == 2 && rank("coefficients/k/grads") == 3);
    FEM_CHECK(rank("coefficients/f/values") == 3 && rank("coefficients/f/grads") == 4);
    FEM_CHECK(rank("qp_state/a") == 2 && rank("qp_state/m") == 3);
    near(b.qp_state("a")(0, 1, 0), 1.5, 0.0);
    near(b.qp_state("m")(0, 1, 5), 6.0, 0.0);
}

FEM_TEST(near_finds_the_worst_entry) {
    using fem::testing::near;
    near({1.0, 2.0}, {1.0, 2.0 + 1e-9}, 1e-8);
    for (const auto& [a, b] : {std::pair<std::vector<double>, std::vector<double>>{{1.0, 2.0}, {1.0, 3.0}},
                               {{1.0}, {1.0, 2.0}}, {{NAN}, {0.0}}}) {
        bool failed = false;
        try {
            near(a, b, 1e-3);
        } catch (const fem::testing::Failure&) {
            failed = true;
        }
        FEM_CHECK(failed);
    }
}

// A shell script stands in for the kernel: it fails when a folder is called bad.
FEM_TEST(conformance_runs_fem_test) {
    const auto dir = std::filesystem::temp_directory_path() / ("fem sdk " + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const auto program = dir / "fem";
    std::ofstream(program) << "#!/bin/sh\necho \"$@\"\ncase \"$3\" in */bad) exit 3;; esac\n";
    std::filesystem::permissions(program, std::filesystem::perms::owner_all);
    ::setenv("FEM", program.c_str(), 1);
    fem::testing::conformance((dir / "good").string(), "strict", true);
    std::string said;
    try {
        fem::testing::conformance((dir / "bad").string());
    } catch (const fem::testing::Failure& e) {
        said = e.what();
    }
    FEM_CHECK(said.find("test --conformance " + (dir / "bad").string() + " --level basic") != std::string::npos);
    std::filesystem::remove_all(dir);
}

FEM_TEST_MAIN
