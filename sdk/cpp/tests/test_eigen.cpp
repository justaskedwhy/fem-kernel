// The Eigen adapter: what is a view and what is a copy.
#include <Eigen/SparseLU>

#include <fem/eigen.hpp>
#include <fem/testing.hpp>

namespace {
fem::CsrMatrix matrix() {
    // 4 1 0 / 0 3 0 / 2 0 5
    return fem::CsrMatrix::build(3, 3, std::vector<std::int64_t>{0, 2, 3, 5}, std::vector<std::int32_t>{0, 1, 1, 0, 2},
                                 fem::Array({4.0, 1.0, 3.0, 2.0, 5.0}, "N/m"));
}
}  // namespace

FEM_TEST(matrices_are_views) {
    const auto a = matrix();
    const auto m = fem::eigen::map(a);
    FEM_CHECK(m.valuePtr() == a.data().data() && m.innerIndexPtr() == a.indices().data());
    FEM_CHECK(m.coeff(2, 0) == 2.0 && m.coeff(1, 0) == 0.0);
    const Eigen::VectorXd y = m * Eigen::VectorXd::Ones(3);
    FEM_CHECK(y == Eigen::Vector3d(5, 3, 7));
}

FEM_TEST(a_matrix_there_and_back) {
    const auto a = matrix();
    const auto b = fem::eigen::to_csr(fem::eigen::to_sparse(a), "N/m");
    b.check();
    FEM_CHECK(std::ranges::equal(a.indptr(), b.indptr()) && std::ranges::equal(a.indices(), b.indices()));
    fem::testing::near(b.at("data"), a.data(), 0.0);
    FEM_CHECK(b.at("data").unit() == "N/m");
}

FEM_TEST(solves) {
    Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(fem::eigen::to_sparse(matrix()));
    const fem::Vector b(std::vector<double>{5.0, 3.0, 7.0}, "N");
    const Eigen::VectorXd x = lu.solve(fem::eigen::map(b));
    fem::testing::near(fem::eigen::to_vector(x).at("values"), std::vector<double>{1, 1, 1}, 1e-14);
}

FEM_TEST(vectors_and_blocks_write_through) {
    std::vector<double> v(12);
    fem::eigen::map(std::span<double>(v)).setLinSpaced(0, 11);
    const fem::view<double, 3> blocks(v.data(), std::array<std::size_t, 3>{2, 2, 3});
    auto second = fem::eigen::map(blocks, 1);
    FEM_CHECK(second.rows() == 2 && second.cols() == 3 && second(1, 0) == 9.0);
    second(1, 0) = -1.0;
    FEM_CHECK(v[9] == -1.0);
}

FEM_TEST_MAIN
