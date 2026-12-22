#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <complex>
#include <libewald/ewald/mesh/differential.hpp>
#include <libewald/ewald/mesh/dynamic_interpolation.hpp>
#include <limits>
#include <type_traits>
#include <vector>

namespace
{
using Orders = std::array<std::size_t, 3>;
using Map    = libewald::DifferentialMap<double, 2, 3, 3, 8>;

template <class Real = double>
libewald::PeriodicCell<Real> test_cell(bool skew = false)
{
    libewald::Tensor<Real, 3, 3> lattice;
    for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = Real{1};
    if (skew)
    {
        lattice(0, 0) = Real(1.7);
        lattice(1, 1) = Real(2.1);
        lattice(2, 2) = Real(1.3);
        lattice(0, 1) = Real(0.4);
        lattice(1, 0) = Real(-0.2);
        lattice(0, 2) = Real(-0.3);
        lattice(2, 0) = Real(0.1);
        lattice(1, 2) = Real(0.25);
        lattice(2, 1) = Real(-0.15);
    }
    return libewald::PeriodicCell<Real>(lattice);
}

template <class Real = double>
libewald::Tensor<Real, 3> fractional_position()
{
    libewald::Tensor<Real, 3> position;
    position(0) = Real(0.173);
    position(1) = Real(0.387);
    position(2) = Real(0.619);
    return position;
}

template <class Prepared, class Policy>
std::vector<double> evaluated_weights(
    const Prepared&                    prepared,
    const Policy&                      policy,
    const libewald::PeriodicCell<>&    cell,
    libewald::GridShape                grid,
    const libewald::Tensor<double, 3>& position,
    libewald::DifferentialSide         side = libewald::DifferentialSide::target)
{
    const auto stencil =
        libewald::derivative_stencil<Prepared::max_order>(policy, cell, grid, position);
    const auto          points = grid.point_count();
    std::vector<double> weights(points * Prepared::input_components * Prepared::output_components);
    prepared.for_each_weight(
        side,
        stencil,
        grid,
        [&](std::size_t point, std::size_t input, std::size_t output, double weight)
        { weights[(output * Prepared::input_components + input) * points + point] += weight; });
    return weights;
}

// Independent truncated-power definition of a cardinal spline, evaluated in
// long double to reduce cancellation. Tests use positions strictly inside a piece.
long double reference_derivative(std::size_t order,
                                 std::size_t derivative,
                                 std::size_t point,
                                 long double offset)
{
    if (derivative >= order) return 0;
    const auto        exponent = order - 1 - derivative;
    const long double t        = offset + static_cast<long double>(order - 1 - point);
    long double       sum = 0, binomial = 1;
    for (std::size_t k = 0; k <= order; ++k)
    {
        const long double distance = t - static_cast<long double>(k);
        if (distance > 0)
        {
            long double power = 1;
            for (std::size_t d = 0; d < exponent; ++d) power *= distance;
            sum += (k % 2 == 0 ? binomial : -binomial) * power;
        }
        if (k < order) binomial *= static_cast<long double>(order - k) / (k + 1);
    }
    for (std::size_t d = 2; d <= exponent; ++d) sum /= static_cast<long double>(d);
    return sum;
}
}  // namespace

static_assert(std::is_aggregate_v<Map>);
static_assert(std::is_trivially_copyable_v<Map>);
static_assert(std::is_trivially_copyable_v<Map::term_type>);
static_assert(std::same_as<Map::Term, Map::term_type>);
static_assert(Map::input_components == 2 && Map::output_components == 3);
static_assert(Map::max_order == 3 && Map::max_terms == 8);
static_assert(std::is_trivially_copyable_v<libewald::DerivativeStencil<8, 6>>);

TEST_CASE("Differential descriptors validate terms and continuous spline orders",
          "[mesh_differential]")
{
    Map map;
    map.add(1, 2, {1, 1, 1}, -2.5);
    REQUIRE(map.term_count == 1);
    REQUIRE(map.terms[0].input == 1);
    REQUIRE(map.terms[0].output == 2);
    REQUIRE(map.terms[0].orders == Orders{1, 1, 1});
    REQUIRE(map.terms[0].coefficient == -2.5);
    REQUIRE_NOTHROW(map.validate());
    REQUIRE_THROWS_AS(map.add(2, 0, {}, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(map.add(0, 3, {}, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(map.add(0, 0, {2, 2, 0}, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(map.add(0, 0, {std::numeric_limits<std::size_t>::max(), 1, 0}, 1),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(map.add(0, 0, {}, std::numeric_limits<double>::infinity()),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(map.add(0, 0, {}, std::numeric_limits<double>::quiet_NaN()),
                      std::invalid_argument);
    REQUIRE(map.term_count == 1);
    REQUIRE_THROWS_AS(map.validate_spline_order(4), std::invalid_argument);
    REQUIRE_NOTHROW(map.validate_spline_order(5));
    while (map.term_count < Map::max_terms) map.add(0, 0, {}, 1);
    REQUIRE_THROWS_AS(map.add(0, 0, {}, 1), std::length_error);
    ++map.term_count;
    REQUIRE_THROWS_AS(map.validate(), std::length_error);
    map.term_count      = 1;
    map.terms[0].output = 3;
    REQUIRE_THROWS_AS(map.validate(), std::invalid_argument);

    libewald::DifferentialMap<float, 1, 1, 0, 0> empty;
    REQUIRE_NOTHROW(empty.validate());
    REQUIRE_THROWS_AS(empty.add(0, 0, {}, 1), std::length_error);
    REQUIRE_THROWS_AS(empty.validate_spline_order(1), std::invalid_argument);
    REQUIRE_NOTHROW(empty.validate_spline_order(2));

    const auto decomposition = libewald::MeshDecomposition{Map{}, 42, empty};
    static_assert(std::same_as<decltype(decomposition.core), int>);
    static_assert(std::is_trivially_copyable_v<decltype(decomposition)>);
    REQUIRE(decomposition.core == 42);
    REQUIRE(decomposition.source.term_count == 0);
    REQUIRE(decomposition.result.term_count == 0);
}

TEMPLATE_TEST_CASE("Derivative stencils preserve existing weights and periodic indices",
                   "[mesh_differential]",
                   float,
                   double)
{
    using Real                     = TestType;
    const auto                cell = test_cell<Real>(true);
    const libewald::GridShape grid{2, 3, 5};  // Repeated indices for higher orders.
    auto                      fractional = fractional_position<Real>();
    fractional(0) -= Real{2};
    fractional(2) += Real{3};
    const auto position = cell.fractional_to_cartesian(fractional);
    const libewald::DynamicBSplineInterpolation<Real> dynamic(GENERATE(1, 2, 3, 4, 5, 6, 7, 8));
    dynamic.visit(
        [&](auto fixed)
        {
            const auto stencil  = libewald::derivative_stencil<8>(fixed, cell, grid, position);
            const auto ordinary = fixed.stencil(cell, grid, position);
            REQUIRE(stencil.indices == ordinary.indices);
            const double tolerance = std::same_as<Real, float> ? 2.e-4 : 2.e-12;
            for (std::size_t a = 0; a < 3; ++a)
            {
                REQUIRE(stencil.weights[a][0] == ordinary.weights[a]);
                for (std::size_t d = 0; d <= 8; ++d)
                {
                    double sum = 0;
                    for (std::size_t p = 0; p < fixed.order; ++p)
                    {
                        sum += stencil.weights[a][d][p];
                        if (d >= fixed.order) REQUIRE(stencil.weights[a][d][p] == Real{0});
                    }
                    REQUIRE(sum == Catch::Approx(d == 0 ? 1 : 0).epsilon(0).margin(tolerance));
                }
            }
            for (std::size_t x = 0; x < fixed.order; ++x)
                for (std::size_t y = 0; y < fixed.order; ++y)
                    for (std::size_t z = 0; z < fixed.order; ++z)
                        REQUIRE(stencil.weight({1, 2, 0}, x, y, z) == stencil.weights[0][1][x] *
                                                                          stencil.weights[1][2][y] *
                                                                          stencil.weights[2][0][z]);
        });
}

TEMPLATE_TEST_CASE("All supported spline derivatives match the cardinal polynomial",
                   "[mesh_differential]",
                   float,
                   double)
{
    using Real                                             = TestType;
    const auto                                        cell = test_cell<Real>();
    const libewald::GridShape                         grid{1, 1, 1};
    const auto                                        position = fractional_position<Real>();
    const libewald::DynamicBSplineInterpolation<Real> dynamic(GENERATE(1, 2, 3, 4, 5, 6, 7, 8));
    dynamic.visit(
        [&](auto fixed)
        {
            const auto stencil = libewald::derivative_stencil<8>(fixed, cell, grid, position);
            for (std::size_t a = 0; a < 3; ++a)
            {
                Real offset = position(a);
                if constexpr (fixed.order % 2 == 1) offset += Real{0.5};
                offset -= std::floor(offset);
                for (std::size_t d = 0; d <= 8; ++d)
                    for (std::size_t p = 0; p < fixed.order; ++p)
                    {
                        const double expected =
                            static_cast<double>(reference_derivative(fixed.order, d, p, offset));
                        INFO("order=" << fixed.order << " derivative=" << d << " point=" << p);
                        REQUIRE(stencil.weights[a][d][p] ==
                                Catch::Approx(expected).epsilon(0).margin(
                                    std::same_as<Real, float> ? 5.e-5 : 2.e-12));
                    }
            }
        });
}

TEST_CASE("Fractional preparation expands skew derivatives and compacts matching terms",
          "[mesh_differential]")
{
    const auto                cell = test_cell(true);
    const libewald::GridShape grid{7, 9, 11};
    const std::size_t         extents[]{grid.x, grid.y, grid.z};
    Map                       map;
    map.add(0, 2, {2, 0, 0}, 1);
    map.add(0, 2, {2, 0, 0}, 2);
    map.add(1, 1, {0, 1, 0}, 4);
    map.add(1, 1, {0, 1, 0}, -4);
    map.add(0, 0, {}, 0);
    const auto prepared = libewald::prepare_fractional(map, cell, grid);
    static_assert(std::is_trivially_copyable_v<decltype(prepared)>);
    static_assert(decltype(prepared)::max_terms == Map::max_terms * 10);
    static_assert(decltype(prepared)::input_components == Map::input_components);
    static_assert(decltype(prepared)::output_components == Map::output_components);
    static_assert(decltype(prepared)::max_order == Map::max_order);
    REQUIRE(prepared.term_count == 6);
    for (std::size_t t = 0; t < prepared.term_count; ++t)
    {
        const auto& term = prepared.terms[t];
        REQUIRE(term.input == 0);
        REQUIRE(term.output == 2);
        double expected = 3;
        bool   mixed    = true;
        for (std::size_t a = 0; a < 3; ++a)
        {
            if (term.orders[a] == 2) mixed = false;
            for (std::size_t d = 0; d < term.orders[a]; ++d)
                expected *= extents[a] * cell.inverse_lattice()(a, 0);
        }
        if (mixed) expected *= 2;
        REQUIRE(term.coefficient == Catch::Approx(expected).epsilon(2.e-14));
        for (std::size_t u = t + 1; u < prepared.term_count; ++u)
            REQUIRE(term.orders != prepared.terms[u].orders);
    }
    REQUIRE_THROWS_AS(libewald::prepare_fractional(map, cell, {0, 9, 11}), std::invalid_argument);
    Map overflow;
    overflow.add(0, 0, {1, 0, 0}, std::numeric_limits<double>::max());
    REQUIRE_THROWS_AS(libewald::prepare_fractional(overflow, cell, grid), std::overflow_error);
    Map addition_overflow;
    addition_overflow.add(0, 0, {}, std::numeric_limits<double>::max());
    addition_overflow.add(0, 0, {}, std::numeric_limits<double>::max());
    REQUIRE_THROWS_AS(libewald::prepare_fractional(addition_overflow, cell, grid),
                      std::overflow_error);
    const libewald::DifferentialMap<double, 1, 1, 0, 0> empty;
    REQUIRE(libewald::prepare_fractional(empty, cell, grid).term_count == 0);
}

TEST_CASE("Cartesian mixed derivatives match finite differences in a skew cell",
          "[mesh_differential]")
{
    const auto                cell = test_cell(true);
    const libewald::GridShape grid{3, 5, 7};
    const auto                position = cell.fractional_to_cartesian(fractional_position());
    const libewald::DynamicBSplineInterpolation<> dynamic(GENERATE(1, 2, 3, 4, 5, 6, 7, 8));
    const Orders                                  orders = GENERATE(Orders{1, 0, 0},
                                                                    Orders{0, 1, 0},
                                                                    Orders{0, 0, 1},
                                                                    Orders{2, 0, 0},
                                                                    Orders{1, 1, 0},
                                                                    Orders{0, 1, 1},
                                                                    Orders{2, 1, 0},
                                                                    Orders{1, 1, 1});
    std::size_t                                   axis   = 0;
    while (orders[axis] == 0) ++axis;
    auto lower = orders;
    --lower[axis];
    Map map, lower_map;
    map.add(1, 2, orders, -1.7);
    lower_map.add(1, 2, lower, -1.7);
    const auto       prepared       = libewald::prepare_fractional(map, cell, grid);
    const auto       lower_prepared = libewald::prepare_fractional(lower_map, cell, grid);
    constexpr double h              = 2.e-6;
    auto             plus = position, minus = position;
    plus(axis) += h;
    minus(axis) -= h;
    dynamic.visit(
        [&](auto fixed)
        {
            const auto actual   = evaluated_weights(prepared, fixed, cell, grid, position);
            const auto positive = evaluated_weights(lower_prepared, fixed, cell, grid, plus);
            const auto negative = evaluated_weights(lower_prepared, fixed, cell, grid, minus);
            for (std::size_t p = 0; p < actual.size(); ++p)
                REQUIRE(actual[p] == Catch::Approx((positive[p] - negative[p]) / (2 * h))
                                         .epsilon(2.e-7)
                                         .margin(2.e-7));
        });
}

TEST_CASE("Source parity is applied once and component weight maps add", "[mesh_differential]")
{
    const auto                cell = test_cell(true);
    const libewald::GridShape grid{3, 5, 7};
    const auto                position = cell.fractional_to_cartesian(fractional_position());
    const libewald::BSplineMeshInterpolation<6> policy;
    Map                                         map;
    map.add(0, 0, {}, 2);
    map.add(1, 0, {1, 0, 0}, -0.5);
    map.add(0, 1, {1, 1, 0}, 0.3);
    map.add(1, 2, {1, 1, 1}, 0.7);
    const auto prepared = libewald::prepare_fractional(map, cell, grid);
    const auto source   = evaluated_weights(
        prepared, policy, cell, grid, position, libewald::DifferentialSide::source);
    const auto target = evaluated_weights(prepared, policy, cell, grid, position);
    const auto points = grid.point_count();
    for (std::size_t t = 0; t < map.term_count; ++t)
    {
        const auto&  term = map.terms[t];
        const double sign = (term.orders[0] + term.orders[1] + term.orders[2]) % 2 == 0 ? 1 : -1;
        for (std::size_t p = 0; p < points; ++p)
        {
            const auto offset = (term.output * Map::input_components + term.input) * points + p;
            REQUIRE(source[offset] ==
                    Catch::Approx(sign * target[offset]).epsilon(0).margin(1.e-13));
        }
    }
    // Independent pointer/count evaluation matches the callback path used by
    // host code, including repeated periodic point indices and mixed orders.
    const auto stencil = libewald::derivative_stencil<Map::max_order>(policy, cell, grid, position);
    const auto*         terms = prepared.terms.data();
    std::vector<double> reference(source.size());
    for (std::size_t t = 0; t < prepared.term_count; ++t)
        for (std::size_t x = 0; x < policy.order; ++x)
            for (std::size_t y = 0; y < policy.order; ++y)
                for (std::size_t z = 0; z < policy.order; ++z)
                {
                    const auto& term = terms[t];
                    const auto  point =
                        (stencil.indices[0][x] * grid.y + stencil.indices[1][y]) * grid.z +
                        stencil.indices[2][z];
                    const double sign =
                        (term.orders[0] + term.orders[1] + term.orders[2]) % 2 ? -1 : 1;
                    reference[(term.output * Map::input_components + term.input) * points +
                              point] += sign * term.coefficient *
                                        stencil.weights[0][term.orders[0]][x] *
                                        stencil.weights[1][term.orders[1]][y] *
                                        stencil.weights[2][term.orders[2]][z];
                }
    for (std::size_t p = 0; p < source.size(); ++p)
        REQUIRE(source[p] == Catch::Approx(reference[p]).epsilon(1.e-13).margin(2.e-13));
}

TEST_CASE("Derivative stencils respect knots and periodic translation", "[mesh_differential]")
{
    const auto                                    cell = test_cell();
    const libewald::GridShape                     grid{4, 8, 2};
    const libewald::DynamicBSplineInterpolation<> dynamic(GENERATE(1, 2, 3, 4, 5, 6, 7, 8));
    dynamic.visit(
        [&](auto fixed)
        {
            libewald::Tensor<double, 3> position;
            // The odd-order half shift puts these positions exactly on knots.
            if constexpr (fixed.order % 2 == 1)
            {
                position(0) = 0.125;
                position(1) = 0.0625;
                position(2) = 0.25;
            }
            const auto stencil  = libewald::derivative_stencil<3>(fixed, cell, grid, position);
            const auto ordinary = fixed.stencil(cell, grid, position);
            REQUIRE(stencil.indices == ordinary.indices);
            for (std::size_t a = 0; a < 3; ++a)
                REQUIRE(stencil.weights[a][0] == ordinary.weights[a]);
            auto translated = position;
            translated(0) -= 2;
            translated(1) += 3;
            translated(2) -= 1;
            const auto periodic = libewald::derivative_stencil<3>(fixed, cell, grid, translated);
            REQUIRE(periodic.indices == stencil.indices);
            REQUIRE(periodic.weights == stencil.weights);
            auto right = position;
            for (std::size_t a = 0; a < 3; ++a) right(a) += 1.e-10;
            const auto right_stencil = libewald::derivative_stencil<3>(fixed, cell, grid, right);
            REQUIRE(right_stencil.indices == stencil.indices);
            for (std::size_t a = 0; a < 3; ++a)
                for (std::size_t d = 0; d <= 3; ++d)
                    for (std::size_t p = 0; p < fixed.order; ++p)
                        REQUIRE(right_stencil.weights[a][d][p] ==
                                Catch::Approx(stencil.weights[a][d][p]).epsilon(0).margin(2.e-8));
        });
}

TEMPLATE_TEST_CASE("Spectral maps use the density derivative convention and allow aliasing",
                   "[mesh_differential]",
                   float,
                   double)
{
    using Real = TestType;
    libewald::DifferentialMap<Real, 2, 3, 6, 6> map;
    map.add(0, 0, {}, Real(1.2));
    map.add(1, 0, {1, 0, 0}, Real(-0.3));
    map.add(0, 1, {1, 1, 0}, Real(0.7));
    map.add(1, 2, {1, 1, 1}, Real(-0.2));
    map.add(0, 2, {2, 2, 2}, Real(0.9));
    map.add(0, 0, {}, Real(0.3));
    auto k = fractional_position<Real>();
    k(0)   = Real(-0.7);
    std::array<Real, 3>               real{Real(0.2), Real(0.4), Real(99)};
    std::array<Real, 3>               imag{Real(-0.1), Real(0.6), Real(99)};
    std::array<std::complex<Real>, 3> expected{};
    for (std::size_t t = 0; t < map.term_count; ++t)
    {
        const auto& term = map.terms[t];
        auto value = term.coefficient * std::complex<Real>(real[term.input], imag[term.input]);
        for (std::size_t a = 0; a < 3; ++a)
            value *= std::pow(std::complex<Real>(0, k(a)), static_cast<int>(term.orders[a]));
        expected[term.output] += value;
    }
    map.apply_spectral(k, real.data(), imag.data(), real.data(), imag.data());
    const double tolerance = std::same_as<Real, float> ? 2.e-6 : 1.e-14;
    for (std::size_t c = 0; c < real.size(); ++c)
    {
        REQUIRE(real[c] == Catch::Approx(expected[c].real()).epsilon(0).margin(tolerance));
        REQUIRE(imag[c] == Catch::Approx(expected[c].imag()).epsilon(0).margin(tolerance));
    }

    // A coordinate change must preserve the symbol, including mixed-order
    // multinomial factors. Grid-coordinate covector is A^T k / N.
    const auto                cell = test_cell<Real>(true);
    const libewald::GridShape grid{7, 9, 11};
    const auto                prepared = libewald::prepare_fractional(map, cell, grid);
    const std::size_t         extents[]{grid.x, grid.y, grid.z};
    libewald::Tensor<Real, 3> grid_k;
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t j = 0; j < 3; ++j)
            grid_k(a) += cell.lattice()(j, a) * k(j) / static_cast<Real>(extents[a]);
    std::array<Real, 3> cartesian_real{}, cartesian_imag{}, fractional_real{}, fractional_imag{};
    map.apply_spectral(k, real.data(), imag.data(), cartesian_real.data(), cartesian_imag.data());
    prepared.apply_spectral(
        grid_k, real.data(), imag.data(), fractional_real.data(), fractional_imag.data());
    for (std::size_t c = 0; c < real.size(); ++c)
    {
        REQUIRE(fractional_real[c] ==
                Catch::Approx(cartesian_real[c]).epsilon(0).margin(tolerance));
        REQUIRE(fractional_imag[c] ==
                Catch::Approx(cartesian_imag[c]).epsilon(0).margin(tolerance));
    }

    k = {};
    map.apply_spectral(k, real.data(), imag.data(), cartesian_real.data(), cartesian_imag.data());
    REQUIRE(cartesian_real[0] == Catch::Approx(Real(1.5) * real[0]));
    REQUIRE(cartesian_real[1] == 0);
    REQUIRE(cartesian_real[2] == 0);
    map.term_count = 0;
    map.apply_spectral(k, real.data(), imag.data(), real.data(), imag.data());
    for (std::size_t c = 0; c < real.size(); ++c)
    {
        REQUIRE(real[c] == 0);
        REQUIRE(imag[c] == 0);
    }
}

TEST_CASE("Mesh interpolation retains mixed-precision position support", "[mesh][operations]")
{
    const auto                  cell = test_cell<float>();
    const libewald::GridShape   grid{5, 7, 9};
    libewald::Tensor<double, 3> wide;
    wide(0) = 0.125;
    wide(1) = 0.375;
    wide(2) = 0.625;
    libewald::Tensor<float, 3> narrow;
    for (std::size_t c = 0; c < 3; ++c) narrow(c) = static_cast<float>(wide(c));
    const libewald::BSplineMeshInterpolation<4, float> spline;
    const auto actual   = spline.stencil(cell, grid, wide.view());
    const auto expected = spline.stencil(cell, grid, narrow);
    REQUIRE(actual.indices == expected.indices);
    REQUIRE(actual.weights == expected.weights);
    const auto derivatives = libewald::derivative_stencil<2>(spline, cell, grid, wide.view());
    const auto expected_derivatives = libewald::derivative_stencil<2>(spline, cell, grid, narrow);
    REQUIRE(derivatives.indices == expected_derivatives.indices);
    REQUIRE(derivatives.weights == expected_derivatives.weights);

    const libewald::TrilinearMeshInterpolation<float> linear;
    std::vector<std::pair<std::size_t, float>>        points, expected_points;
    linear.for_each_point(cell,
                          grid,
                          wide.view(),
                          [&](std::size_t point, float weight)
                          { points.emplace_back(point, weight); });
    linear.for_each_point(cell,
                          grid,
                          narrow,
                          [&](std::size_t point, float weight)
                          { expected_points.emplace_back(point, weight); });
    REQUIRE(points == expected_points);
}
