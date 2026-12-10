#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/ewald/convergence/field.hpp>

namespace
{
struct Settings
{
    double scale;
};

libewald::TensorField<double, 3> synthetic_field(const Settings& settings)
{
    libewald::TensorField<double, 3> result(2);
    result(0, 0) = settings.scale;
    result(0, 1) = 2.0 * settings.scale;
    result(0, 2) = -settings.scale;
    result(1, 0) = 3.0 * settings.scale;
    result(1, 1) = -settings.scale;
    result(1, 2) = 0.5 * settings.scale;
    return result;
}
}  // namespace

TEST_CASE("Field convergence estimates a geometric fine-level tail", "[field_convergence]")
{
    const std::array<Settings, 3> settings{{
        {.scale = 1.0},
        {.scale = 1.25},
        {.scale = 1.3125},
    }};

    const auto estimate = libewald::estimate_field_convergence(settings, synthetic_field);

    REQUIRE(estimate.coarse_to_medium ==
            Catch::Approx(0.25 * std::sqrt(1.0 + 4.0 + 1.0 + 9.0 + 1.0 + 0.25) / std::sqrt(6.0)));
    REQUIRE(estimate.ratio == Catch::Approx(0.25));
    REQUIRE(estimate.fine_error == Catch::Approx(estimate.medium_to_fine * 0.25 / 0.75));
    REQUIRE(estimate.converged());
}

TEST_CASE("Field convergence supports maximum component differences", "[field_convergence]")
{
    const std::array<Settings, 3> settings{{
        {.scale = 1.0},
        {.scale = 1.1},
        {.scale = 1.11},
    }};

    const auto estimate = libewald::estimate_field_convergence(
        settings, synthetic_field, libewald::FieldMaximumDifference{});

    REQUIRE(estimate.coarse_to_medium == Catch::Approx(0.3));
    REQUIRE(estimate.medium_to_fine == Catch::Approx(0.03));
    REQUIRE(estimate.ratio == Catch::Approx(0.1));
    REQUIRE(estimate.fine_error == Catch::Approx(0.03 * 0.1 / 0.9));
}

TEST_CASE("Field convergence reports an unconverged sequence", "[field_convergence]")
{
    const std::array<Settings, 3> settings{{
        {.scale = 1.0},
        {.scale = 1.1},
        {.scale = 1.25},
    }};

    const auto estimate = libewald::estimate_field_convergence(settings, synthetic_field);

    REQUIRE(estimate.ratio > 1.0);
    REQUIRE_FALSE(estimate.converged());
    REQUIRE(std::isinf(estimate.fine_error));
}
