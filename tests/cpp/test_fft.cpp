#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <stdexcept>

TEST_CASE("Batched FFTW transforms use component-major grids", "[fft]")
{
    constexpr libewald::GridShape  shape{.x = 2, .y = 2, .z = 2};
    constexpr std::size_t          batch_size  = 2;
    const std::size_t              point_count = shape.point_count();
    const libewald::SerialExecutor executor;
    const libewald::FftwBackend<>  backend(2);
    auto                           values = backend.make_buffer(batch_size * point_count, executor);
    values.real(0)                        = 1.25;
    values.real(point_count)              = -2.5;

    const auto forward =
        backend.make_plan(shape, batch_size, libewald::FftDirection::forward, executor);
    const auto backward =
        backend.make_plan(shape, batch_size, libewald::FftDirection::backward, executor);
    forward.execute(values, {}, executor);

    for (std::size_t point = 0; point < point_count; ++point)
    {
        REQUIRE(values.real(point) == Catch::Approx(1.25));
        REQUIRE(values.imaginary(point) == Catch::Approx(0.0).margin(1.0e-14));
        REQUIRE(values.real(point_count + point) == Catch::Approx(-2.5));
        REQUIRE(values.imaginary(point_count + point) == Catch::Approx(0.0).margin(1.0e-14));
    }

    backward.execute(values, {}, executor);
    REQUIRE(values.real(0) == Catch::Approx(1.25 * static_cast<double>(point_count)));
    REQUIRE(values.real(point_count) == Catch::Approx(-2.5 * static_cast<double>(point_count)));
    for (std::size_t point = 1; point < point_count; ++point)
    {
        REQUIRE(values.real(point) == Catch::Approx(0.0).margin(1.0e-13));
        REQUIRE(values.real(point_count + point) == Catch::Approx(0.0).margin(1.0e-13));
    }
}

TEST_CASE("FFT plans validate grid and buffer sizes", "[fft]")
{
    REQUIRE_THROWS_AS((libewald::GridShape{.x = 0, .y = 2, .z = 2}.point_count()),
                      std::invalid_argument);

    const libewald::SerialExecutor executor;
    const libewald::FftwBackend<>  backend;
    const auto                     plan =
        backend.make_plan({.x = 3, .y = 3, .z = 3}, 1, libewald::FftDirection::forward, executor);
    auto wrong_size = backend.make_buffer(26, executor);
    REQUIRE_THROWS_AS(plan.execute(wrong_size, {}, executor), std::invalid_argument);
}
