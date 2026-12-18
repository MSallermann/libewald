#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <stdexcept>
#include <vector>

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

TEST_CASE("Native real FFTW transforms use half spectra and padded real rows", "[fft][real_fft]")
{
    const auto check = []<class Real>()
    {
        using namespace libewald;
        const OpenMPExecutor    e(2);
        const FftwBackend<Real> complex(2), real(2, FftTransform::real);
        for (const GridShape shape : {GridShape{5, 6, 7}, GridShape{6, 5, 8}, GridShape{1, 2, 1}})
        {
            constexpr std::size_t batch   = 3;
            const auto            points  = shape.point_count();
            const auto            half    = spectral_grid(shape, FftTransform::real);
            auto                  forward = real.make_plan(shape, batch, FftDirection::forward, e);
            auto backward                 = real.make_plan(shape, batch, FftDirection::backward, e);
            REQUIRE(forward.required_buffer_size() == batch * half.point_count());
            REQUIRE(forward.workspace_size() == 0);
            REQUIRE(backward.workspace_size() == 0);
            auto              reference = complex.make_buffer(batch * points, e);
            auto              actual    = real.make_buffer(forward.required_buffer_size(), e);
            SpatialView<Real> spatial(actual.view().data(), shape, batch, FftTransform::real);
            const auto        cf = complex.make_plan(shape, batch, FftDirection::forward, e);
            const auto        cb = complex.make_plan(shape, batch, FftDirection::backward, e);
            const double      tolerance = std::same_as<Real, float> ? 2e-3 : 1e-10;
            // All frequencies, including even-grid Nyquist planes, are exercised.
            for (std::size_t i = 0; i < batch * points; ++i)
                reference.real(i) = spatial.real(i) = Real(std::sin(double(i) * .17));
            cf.execute(reference, {}, e);
            forward.execute(actual, {}, e);
            for (std::size_t i = 0; i < actual.size(); ++i)
            {
                const auto full = (i / half.z) * shape.z + i % half.z;
                REQUIRE(actual.real(i) == Catch::Approx(reference.real(full)).margin(tolerance));
                REQUIRE(actual.imaginary(i) ==
                        Catch::Approx(reference.imaginary(full)).margin(tolerance));
            }
            cb.execute(reference, {}, e);
            auto moved = std::move(backward);
            moved.execute(actual, {}, e);
            for (std::size_t i = 0; i < batch * points; ++i)
                REQUIRE(spatial.real(i) == Catch::Approx(reference.real(i)).margin(tolerance));
            auto wrong = real.make_buffer(forward.required_buffer_size() + 1, e);
            REQUIRE_THROWS_AS(forward.execute(wrong, {}, e), std::invalid_argument);
        }
    };
    check.template operator()<float>();
    check.template operator()<double>();
}
