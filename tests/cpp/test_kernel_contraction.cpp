#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/core/neighbor_list.hpp>
#include <libewald/ewald/summation/real_space.hpp>
#include <libewald/ewald/summation/reciprocal_space.hpp>
#include <libewald/ewald/summation/self_correction.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <numbers>

#include "../common/kernel_value.hpp"
#include "../common/real_space_reference.hpp"
#include "../common/reciprocal_reference.hpp"

namespace
{
libewald::PeriodicCell<> cubic_cell(double side_length)
{
    libewald::PeriodicCell<>::matrix_type lattice;
    lattice(0, 0) = side_length;
    lattice(1, 1) = side_length;
    lattice(2, 2) = side_length;
    return libewald::PeriodicCell<>(lattice);
}

// A custom linear law owns its scaling in the direct pair method and maps.
struct ScaledCoulombKernel
{
    using coordinate_type = libewald::CoulombPotentialKernel<>::coordinate_type;
    using source_type     = libewald::CoulombPotentialKernel<>::source_type;
    using result_type     = libewald::CoulombPotentialKernel<>::result_type;
    LIBEWALD_HOST_DEVICE constexpr bool zero_mode_is_uniform() const noexcept { return true; }

    constexpr auto source_shape() const noexcept { return source_type::extents; }
    constexpr auto result_shape() const noexcept { return result_type::extents; }

    using zero_mode_context_type = libewald::CoulombPotentialKernel<>::zero_mode_context_type;

    explicit ScaledCoulombKernel(double alpha) noexcept : base(alpha) {}

    template <class Source>
    result_type evaluate_real_space(const coordinate_type& r, const Source& source) const
    {
        auto result = base.evaluate_real_space(r, source);
        result() *= 2;
        return result;
    }
    auto prepare_reciprocal_space(const coordinate_type& k) const
    {
        auto result = base.prepare_reciprocal_space(k);
        result.real() *= 2;
        return result;
    }

    auto prepare_self() const noexcept
    {
        auto result = base.prepare_self();
        result.coefficients() *= 2;
        return result;
    }

    void zero_mode(const zero_mode_context_type&                  context,
                   const coordinate_type&                         position,
                   libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, kernel_test::zero_mode(base, context));
    }

   private:
    libewald::CoulombPotentialKernel<> base;
};

}  // namespace

static_assert(libewald::EwaldKernel<ScaledCoulombKernel>);
static_assert(libewald::summation::RealSpaceSummationKernel<ScaledCoulombKernel>);
static_assert(libewald::summation::ReciprocalSpaceSummationKernel<ScaledCoulombKernel>);
static_assert(libewald::summation::SelfCorrectionKernel<ScaledCoulombKernel>);

TEST_CASE("Ewald sums use direct pair evaluation", "[kernel][contraction]")
{
    const auto                       cell = cubic_cell(10.0);
    const ScaledCoulombKernel        kernel(0.7);
    libewald::TensorField<double, 3> positions(2);
    positions(1, 0) = 1.0;
    libewald::TensorField<double> sources(2);
    sources(0) = 2.0;
    sources(1) = -3.0;

    const auto result = test_support::real_space_reference(
        cell, kernel, positions, sources, 1.1, libewald::AllPairsNeighborList(positions.size()));
    const auto screened_inverse_distance = std::erfc(0.7);
    REQUIRE(result(0) == Catch::Approx(-6.0 * screened_inverse_distance));
    REQUIRE(result(1) == Catch::Approx(4.0 * screened_inverse_distance));
}

TEST_CASE("Prepared maps own reciprocal and self application", "[kernel][contraction]")
{
    const auto                               cell = cubic_cell(2.0 * std::numbers::pi);
    const libewald::CoulombPotentialKernel<> reference_kernel(0.7);
    const ScaledCoulombKernel                custom_kernel(0.7);
    libewald::TensorField<double, 3>         positions(2);
    positions(1, 0) = 0.5 * std::numbers::pi;
    libewald::TensorField<double> sources(2);
    sources(0) = 1.0;
    sources(1) = 2.0;

    const auto reference_reciprocal =
        test_support::reciprocal_reference(cell, reference_kernel, positions, sources, 1.01);
    const auto custom_reciprocal =
        test_support::reciprocal_reference(cell, custom_kernel, positions, sources, 1.01);
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        REQUIRE(custom_reciprocal(particle) == Catch::Approx(2.0 * reference_reciprocal(particle)));
    }

    libewald::TensorField<double> reference_self(sources.size());
    libewald::TensorField<double> custom_self(sources.size());
    libewald::self_correction_into(
        reference_kernel, sources, reference_self.view(), libewald::SerialExecutor{});
    libewald::self_correction_into(
        custom_kernel, sources, custom_self.view(), libewald::SerialExecutor{});
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        REQUIRE(custom_self(particle) == Catch::Approx(2.0 * reference_self(particle)));
    }
}
