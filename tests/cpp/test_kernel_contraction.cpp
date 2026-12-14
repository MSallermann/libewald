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
#include "../common/prepared_kernel.hpp"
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

/**
 * @brief Example kernel with a custom operator application.
 *
 * The analytical operators remain ordinary scalar tensors, but the kernel
 * deliberately scales their application so the test can distinguish the
 * customization from the generic tensor fallback.
 */
struct ScaledCoulombKernel
{
    using coordinate_type = libewald::CoulombPotentialKernel<>::coordinate_type;
    using source_type     = libewald::CoulombPotentialKernel<>::source_type;
    using result_type     = libewald::CoulombPotentialKernel<>::result_type;
    LIBEWALD_HOST_DEVICE constexpr bool zero_mode_is_uniform() const noexcept { return true; }

    constexpr auto source_shape() const noexcept { return source_type::extents; }
    constexpr auto result_shape() const noexcept { return result_type::extents; }

    using real_space_operator_type = libewald::CoulombPotentialKernel<>::real_space_operator_type;
    using reciprocal_space_operator_type =
        libewald::CoulombPotentialKernel<>::reciprocal_space_operator_type;
    using self_operator_type     = libewald::CoulombPotentialKernel<>::self_operator_type;
    using zero_mode_context_type = libewald::CoulombPotentialKernel<>::zero_mode_context_type;

    explicit ScaledCoulombKernel(double alpha) noexcept : base(alpha) {}

    template <class Source>
    LIBEWALD_HOST_DEVICE result_type evaluate_real_space(const coordinate_type& r,
                                                         const Source&          source) const
    {
        real_space_operator_type op;
        real_space(r, libewald::detail::kernel_output(op));
        return libewald::detail::contract_with_kernel(*this, op, source);
    }
    LIBEWALD_HOST_DEVICE auto prepare_reciprocal_space(const coordinate_type& k) const
    {
        return kernel_test::prepare_operator_reference(*this, k);
    }
    void real_space(
        const coordinate_type&                                      displacement,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, kernel_test::real_space(base, displacement));
    }

    void reciprocal_space(
        const coordinate_type&                                            wavevector,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output,
                                              kernel_test::reciprocal_space(base, wavevector));
    }

    void self(libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, kernel_test::self(base));
    }

    void zero_mode(const zero_mode_context_type&                  context,
                   const coordinate_type&                         position,
                   libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, kernel_test::zero_mode(base, context));
    }

    template <class Operator, class Source>
    [[nodiscard]] result_type contract(const Operator& operator_value,
                                       const Source&   source) const noexcept
    {
        result_type result;
        result() = 2.0 * operator_value() * source();
        return result;
    }

   private:
    libewald::CoulombPotentialKernel<> base;
};

}  // namespace

static_assert(libewald::EwaldKernel<ScaledCoulombKernel>);
static_assert(libewald::detail::RealSpaceSummationKernel<ScaledCoulombKernel>);
static_assert(libewald::detail::ReciprocalSpaceSummationKernel<ScaledCoulombKernel>);
static_assert(libewald::detail::SelfCorrectionKernel<ScaledCoulombKernel>);

TEST_CASE("Ewald sums use a kernel's custom operator contraction", "[kernel][contraction]")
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

TEST_CASE("Custom contractions cover reciprocal and self operators", "[kernel][contraction]")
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
