#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/summation/reciprocal_space.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <numbers>
#include <stdexcept>

#include "../common/kernel_value.hpp"
#include "../common/prepared_kernel.hpp"
#include "../common/reciprocal_reference.hpp"

namespace
{
libewald::PeriodicCell<> reciprocal_unit_cell()
{
    libewald::PeriodicCell<>::matrix_type lattice;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        lattice(axis, axis) = 2.0 * std::numbers::pi;
    }
    return libewald::PeriodicCell<>(lattice);
}

struct ImaginaryDerivativeKernel
{
    using coordinate_type = libewald::Tensor<double, 3>;
    using source_type     = libewald::Tensor<double>;
    using result_type     = libewald::Tensor<double>;
    LIBEWALD_HOST_DEVICE constexpr bool zero_mode_is_uniform() const noexcept { return true; }

    constexpr auto source_shape() const noexcept { return source_type::extents; }
    constexpr auto result_shape() const noexcept { return result_type::extents; }

    using real_space_operator_type = libewald::Tensor<double>;
    using reciprocal_space_operator_type =
        libewald::SplitComplexOperator<libewald::Tensor<double>, false, true>;
    using self_operator_type = libewald::Tensor<double>;

    struct zero_mode_context_type
    {
    };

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
        const coordinate_type&,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, real_space_operator_type{});
    }

    void reciprocal_space(
        const coordinate_type&                                            wavevector,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        reciprocal_space_operator_type result;
        result.imaginary() = wavevector(0);
        libewald::detail::write_kernel_output(output, result);
    }

    void self(libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, self_operator_type{});
    }

    void zero_mode(const zero_mode_context_type&,
                   const coordinate_type&                         position,
                   libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, result_type{});
    }
};

static_assert(libewald::EwaldKernel<ImaginaryDerivativeKernel>);

}  // namespace

TEST_CASE("Reciprocal-space sum accumulates split-real Coulomb structure factors",
          "[reciprocal_space_sum]")
{
    const auto                               cell = reciprocal_unit_cell();
    const libewald::CoulombPotentialKernel<> kernel(0.7);

    libewald::TensorField<double, 3> positions(2);
    positions(1, 0) = 0.5 * std::numbers::pi;
    libewald::TensorField<double> charges(2);
    charges(0) = 1.0;
    charges(1) = 2.0;

    // The cutoff contains the six unit reciprocal vectors. The x pair has a
    // phase difference of pi/2; the other four vectors have zero phase difference.
    const auto result = test_support::reciprocal_reference(cell, kernel, positions, charges, 1.01);
    libewald::CoulombPotentialKernel<>::coordinate_type unit_wavevector;
    unit_wavevector(0)             = 1.0;
    const double reciprocal_kernel = kernel_test::reciprocal_space(kernel, unit_wavevector)();

    REQUIRE(result(0) == Catch::Approx(14.0 * reciprocal_kernel / cell.volume()));
    REQUIRE(result(1) == Catch::Approx(16.0 * reciprocal_kernel / cell.volume()));
}

TEST_CASE("Reciprocal-space sum contracts tensor-valued dipole structure factors",
          "[reciprocal_space_sum]")
{
    const auto                                     cell = reciprocal_unit_cell();
    const libewald::CartesianMultipoleKernel<1, 1> kernel(0.8);

    // Use padded field views and a nonzero position to exercise strided input
    // together with both the sine and cosine structure-factor accumulators.
    double                                     position_storage[4]{0.3, -0.2, 0.4, 0.0};
    libewald::TensorFieldView<const double, 3> positions(position_storage, 1, {4, 1});
    double                                     source_storage[4]{1.0, 2.0, -1.0, 0.0};
    libewald::TensorFieldView<const double, 3> dipoles(source_storage, 1, {4, 1});

    const auto result = test_support::reciprocal_reference(cell, kernel, positions, dipoles, 1.01);
    const double diagonal_sum = 8.0 * std::numbers::pi * std::exp(-1.0 / (4.0 * 0.8 * 0.8));

    for (std::size_t component = 0; component < 3; ++component)
    {
        REQUIRE(result(0, component) ==
                Catch::Approx(diagonal_sum * source_storage[component] / cell.volume()));
    }
}

TEST_CASE("Reciprocal-space sum applies imaginary reciprocal operators", "[reciprocal_space_sum]")
{
    const auto                      cell = reciprocal_unit_cell();
    const ImaginaryDerivativeKernel kernel;

    libewald::TensorField<double, 3> positions(2);
    positions(1, 0) = 0.5 * std::numbers::pi;
    libewald::TensorField<double> sources(2);
    sources(0) = 1.0;
    sources(1) = 2.0;

    const auto result = test_support::reciprocal_reference(cell, kernel, positions, sources, 1.01);

    REQUIRE(result(0) == Catch::Approx(4.0 / cell.volume()));
    REQUIRE(result(1) == Catch::Approx(-2.0 / cell.volume()));
}

TEST_CASE("Split-complex reciprocal operators apply both components", "[reciprocal_space_sum]")
{
    libewald::SplitComplexOperator<libewald::Tensor<double>> tensor_operator;
    tensor_operator.real()      = 2.0;
    tensor_operator.imaginary() = 3.0;
    libewald::Tensor<double> structure_real;
    libewald::Tensor<double> structure_imaginary;
    structure_real()      = 5.0;
    structure_imaginary() = 7.0;
    const ImaginaryDerivativeKernel kernel;

    const auto result = libewald::detail::apply_reciprocal_operator(
        kernel, tensor_operator, structure_real, structure_imaginary);

    REQUIRE(result.real() == -11.0);
    REQUIRE(result.imaginary() == 29.0);
}

TEST_CASE("Reciprocal-space sum validates its input sizes and cutoff", "[reciprocal_space_sum]")
{
    const auto                               cell = reciprocal_unit_cell();
    const libewald::CoulombPotentialKernel<> kernel(0.7);

    libewald::TensorField<double, 3> positions(1);
    libewald::TensorField<double>    charges;
    REQUIRE_THROWS_AS(test_support::reciprocal_reference(cell, kernel, positions, charges, 1.0),
                      std::invalid_argument);

    libewald::TensorField<double, 3> empty_positions;
    REQUIRE_THROWS_AS(
        test_support::reciprocal_reference(cell, kernel, empty_positions, charges, 0.0),
        std::invalid_argument);
}

TEST_CASE("Reciprocal field channels share structure factors", "[reciprocal_space_sum]")
{
    const auto cell      = reciprocal_unit_cell();
    using FieldKernel    = libewald::CartesianMultipoleKernel<0, 1>;
    using GradientKernel = libewald::CartesianMultipoleKernel<0, 2>;
    const FieldKernel                field_kernel(0.7);
    const GradientKernel             gradient_kernel(0.7);
    libewald::TensorField<double, 3> positions(2);
    positions(1, 0) = 0.5 * std::numbers::pi;
    libewald::TensorField<double> charges(2);
    charges(0) = 1.0;
    charges(1) = 2.0;

    std::vector<libewald::FieldKernel<double, libewald::SerialExecutor>> kernels{field_kernel,
                                                                                 gradient_kernel};
    libewald::PreparedPlan                                               plan(
        cell, libewald::EwaldCutoffs<>{1., 1.01}, kernels, libewald::SerialExecutor{});
    auto                                workspace = plan.make_workspace(libewald::SerialExecutor{});
    libewald::TensorField<double, 3>    field(positions.size());
    libewald::TensorField<double, 3, 3> gradient(positions.size());
    std::array                          results{libewald::FieldOutput<double>{field.view(), {}},
                                                libewald::FieldOutput<double>{gradient.view(), {}}};
    plan.evaluate_into(positions.view(),
                       charges.view(),
                       results,
                       workspace,
                       libewald::AllPairsNeighborList(2),
                       libewald::SerialExecutor{},
                       libewald::EwaldStage::reciprocal_space);

    const auto field_reference =
        test_support::reciprocal_reference(cell, field_kernel, positions, charges, 1.01);
    const auto gradient_reference =
        test_support::reciprocal_reference(cell, gradient_kernel, positions, charges, 1.01);
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            REQUIRE(field(particle, axis) ==
                    Catch::Approx(field_reference(particle, axis)).margin(1.0e-12));
            for (std::size_t derivative = 0; derivative < 3; ++derivative)
            {
                REQUIRE(
                    gradient(particle, axis, derivative) ==
                    Catch::Approx(gradient_reference(particle, axis, derivative)).margin(1.0e-12));
            }
        }
    }
}
