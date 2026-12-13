#pragma once

/** @file coupled_yukawa.hpp
 * @brief Example of a custom two-component interaction, unrelated to multipoles.
 */
#include <libewald/core/tensor.hpp>
#include <libewald/kernels/yukawa.hpp>

namespace example
{
/**
 * @brief K(r) = M exp(-kappa r)/r for two internal source components.
 *
 * M = [[2, 0.4], [0.4, 1]] is fixed under cell deformation. The sources are
 * two coupled scalar quantities, not Cartesian vectors. This example uses a
 * packed scalar operator and a custom contraction to apply the fixed matrix.
 * No energy, force, or multipole metadata is required by the summation.
 */
class CoupledYukawaKernel
{
   public:
    using coordinate_type = libewald::Tensor<double, 3>;
    using source_type     = libewald::Tensor<double, 2>;
    using result_type     = source_type;
    LIBEWALD_HOST_DEVICE constexpr bool zero_mode_is_uniform() const noexcept { return true; }

    constexpr auto source_shape() const noexcept { return source_type::extents; }
    constexpr auto result_shape() const noexcept { return result_type::extents; }

    struct Operator
    {
        double radial = 0.0;
    };
    using real_space_operator_type       = Operator;
    using reciprocal_space_operator_type = Operator;
    using self_operator_type             = Operator;
    struct zero_mode_context_type
    {
        source_type total_source;
        double      volume = 1.0;
    };

    CoupledYukawaKernel(double alpha, double kappa) : radial_(alpha, kappa) {}

    static double coupling(std::size_t a, std::size_t b) noexcept
    {
        return a == b ? (a == 0 ? 2.0 : 1.0) : 0.4;
    }

    void real_space(
        const coordinate_type&                                      r,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        radial_.real_space(r, libewald::TensorView<double>(&output.radial));
    }
    void reciprocal_space(
        const coordinate_type&                                            k,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        radial_.reciprocal_space(k, libewald::TensorView<double>(&output.radial));
    }
    void self(libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        radial_.self(libewald::TensorView<double>(&output.radial));
    }

    template <class Source>
    result_type contract(const Operator& op, const Source& source) const noexcept
    {
        result_type result;
        for (std::size_t a = 0; a < 2; ++a)
            for (std::size_t b = 0; b < 2; ++b) result(a) += op.radial * coupling(a, b) * source(b);
        return result;
    }

    void zero_mode(const zero_mode_context_type&                  context,
                   const coordinate_type&                         position,
                   libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        // The scalar zero mode per unit source includes the outer 1/V.
        libewald::Tensor<double> factor;
        radial_.zero_mode({1.0, context.volume}, position, factor.view());
        libewald::detail::write_kernel_output(output,
                                              contract(Operator{factor()}, context.total_source));
    }

    void real_space_strain(
        const coordinate_type&                                      r,
        std::size_t                                                 a,
        std::size_t                                                 b,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        radial_.real_space_strain(r, a, b, libewald::TensorView<double>(&output.radial));
    }
    void reciprocal_space_strain(
        const coordinate_type&                                            k,
        std::size_t                                                       a,
        std::size_t                                                       b,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        radial_.reciprocal_space_strain(k, a, b, libewald::TensorView<double>(&output.radial));
    }
    void self_strain(std::size_t                                           a,
                     std::size_t                                           b,
                     libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        radial_.self_strain(a, b, libewald::TensorView<double>(&output.radial));
    }
    void zero_mode_strain(const zero_mode_context_type&                  context,
                          const coordinate_type&                         position,
                          std::size_t                                    a,
                          std::size_t                                    b,
                          libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        result_type value;
        zero_mode(context, position, value.view());
        for (std::size_t c = 0; c < 2; ++c) value(c) *= a == b ? -1.0 : 0.0;
        libewald::detail::write_kernel_output(output, value);
    }

   private:
    libewald::YukawaChargeKernel<> radial_;
};

/** @brief Spatial gradient of the coupled field, with result axes (component, direction). */
class CoupledYukawaGradientKernel
{
   public:
    using coordinate_type = CoupledYukawaKernel::coordinate_type;
    using source_type     = CoupledYukawaKernel::source_type;
    using result_type     = libewald::Tensor<double, 2, 3>;
    LIBEWALD_HOST_DEVICE constexpr bool zero_mode_is_uniform() const noexcept { return true; }

    constexpr auto source_shape() const noexcept { return source_type::extents; }
    constexpr auto result_shape() const noexcept { return result_type::extents; }

    using real_space_operator_type = libewald::Tensor<double, 2, 3, 2>;
    using reciprocal_space_operator_type =
        libewald::SplitComplexOperator<real_space_operator_type, false, true>;
    using self_operator_type     = real_space_operator_type;
    using zero_mode_context_type = CoupledYukawaKernel::zero_mode_context_type;

    CoupledYukawaGradientKernel(double alpha, double kappa) : radial_(alpha, kappa) {}

    void real_space(
        const coordinate_type&                                      r,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        double r2 = 0;
        for (std::size_t c = 0; c < 3; ++c) r2 += r(c) * r(c);
        coordinate_type radial_axis;
        radial_axis(0) = std::sqrt(r2);
        // For a radial function, dK/d epsilon_xx at (r,0,0) equals r g'(r).
        libewald::Tensor<double> radial_value;
        radial_.real_space_strain(radial_axis, 0, 0, radial_value.view());
        const double             factor = radial_value() / r2;
        real_space_operator_type result;
        for (std::size_t a = 0; a < 2; ++a)
            for (std::size_t c = 0; c < 3; ++c)
                for (std::size_t b = 0; b < 2; ++b)
                    result(a, c, b) = CoupledYukawaKernel::coupling(a, b) * factor * r(c);
        libewald::detail::write_kernel_output(output, result);
    }
    void reciprocal_space(
        const coordinate_type&                                            k,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        reciprocal_space_operator_type result;
        libewald::Tensor<double>       radial_value;
        radial_.reciprocal_space(k, radial_value.view());
        const double factor = radial_value();
        for (std::size_t a = 0; a < 2; ++a)
            for (std::size_t c = 0; c < 3; ++c)
                for (std::size_t b = 0; b < 2; ++b)
                    result.imaginary(a, c, b) = CoupledYukawaKernel::coupling(a, b) * factor * k(c);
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

   private:
    libewald::YukawaChargeKernel<> radial_;
};
}  // namespace example
