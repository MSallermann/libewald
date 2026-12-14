#pragma once
#include <libewald/core/reciprocal_operator.hpp>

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
 * direct pair evaluation and a dense rank-two Fourier map. Self and reciprocal strain
 * use prepared maps; real-space strain returns a contracted field.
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

    template <class Source>
    result_type evaluate_real_space(const coordinate_type& r, const Source& source) const noexcept
    {
        libewald::Tensor<double> unit;
        unit() = 1;
        return apply_coupling(radial_.evaluate_real_space(r, unit)(), source);
    }
    auto prepare_reciprocal_space(const coordinate_type& k) const noexcept
    {
        libewald::DenseReciprocalOperator<result_type, libewald::Tensor<double, 2, 2>> result{};
        const auto radial = radial_.prepare_reciprocal_space(k).real();
        for (std::size_t a = 0; a < 2; ++a)
            for (std::size_t b = 0; b < 2; ++b) result.real(a, b) = radial * coupling(a, b);
        return result;
    }
    auto prepare_self() const noexcept
    {
        libewald::DenseOperator<result_type, libewald::Tensor<double, 2, 2>> result;
        const auto radial = radial_.prepare_self().coefficients();
        for (std::size_t a = 0; a < 2; ++a)
            for (std::size_t b = 0; b < 2; ++b) result.coefficients(a, b) = radial * coupling(a, b);
        return result;
    }

    template <class Source>
    static result_type apply_coupling(double radial, const Source& source) noexcept
    {
        result_type result;
        for (std::size_t a = 0; a < 2; ++a)
            for (std::size_t b = 0; b < 2; ++b) result(a) += radial * coupling(a, b) * source(b);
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
                                              apply_coupling(factor(), context.total_source));
    }

    template <class Source>
    result_type evaluate_real_space_strain(const coordinate_type& r,
                                           const Source&          source,
                                           std::size_t            a,
                                           std::size_t            b) const noexcept
    {
        libewald::Tensor<double> unit;
        unit() = 1;
        return apply_coupling(radial_.evaluate_real_space_strain(r, unit, a, b)(), source);
    }
    auto prepare_reciprocal_space_strain(const coordinate_type& k,
                                         std::size_t            a,
                                         std::size_t            b) const noexcept
    {
        libewald::DenseReciprocalOperator<result_type, libewald::Tensor<double, 2, 2>> result;
        const auto radial = radial_.prepare_reciprocal_space_strain(k, a, b).real();
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < 2; ++j) result.real(i, j) = radial * coupling(i, j);
        return result;
    }
    auto prepare_self_strain(std::size_t, std::size_t) const noexcept
    {
        return libewald::ZeroOperator<result_type>{};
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

    using zero_mode_context_type = CoupledYukawaKernel::zero_mode_context_type;

    CoupledYukawaGradientKernel(double alpha, double kappa) : radial_(alpha, kappa) {}

    template <class Source>
    result_type evaluate_real_space(const coordinate_type& r, const Source& source) const noexcept
    {
        double r2 = 0;
        for (std::size_t c = 0; c < 3; ++c) r2 += r(c) * r(c);
        coordinate_type radial_axis;
        radial_axis(0) = std::sqrt(r2);
        // At (r,0,0), the scalar xx strain response is r*g'(r).
        libewald::Tensor<double> unit;
        unit()                    = 1;
        const auto   radial_value = radial_.evaluate_real_space_strain(radial_axis, unit, 0, 0);
        const double factor       = radial_value() / r2;
        result_type  result;
        for (std::size_t a = 0; a < 2; ++a)
        {
            double coupled_source = 0;
            for (std::size_t b = 0; b < 2; ++b)
                coupled_source += CoupledYukawaKernel::coupling(a, b) * source(b);
            for (std::size_t c = 0; c < 3; ++c) result(a, c) = factor * r(c) * coupled_source;
        }
        return result;
    }

    auto prepare_reciprocal_space(const coordinate_type& k) const noexcept
    {
        libewald::DenseReciprocalOperator<result_type, libewald::Tensor<double, 2, 3, 2>> result{};
        const double radial = radial_.prepare_reciprocal_space(k).real();
        for (std::size_t a = 0; a < 2; ++a)
            for (std::size_t c = 0; c < 3; ++c)
                for (std::size_t b = 0; b < 2; ++b)
                    result.imaginary(a, c, b) = CoupledYukawaKernel::coupling(a, b) * radial * k(c);
        return result;
    }
    auto prepare_self() const noexcept { return libewald::ZeroOperator<result_type>{}; }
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
