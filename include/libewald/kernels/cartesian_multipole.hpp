#pragma once

/**
 * @file kernels/cartesian_multipole.hpp
 * @brief Ewald kernels for Cartesian multipoles and their field derivatives.
 */

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/symmetric_cartesian.hpp>
#include <libewald/core/tensor.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/detail/mesh/prepared_operator.hpp>
#include <libewald/detail/multipole_helpers.hpp>
#include <limits>
#include <numbers>
#include <type_traits>
#include <utility>

namespace libewald
{
/**
 * @brief Boundary data for the conditionally convergent Coulomb field.
 *
 * The same context is used by scalar-charge fields and explicit dipole fields:
 * in both cases ``total_dipole`` is the first moment that determines the
 * boundary-dependent linear potential and uniform potential gradient. Higher
 * source ranks and potential derivatives of order two or more use a zero
 * boundary contribution, but retain this context type so one
 * generic kernel can represent all of them.
 */
template <std::floating_point Real = double>
struct MultipoleZeroModeContext
{
    Tensor<Real, 3> total_dipole;      ///< Dipole moment of the source distribution.
    Real            volume = Real{1};  ///< Positive periodic-cell volume.
    Real            external_permittivity =
        std::numeric_limits<Real>::infinity();  ///< Relative exterior permittivity.
};

/** @brief Runtime source sign convention used by a multipole interaction operator. */
enum class MultipoleKernelConvention
{
    physical_potential,  ///< Include the potential source sign (-1)^MultipoleOrder.
    raw_derivative       ///< Represent the unsigned Cartesian derivative tensor.
};

/** @brief Select potential derivatives or electric-field derivatives at runtime. */
enum class MultipoleResultConvention
{
    potential_derivative,  ///< Return the requested derivative of the potential.
    electric_field         ///< Negate potential derivatives; requires derivative order >= 1.
};

/** @brief Runtime conventions shared by all multipole representations.
 * Source signs account for differentiating with respect to the source position.
 * The result convention independently supplies E=-grad(phi). Derivative orders
 * always count potential derivatives, including when electric_field is selected.
 * Derivative kernels and bundles inherit both options without new template types.
 */
struct MultipoleOptions
{
    /// Include the physical source sign, or expect it in the supplied moments.
    MultipoleKernelConvention source_convention = MultipoleKernelConvention::physical_potential;
    /// Return potential derivatives, or negate them to obtain field derivatives.
    MultipoleResultConvention result_convention = MultipoleResultConvention::potential_derivative;
};

namespace detail
{
template <std::floating_point Real, std::size_t... Axes>
auto cartesian_tensor_type(std::index_sequence<Axes...>)
    -> Tensor<Real, (static_cast<void>(Axes), std::size_t{3})...>;

/// @brief Rank-``Rank`` Cartesian tensor with extent three on every axis.
template <std::size_t Rank, std::floating_point Real = double>
using CartesianTensor = decltype(cartesian_tensor_type<Real>(std::make_index_sequence<Rank>{}));

template <std::size_t Rank>
[[nodiscard]] LIBEWALD_HOST_DEVICE constexpr std::array<std::size_t, Rank> cartesian_indices(
    std::size_t linear_index) noexcept
{
    std::array<std::size_t, Rank> indices{};
    for (std::size_t axis = Rank; axis > 0; --axis)
    {
        indices[axis - 1] = linear_index % 3;
        linear_index /= 3;
    }
    return indices;
}

using CartesianRadialPolynomialTerm = ShortRangePolynomialTerm<double>;

/** @brief Compile-time polynomial terms for one full Cartesian component. */
template <std::size_t Rank, std::size_t Component>
LIBEWALD_HOST_DEVICE constexpr auto cartesian_radial_polynomial_terms() noexcept
{
    constexpr auto indices = cartesian_indices<Rank>(Component);
    constexpr auto counts  = [&]
    {
        std::array<std::size_t, 3> result{};
        for (auto axis : indices) ++result[axis];
        return result;
    }();
    std::array<CartesianRadialPolynomialTerm,
               (counts[0] / 2 + 1) * (counts[1] / 2 + 1) * (counts[2] / 2 + 1)>
                terms{};
    std::size_t term = 0;
    for (std::size_t x = 0; x <= counts[0] / 2; ++x)
        for (std::size_t y = 0; y <= counts[1] / 2; ++y)
            for (std::size_t z = 0; z <= counts[2] / 2; ++z)
            {
                terms[term++] = {{counts[0] - 2 * x, counts[1] - 2 * y, counts[2] - 2 * z},
                                 Rank - x - y - z,
                                 radial_polynomial_coefficient(counts[0], x) *
                                     radial_polynomial_coefficient(counts[1], y) *
                                     radial_polynomial_coefficient(counts[2], z)};
            }
    return terms;
}

template <std::size_t         Rank,
          std::size_t         Component,
          std::size_t         MaximumRank,
          std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE Real evaluate_cartesian_radial_polynomial(
    const ShortRangePreparation<MaximumRank, Real>& prepared) noexcept
{
    static_assert(Rank <= MaximumRank);
    Real           value{};
    constexpr auto terms = cartesian_radial_polynomial_terms<Rank, Component>();
    for (const auto& term : terms) value += evaluate_short_range_polynomial_term(prepared, term);
    return value;
}

/** @brief Evaluate one component using grouped equal-axis pair terms.
 * This overload accepts runtime indices for reference utilities; kernel hot
 * paths use the compile-time component overload below.
 */

template <std::size_t Rank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE Real
short_range_cartesian_component(const Tensor<Real, 3>&               displacement,
                                const std::array<Real, Rank + 1>&    radial_derivatives,
                                const std::array<std::size_t, Rank>& indices) noexcept
{
    std::array<std::size_t, 3> counts{};
    for (auto axis : indices) ++counts[axis];
    Real value{};
    for (std::size_t x = 0; x <= counts[0] / 2; ++x)
        for (std::size_t y = 0; y <= counts[1] / 2; ++y)
            for (std::size_t z = 0; z <= counts[2] / 2; ++z)
            {
                const auto order       = Rank - x - y - z;
                const auto coefficient = radial_polynomial_coefficient(counts[0], x) *
                                         radial_polynomial_coefficient(counts[1], y) *
                                         radial_polynomial_coefficient(counts[2], z);
                Real       monomial    = 1;
                for (std::size_t a = 0; a < 3; ++a)
                {
                    auto exponent = counts[a] - 2 * (a == 0 ? x : (a == 1 ? y : z));
                    for (std::size_t n = 0; n < exponent; ++n) monomial *= displacement(a);
                }
                value += static_cast<Real>(coefficient) * radial_derivatives[order] * monomial;
            }
    return value;
}

template <std::size_t Rank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE Real
short_range_cartesian_component(Real                                 alpha,
                                const Tensor<Real, 3>&               displacement,
                                const std::array<std::size_t, Rank>& indices) noexcept
{
    Real radius_squared = Real{0};
    for (std::size_t axis = 0; axis < 3; ++axis)
        radius_squared += displacement(axis) * displacement(axis);
    assert(radius_squared > Real{0});

    return short_range_cartesian_component<Rank>(
        displacement, short_range_radial_derivatives<Rank>(alpha, radius_squared), indices);
}

template <std::size_t Rank, std::size_t MaximumRank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE CartesianTensor<Rank, Real> short_range_cartesian_derivative(
    const ShortRangePreparation<MaximumRank, Real>& prepared, Real scale = Real{1}) noexcept
{
    static_assert(Rank <= MaximumRank);
    CartesianTensor<Rank, Real> result;
    [&]<std::size_t... Component>(std::index_sequence<Component...>)
    {
        ((result.data()[Component] =
              scale * evaluate_cartesian_radial_polynomial<Rank, Component>(prepared)),
         ...);
    }(std::make_index_sequence<CartesianTensor<Rank, Real>::size>{});
    return result;
}

// Only unique Cartesian derivatives are needed when an operator is immediately
// contracted. Sources below contain sums over all permutations, not averages.
template <std::size_t Rank>
LIBEWALD_HOST_DEVICE constexpr auto symmetric_counts(std::size_t component) noexcept
{
    std::size_t remainder = 0;
    while ((remainder + 1) * (remainder + 2) / 2 <= component) ++remainder;
    const auto z = component - remainder * (remainder + 1) / 2;
    return std::array<std::size_t, 3>{Rank - remainder, remainder - z, z};
}

template <std::size_t Rank, std::size_t Component>
LIBEWALD_HOST_DEVICE constexpr std::size_t canonical_cartesian_component() noexcept
{
    constexpr auto counts = symmetric_counts<Rank>(Component);
    std::size_t    linear = 0;
    for (std::size_t axis = 0; axis < 3; ++axis)
        for (std::size_t i = 0; i < counts[axis]; ++i) linear = linear * 3 + axis;
    return linear;
}

/// Contract a unique derivative table directly; never form a field/source matrix.
template <std::size_t FieldRank, std::size_t SourceRank, std::size_t MaximumRank, class Real>
LIBEWALD_HOST_DEVICE auto contract_short_range_unique(
    const ShortRangePreparation<MaximumRank, Real>&                                prepared,
    const std::array<Real, SymmetricCartesianLayout<SourceRank>::component_count>& source,
    Real                                                                           sign) noexcept
{
    constexpr auto field_count  = SymmetricCartesianLayout<FieldRank>::component_count;
    constexpr auto source_count = SymmetricCartesianLayout<SourceRank>::component_count;
    constexpr auto total_count  = SymmetricCartesianLayout<FieldRank + SourceRank>::component_count;
    const auto     derivatives  = [&]<std::size_t... I>(std::index_sequence<I...>)
    {
        return std::array<Real, total_count>{evaluate_cartesian_radial_polynomial<
            FieldRank + SourceRank,
            canonical_cartesian_component<FieldRank + SourceRank, I>()>(prepared)...};
    }(std::make_index_sequence<total_count>{});
    constexpr auto indices = []
    {
        constexpr auto field_count  = SymmetricCartesianLayout<FieldRank>::component_count;
        constexpr auto source_count = SymmetricCartesianLayout<SourceRank>::component_count;
        std::array<std::size_t, field_count * source_count> result{};
        for (std::size_t f = 0; f < field_count; ++f)
            for (std::size_t s = 0; s < source_count; ++s)
            {
                const auto a = symmetric_counts<FieldRank>(f);
                const auto b = symmetric_counts<SourceRank>(s);
                result[f * source_count + s] =
                    SymmetricCartesianLayout<FieldRank + SourceRank>::component_for(
                        a[0] + b[0], a[1] + b[1], a[2] + b[2]);
            }
        return result;
    }();
    std::array<Real, field_count> result{};
    for (std::size_t f = 0; f < field_count; ++f)
        for (std::size_t s = 0; s < source_count; ++s)
            result[f] += (sign * derivatives[indices[f * source_count + s]]) * source[s];
    return result;
}

/** @brief Prepare one displacement and build its Cartesian short-range derivative tensor. */
template <std::size_t Rank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE CartesianTensor<Rank, Real> short_range_cartesian_derivative(
    Real alpha, const Tensor<Real, 3>& displacement, Real scale = Real{1}) noexcept
{
    return short_range_cartesian_derivative<Rank>(prepare_short_range<Rank>(alpha, displacement),
                                                  scale);
}

/**
 * @brief Count the complete Kronecker-delta pairings for one tensor component.
 *
 * At zero displacement, every radial-derivative term containing an unpaired
 * coordinate ``r_i`` vanishes. An even-rank isotropic derivative therefore
 * contains only complete pairings. At rank four these are
 *
 * @f[
 *   \delta_{ij}\delta_{kl} + \delta_{ik}\delta_{jl}
 *   + \delta_{il}\delta_{jk}.
 * @f]
 *
 * This helper counts how many such products are nonzero for the Cartesian
 * component described by ``indices``. Pairing unequal axes is omitted because
 * its Kronecker delta is zero.
 */
template <std::size_t Rank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE Real count_complete_delta_pairings(
    const std::array<std::size_t, Rank>& indices, std::array<bool, Rank>& used) noexcept
{
    // A nonzero Kronecker pair joins equal axes. For n occurrences of one
    // axis there are (n-1)!! perfect pairings if n is even, and none otherwise.
    // Axis groups are independent, so their counts multiply. This avoids
    // recursive device calls (and their potentially overflowing CUDA stack).
    std::array<std::size_t, 3> counts{};
    for (std::size_t i = 0; i < Rank; ++i)
        if (!used[i]) ++counts[indices[i]];
    Real result = Real{1};
    for (const auto count : counts)
    {
        if (count % 2 != 0) return Real{0};
        for (std::size_t n = 1; n < count; n += 2) result *= static_cast<Real>(n);
    }
    return result;
}

template <std::size_t Rank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE CartesianTensor<Rank, Real> long_range_derivative_at_origin(
    Real alpha, Real scale = Real{1}) noexcept
{
    CartesianTensor<Rank, Real> result;
    if constexpr (Rank % 2 != 0)
    {
        return result;
    }

    constexpr std::size_t pair_count  = Rank / 2;
    Real                  alpha_power = Real{1};
    for (std::size_t power = 0; power < Rank + 1; ++power)
    {
        alpha_power *= alpha;
    }
    const Real sign        = pair_count % 2 == 0 ? Real{1} : -Real{1};
    const Real coefficient = scale * sign * std::ldexp(Real{2}, static_cast<int>(pair_count)) *
                             alpha_power * std::numbers::inv_sqrtpi_v<Real> /
                             static_cast<Real>(Rank + 1);

    for (std::size_t component = 0; component < result.size; ++component)
    {
        const auto             indices = cartesian_indices<Rank>(component);
        std::array<bool, Rank> used{};
        result.data()[component] =
            coefficient * count_complete_delta_pairings<Rank, Real>(indices, used);
    }
    return result;
}

template <std::size_t Rank, std::floating_point Real>
LIBEWALD_HOST_DEVICE void fill_reciprocal_derivative(CartesianTensor<Rank, Real>& result,
                                                     const Tensor<Real, 3>&       wavevector,
                                                     Real prefactor) noexcept
{
    for (std::size_t component = 0; component < result.size; ++component)
    {
        const auto indices = cartesian_indices<Rank>(component);
        Real       value   = prefactor;
        for (const std::size_t axis : indices)
        {
            value *= wavevector(axis);
        }
        result.data()[component] = value;
    }
}
}  // namespace detail

/**
 * @brief Gaussian Ewald kernel for a Cartesian multipole and its derivatives.
 * @tparam Real Floating-point scalar used for coordinates, sources, and results.
 * @tparam MultipoleOrder Rank of each source multipole.
 * @tparam DerivativeOrder Number of spatial derivatives applied to the potential.
 *
 * By default the order-zero result is the scalar potential. Order D returns its D-th
 * Cartesian derivative; in particular, the electric field is minus the
 * order-one result. With source rank L the unsplit interaction is
 *
 * @f[
 *   K_{a_1\ldots a_D,b_1\ldots b_L}(\mathbf r)
 *   = C_L\partial_{a_1}\cdots\partial_{a_D}
 *     \partial_{b_1}\cdots\partial_{b_L}\frac{1}{r},
 * @f]
 *
 * where C_L = (-1)^L for the physical_potential source convention and C_L = 1
 * for raw_derivative. The runtime electric_field result convention negates this
 * operator and requires D >= 1, returning E at D=1 and grad(E) at D=2.
 * Empty index lists mean no differentiation. Leading axes belong to the
 * result; trailing axes contract with the supplied source moment. Moment
 * normalization factors, such as factorials, belong in the supplied moments.
 * Rank-zero sources are charges and rank-one sources are Cartesian dipoles.
 * All non-scalar source and result axes have compile-time extent three.
 *
 * Odd total derivative ranks have purely imaginary reciprocal operators. They
 * use ``SplitComplexOperator`` while even ranks retain the cheaper real-tensor
 * representation.
 */
template <std::size_t         MultipoleOrder,
          std::size_t         DerivativeOrder = 0,
          std::floating_point Real            = double>
class CartesianMultipoleKernel
{
    static constexpr std::size_t operator_rank = MultipoleOrder + DerivativeOrder;
    using operator_tensor_type                 = detail::CartesianTensor<operator_rank, Real>;

   public:
    /// Rank of each source multipole.
    static constexpr std::size_t multipole_order = MultipoleOrder;
    /// Number of spatial derivatives of the potential.
    static constexpr std::size_t derivative_order = DerivativeOrder;
    /** @brief Precision used throughout the kernel. */
    using scalar_type = Real;

    /** @brief Three-dimensional displacement or reciprocal vector. */
    using coordinate_type = Tensor<Real, 3>;
    /// Cartesian point multipole source.
    using source_type = detail::CartesianTensor<MultipoleOrder, Real>;
    /// Potential derivative tensor with rank ``DerivativeOrder``.
    using result_type = detail::CartesianTensor<DerivativeOrder, Real>;
    /// Short-range operator with source and result axes.
    using real_space_operator_type = operator_tensor_type;
    /// Real operator for even rank; split-complex operator for odd rank.
    using reciprocal_space_operator_type =
        std::conditional_t<operator_rank % 2 == 0,
                           operator_tensor_type,
                           SplitComplexOperator<operator_tensor_type, false, true>>;
    /// Smooth long-range derivative at zero displacement.
    using self_operator_type = operator_tensor_type;
    /// Boundary data for the uniform field zero mode.
    using zero_mode_context_type = MultipoleZeroModeContext<Real>;

    /**
     * @brief Kernel type for an additional spatial derivative order.
     *
     * The derivative axes are appended to ``result_type``.  This alias is
     * consumed by ``SpatialDerivativeBundle`` to evaluate several spatial
     * derivatives from one reciprocal-space transform.
     */
    template <std::size_t AdditionalOrder>
    using spatial_derivative_kernel =
        CartesianMultipoleKernel<MultipoleOrder, DerivativeOrder + AdditionalOrder, Real>;

    /**
     * @brief Construct a Cartesian multipole kernel.
     * @param alpha Positive Gaussian splitting parameter in inverse-length units.
     * @param options Runtime source and result signs, inherited by derivatives.
     * @pre electric_field results require DerivativeOrder >= 1.
     * The prefactor is resolved once here and included in operator construction;
     * no separate pass over particle results is required.
     */
    LIBEWALD_HOST_DEVICE explicit CartesianMultipoleKernel(Real             alpha,
                                                           MultipoleOptions options = {}) noexcept
        : alpha_(alpha),
          options_(options),
          prefactor_((options.source_convention == MultipoleKernelConvention::raw_derivative
                          ? Real{1}
                          : (MultipoleOrder % 2 == 0 ? Real{1} : -Real{1})) *
                     (options.result_convention == MultipoleResultConvention::electric_field
                          ? -Real{1}
                          : Real{1}))
    {
        assert(DerivativeOrder > 0 ||
               options.result_convention != MultipoleResultConvention::electric_field);
        assert(alpha > Real{0});
    }

    /** @brief Construct the kernel used for an additional spatial derivative. */
    template <std::size_t AdditionalOrder>
    [[nodiscard]] LIBEWALD_HOST_DEVICE spatial_derivative_kernel<AdditionalOrder>
                                       spatial_derivative() const noexcept
    {
        return spatial_derivative_kernel<AdditionalOrder>(alpha_, options_);
    }

    /** @brief Opt into shared Cartesian real-space preparation for derivative bundles. */
    using real_space_preparation_kernel = CartesianMultipoleKernel;

    /// Exact-type opt-in: derived kernels must explicitly preserve this pair law.
    using real_space_contraction_kernel = CartesianMultipoleKernel;

    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_reciprocal_space(
        const coordinate_type& k) const noexcept
    {
        detail::SeparableReciprocalOperator<source_type, result_type> result{};
        Real                                                          k2{};
        for (std::size_t a = 0; a < 3; ++a) k2 += k(a) * k(a);
        assert(k2 > Real{0});
        constexpr auto phase       = operator_rank % 4;
        const Real     coefficient = prefactor_ * (phase < 2 ? Real{1} : -Real{1}) * Real{4} *
                                     std::numbers::pi_v<Real> *
                                     std::exp(-k2 / (Real{4} * alpha_ * alpha_)) / k2;
        for (std::size_t c = 0; c < source_type::size; ++c)
        {
            Real value{1};
            auto index = c;
            for (std::size_t a = 0; a < MultipoleOrder; ++a)
            {
                value *= k(index % 3);
                index /= 3;
            }
            result.source.data()[c] = value;
        }
        auto& field = phase % 2 == 0 ? result.field.real : result.field.imaginary;
        for (std::size_t c = 0; c < result_type::size; ++c)
        {
            Real value = coefficient;
            auto index = c;
            for (std::size_t a = 0; a < DerivativeOrder; ++a)
            {
                value *= k(index % 3);
                index /= 3;
            }
            field.data()[c] = value;
        }
        return result;
    }

    template <class Preparation, detail::TensorArgument Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    evaluate_real_space_prepared(const Preparation& geometry, const Source& source) const noexcept
    {
        return contract_real_space_prepared(geometry, prepare_real_space_source(source));
    }

    template <detail::TensorArgument Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    evaluate_real_space(const coordinate_type& r, const Source& source) const noexcept
    {
        return contract_real_space_prepared(prepare_real_space<0>(r),
                                            prepare_real_space_source(source));
    }

    template <detail::TensorArgument Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_real_space_source(
        const Source& source) const noexcept
    {
        std::array<Real, SymmetricCartesianLayout<MultipoleOrder>::component_count> packed{};
        const auto offsets = detail::logical_offsets<0, Source::rank>(source);
        // Sum permutations rather than selecting representatives: nonsymmetric
        // Cartesian source tensors are valid and must retain their contraction.
        for (std::size_t i = 0; i < source_type::size; ++i)
            packed[SymmetricCartesianLayout<MultipoleOrder>::from_cartesian(i)] +=
                source.data()[offsets[i]];
        return packed;
    }

    template <std::size_t MaximumRank, class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    contract_real_space_prepared(const detail::ShortRangePreparation<MaximumRank, Real>& prepared,
                                 const Source& source) const noexcept
    {
        const auto packed = detail::contract_short_range_unique<DerivativeOrder, MultipoleOrder>(
            prepared, source, prefactor_);
        result_type result;
        for (std::size_t i = 0; i < result_type::size; ++i)
            result.data()[i] = packed[SymmetricCartesianLayout<DerivativeOrder>::from_cartesian(i)];
        return result;
    }

    /**
     * @brief Prepare radial data shared by all requested Cartesian derivative orders.
     *
     * The returned layout is pair-local and contains the complete radial and
     * coordinate-power tables through ``operator_rank + AdditionalOrder``.
     */
    template <std::size_t AdditionalOrder>
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_real_space(
        const coordinate_type& displacement) const noexcept
    {
        return detail::prepare_short_range<operator_rank + AdditionalOrder>(alpha_, displacement);
    }

    /**
     * @brief Build this Cartesian derivative order into caller-owned storage.
     * @param prepared Pair-local radial data shared by the derivative bundle.
     * @param output Destination for the operator.
     */
    template <std::size_t MaximumRank>
    LIBEWALD_HOST_DEVICE void real_space_prepared(
        const detail::ShortRangePreparation<MaximumRank, Real>&     prepared,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        static_assert(MaximumRank >= operator_rank);
        libewald::detail::write_kernel_output(
            output, detail::short_range_cartesian_derivative<operator_rank>(prepared, prefactor_));
    }

    /// @brief Return the Gaussian splitting parameter.
    [[nodiscard]] Real alpha() const noexcept { return alpha_; }

    /// Runtime conventions inherited by every additional derivative.
    [[nodiscard]] LIBEWALD_HOST_DEVICE MultipoleOptions options() const noexcept
    {
        return options_;
    }

    /**
     * @brief Evaluate the requested derivative of ``erfc(alpha*r) / r``.
     * @param displacement Nonzero real-space displacement vector.
     * @param output Destination for rank-``MultipoleOrder + DerivativeOrder`` short-range operator.
     */
    LIBEWALD_HOST_DEVICE void real_space(
        const coordinate_type&                                      displacement,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        const auto prepared = prepare_real_space<0>(displacement);
        real_space_prepared(prepared, output);
    }

    /**
     * @brief Short-range field operator derivative under r' = (I + epsilon) r.
     *
     * The additional Cartesian derivative is contracted with r_column.
     * Source components and alpha stay fixed; no energy contraction is involved.
     */
    LIBEWALD_HOST_DEVICE void real_space_strain(
        const coordinate_type&                                      displacement,
        std::size_t                                                 row,
        std::size_t                                                 column,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        assert(row < 3 && column < 3);
        const auto prepared = prepare_real_space<1>(displacement);
        typename spatial_derivative_kernel<1>::real_space_operator_type gradient;
        spatial_derivative<1>().real_space_prepared(prepared, detail::kernel_output(gradient));
        real_space_operator_type result;
        for (std::size_t component = 0; component < result.size; ++component)
            result.data()[component] = gradient.data()[component * 3 + row] * displacement(column);
        libewald::detail::write_kernel_output(output, result);
    }

    /**
     * @brief Evaluate the Fourier-transformed long-range derivative operator.
     * @param wavevector Nonzero reciprocal-space vector.
     * @param output Destination for real or split-complex reciprocal operator without the volume
     * factor.
     */
    LIBEWALD_HOST_DEVICE void reciprocal_space(
        const coordinate_type&                                            wavevector,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        Real wavevector_squared = Real{0};
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            wavevector_squared += wavevector(axis) * wavevector(axis);
        }
        assert(wavevector_squared > Real{0});

        const Real magnitude        = Real{4} * std::numbers::pi_v<Real> *
                                      std::exp(-wavevector_squared / (Real{4} * alpha_ * alpha_)) /
                                      wavevector_squared;
        constexpr std::size_t phase = operator_rank % 4;
        const Real            source_sign = prefactor_;
        if constexpr (operator_rank % 2 == 0)
        {
            reciprocal_space_operator_type result;
            constexpr Real                 derivative_sign = phase == 0 ? Real{1} : -Real{1};
            detail::fill_reciprocal_derivative<operator_rank>(
                result, wavevector, source_sign * derivative_sign * magnitude);
            libewald::detail::write_kernel_output(output, result);
            return;
        }
        else
        {
            reciprocal_space_operator_type result;
            constexpr Real                 derivative_sign = phase == 1 ? Real{1} : -Real{1};
            detail::fill_reciprocal_derivative<operator_rank>(
                result.imaginary, wavevector, source_sign * derivative_sign * magnitude);
            libewald::detail::write_kernel_output(output, result);
            return;
        }
    }

    /**
     * @brief Return one reciprocal-space operator for a cell-strain component.
     *
     * Returns ``-delta_ab K - k_a dK/dk_b``. The evaluator supplies
     * the outer 1/V factor. Reciprocal vectors transform as
     * ``k -> (I - epsilon^T) k`` under ``A -> (I + epsilon) A``.
     *
     * @param wavevector Nonzero reciprocal-space vector.
     * @param row Row of the cell-strain component.
     * @param column Column of the cell-strain component.
     * @param output Writable reciprocal operator with the kernel's Cartesian shape.
     */
    LIBEWALD_HOST_DEVICE void reciprocal_space_strain(
        const coordinate_type&                                            wavevector,
        std::size_t                                                       row,
        std::size_t                                                       column,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        assert(row < 3);
        assert(column < 3);
        Real wavevector_squared = Real{0};
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            wavevector_squared += wavevector(axis) * wavevector(axis);
        }
        assert(wavevector_squared > Real{0});

        const Real magnitude        = Real{4} * std::numbers::pi_v<Real> *
                                      std::exp(-wavevector_squared / (Real{4} * alpha_ * alpha_)) /
                                      wavevector_squared;
        constexpr std::size_t phase = operator_rank % 4;
        const Real            source_sign     = prefactor_;
        constexpr Real        derivative_sign = phase == 0 || phase == 1 ? Real{1} : -Real{1};
        const Real            coefficient     = source_sign * derivative_sign * magnitude;
        const Real            radial_log_derivative =
            -Real{1} / (Real{2} * alpha_ * alpha_) - Real{2} / wavevector_squared;

        if constexpr (operator_rank % 2 == 0)
        {
            reciprocal_space_operator_type result;
            for (std::size_t component = 0; component < result.size; ++component)
            {
                const auto indices = detail::cartesian_indices<operator_rank>(component);
                Real       product = Real{1};
                for (const std::size_t axis : indices)
                {
                    product *= wavevector(axis);
                }

                Real derivative_product = Real{0};
                for (std::size_t differentiated = 0; differentiated < operator_rank;
                     ++differentiated)
                {
                    if (indices[differentiated] != column)
                    {
                        continue;
                    }
                    Real term = Real{1};
                    for (std::size_t factor = 0; factor < operator_rank; ++factor)
                    {
                        if (factor != differentiated)
                        {
                            term *= wavevector(indices[factor]);
                        }
                    }
                    derivative_product += term;
                }

                const Real base = coefficient * product;
                result.data()[component] =
                    -(row == column ? base : Real{0}) -
                    wavevector(row) * (base * radial_log_derivative * wavevector(column) +
                                       coefficient * derivative_product);
            }
            libewald::detail::write_kernel_output(output, result);
            return;
        }
        else
        {
            reciprocal_space_operator_type result;
            for (std::size_t component = 0; component < result.imaginary.size; ++component)
            {
                const auto indices = detail::cartesian_indices<operator_rank>(component);
                Real       product = Real{1};
                for (const std::size_t axis : indices)
                {
                    product *= wavevector(axis);
                }

                Real derivative_product = Real{0};
                for (std::size_t differentiated = 0; differentiated < operator_rank;
                     ++differentiated)
                {
                    if (indices[differentiated] != column)
                    {
                        continue;
                    }
                    Real term = Real{1};
                    for (std::size_t factor = 0; factor < operator_rank; ++factor)
                    {
                        if (factor != differentiated)
                        {
                            term *= wavevector(indices[factor]);
                        }
                    }
                    derivative_product += term;
                }

                const Real base = coefficient * product;
                result.imaginary.data()[component] =
                    -(row == column ? base : Real{0}) -
                    wavevector(row) * (base * radial_log_derivative * wavevector(column) +
                                       coefficient * derivative_product);
            }
            libewald::detail::write_kernel_output(output, result);
            return;
        }
    }

    /**
     * @brief Evaluate the smooth long-range derivative at zero displacement.
     * @param output Destination for self operator; identically zero for odd total derivative rank.
     */
    LIBEWALD_HOST_DEVICE void self(
        libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(
            output, detail::long_range_derivative_at_origin<operator_rank>(alpha_, prefactor_));
    }

    /// @brief Self operator is cell-independent at fixed Cartesian sources and alpha.
    LIBEWALD_HOST_DEVICE void self_strain(
        std::size_t                                           row,
        std::size_t                                           column,
        libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        assert(row < 3 && column < 3);
        libewald::detail::write_kernel_output(output, self_operator_type{});
    }

    /** @brief Spherical-boundary potential or its Cartesian derivatives.
     * The potential is C M.r, with C=4*pi/((2*epsilon_ext+1)*V),
     * fixing its additive constant at the coordinate origin. Its gradient
     * is C M and higher derivatives vanish. Conducting boundaries give zero.
     * Charge-source M deforms with positions; dipole-source M stays fixed.
     */
    LIBEWALD_HOST_DEVICE void zero_mode(
        const zero_mode_context_type&                  context,
        const coordinate_type&                         position,
        libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        result_type result;
        if constexpr (DerivativeOrder <= 1 && MultipoleOrder <= 1)
        {
            assert(context.volume > Real{0});
            assert(context.external_permittivity >= Real{1});
            const Real sign = prefactor_ * (MultipoleOrder % 2 == 0 ? Real{1} : -Real{1});
            const Real prefactor =
                sign * Real{4} * std::numbers::pi_v<Real> /
                ((Real{2} * context.external_permittivity + Real{1}) * context.volume);
            for (std::size_t axis = 0; axis < 3; ++axis)
                if constexpr (DerivativeOrder == 0)
                    result.data()[0] += prefactor * context.total_dipole(axis) * position(axis);
                else
                    result.data()[axis] = prefactor * context.total_dipole(axis);
        }
        libewald::detail::write_kernel_output(output, result);
    }

    /** @brief Boundary response at fixed fractional position and Cartesian moments.
     * Includes target motion, volume change, and (for charge sources) the
     * deformation of the total dipole carried by the source positions.
     */
    LIBEWALD_HOST_DEVICE void zero_mode_strain(
        const zero_mode_context_type&                  context,
        const coordinate_type&                         position,
        std::size_t                                    row,
        std::size_t                                    column,
        libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        assert(row < 3 && column < 3);
        result_type result;
        if constexpr (DerivativeOrder <= 1 && MultipoleOrder <= 1)
        {
            result_type value;
            zero_mode(context, position, detail::kernel_output(value));
            if constexpr (DerivativeOrder == 0)
            {
                const Real sign = prefactor_ * (MultipoleOrder % 2 == 0 ? Real{1} : -Real{1});
                const Real prefactor =
                    sign * Real{4} * std::numbers::pi_v<Real> /
                    ((Real{2} * context.external_permittivity + Real{1}) * context.volume);
                result.data()[0] = (row == column ? -value.data()[0] : Real{0}) +
                                   prefactor * context.total_dipole(row) * position(column);
                if constexpr (MultipoleOrder == 0)
                    result.data()[0] += prefactor * context.total_dipole(column) * position(row);
            }
            else
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    result.data()[axis] = row == column ? -value.data()[axis] : Real{0};
                    if constexpr (MultipoleOrder == 0)
                        if (axis == row) result.data()[axis] += value.data()[column];
                }
        }
        libewald::detail::write_kernel_output(output, result);
    }

    /** @brief Whether the boundary result and its strain response are independent of position.
     * A false result permits position dependence; true permits a single evaluation
     * at the origin followed by a broadcast, for every valid zero-mode context.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr bool zero_mode_is_uniform() const noexcept
    {
        return DerivativeOrder != 0 || MultipoleOrder > 1;
    }

    /// Source extents exposed through the shared static/runtime kernel interface.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto source_shape() const noexcept
    {
        return source_type::extents;
    }
    /// Result extents, preserving packing and wrapper axes.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto result_shape() const noexcept
    {
        return result_type::extents;
    }
    /// Full real-space operator extents, with result axes followed by source axes.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto operator_shape() const noexcept
    {
        return real_space_operator_type::extents;
    }

   private:
    Real             alpha_;
    MultipoleOptions options_;
    Real             prefactor_;
};

static_assert(EwaldKernel<CartesianMultipoleKernel<0>>);
static_assert(EwaldKernel<CartesianMultipoleKernel<0, 1>>);
static_assert(EwaldKernel<CartesianMultipoleKernel<1>>);
static_assert(EwaldKernel<CartesianMultipoleKernel<2, 1>>);

}  // namespace libewald
