#pragma once

/** @file kernels/simd/multipole.hpp
 * @brief Optional Highway real-space multipoles, vectorized across pairs.
 */
#include <libewald/core/real_space_tile.hpp>
#include <libewald/core/tensor_operations.hpp>
#include <libewald/kernels/simd/batch.hpp>
#include <libewald/kernels/simd/erfc.hpp>
#include <libewald/kernels/simd/reciprocal.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <stdexcept>

namespace libewald::kernels::simd
{
enum class MultipoleBasis
{
    cartesian,
    symmetric,
    tesseral
};

// Compile-time polynomial terms and representation maps come from the scalar
// kernels. Only their evaluation over a block of independent pairs lives here.
template <std::size_t Rank, std::size_t Component, std::size_t PreparedRank, class D>
HWY_INLINE auto derivative(D                                               d,
                           const VectorScratch<PreparedRank + 1, D>&       radial,
                           const VectorScratch<3 * (PreparedRank + 1), D>& powers)
{
    constexpr auto terms = libewald::kernels::cartesian_radial_polynomial_terms<
        Rank,
        libewald::kernels::canonical_cartesian_component<Rank, Component>()>();
    auto result = hn::Zero(d);
    for (const auto& term : terms)
    {
        auto value =
            hn::Mul(hn::Set(d, hn::TFromD<D>(term.coefficient)), radial.load(term.radial_order));
        for (std::size_t axis = 0; axis < 3; ++axis)
            value = hn::Mul(value, powers.load(axis * (PreparedRank + 1) + term.powers[axis]));
        result = hn::Add(result, value);
    }
    return result;
}

template <class Base, MultipoleBasis Basis>
class MultipoleKernel : public Base
{
    using Real = typename Base::scalar_type;
    // Bound stack scratch to at most 512-bit vectors; narrower targets use fewer lanes.
    using Tag                          = hn::CappedTag<Real, 64 / sizeof(Real)>;
    static constexpr auto M            = Base::multipole_order;
    static constexpr auto F            = Base::derivative_order;
    static constexpr auto R            = M + F;
    static constexpr auto source_count = SymmetricCartesianLayout<M>::component_count;
    std::size_t           tile_size_;

   public:
    // The wrapper preserves the scalar radial law and prepared maps. Retain the
    // exact-type opt-ins used by derivative bundles and reciprocal strain.
    using real_space_preparation_kernel        = MultipoleKernel;
    using real_space_contraction_kernel        = MultipoleKernel;
    using reciprocal_strain_preparation_kernel = MultipoleKernel;
    using mesh_decomposition_kernel            = MultipoleKernel;

    explicit MultipoleKernel(Real alpha, std::size_t tile_size = 32, MultipoleOptions options = {})
        : Base(alpha, options), tile_size_(tile_size)
    {
        if (tile_size == 0) throw std::invalid_argument("Real-space tile size must be positive");
    }
    [[nodiscard]] std::size_t preferred_real_space_tile_size() const noexcept { return tile_size_; }
    [[nodiscard]] static std::size_t vector_width() noexcept { return hn::Lanes(Tag{}); }

    template <std::size_t AdditionalOrder>
    using spatial_derivative_kernel =
        MultipoleKernel<typename Base::template spatial_derivative_kernel<AdditionalOrder>, Basis>;

    template <std::size_t AdditionalOrder>
    [[nodiscard]] spatial_derivative_kernel<AdditionalOrder> spatial_derivative() const noexcept
    {
        return spatial_derivative_kernel<AdditionalOrder>(
            this->alpha(), tile_size_, this->options());
    }

    [[nodiscard]] auto prepare_reciprocal_space(const typename Base::coordinate_type& k) const
    {
        return libewald::mesh::SeparableReciprocalOperator<typename Base::source_type,
                                                           typename Base::result_type>(
            Base::prepare_reciprocal_space(k));
    }

    void evaluate_real_space_tile(const RealSpaceTile<typename Base::coordinate_type,
                                                      typename Base::source_type,
                                                      typename Base::result_type>& tile) const
    {
        const auto displacements = tile.displacements;
        const auto sources       = tile.sources;
        const auto results       = tile.results;
        assert(displacements.size() == sources.size() && sources.size() == results.size());
        const auto output = component_spans(results);
        evaluate_real_space_derivatives_tile<0>(displacements,
                                                sources,
                                                [&]<std::size_t Order>(std::size_t component)
                                                { return output[component]; });
    }

    // Output supplies a scalar span for each native derivative component. Empty
    // spans omit redundant components; all nonempty spans cover the input pairs.
    template <std::size_t MaxOrder, class Output>
    void evaluate_real_space_derivatives_tile(
        TensorFieldView<const Real, 3>                                              displacements,
        libewald::detail::const_field_view_for_tensor_t<typename Base::source_type> sources,
        Output                                                                      output) const
    {
        evaluate_derivatives_tile<MaxOrder, false>(displacements, sources, output, Real{});
    }

    /** @brief Evaluate erfc(alpha*r)/r - erfc(other_alpha*r)/r in one contraction.
     * Both radial laws use this kernel's source and result conventions. Geometry,
     * source packing and Cartesian differentiation are shared across the two laws.
     * @pre other_alpha is positive.
     */
    template <std::size_t MaxOrder, class Output>
    void evaluate_real_space_difference_derivatives_tile(
        TensorFieldView<const Real, 3>                                              displacements,
        libewald::detail::const_field_view_for_tensor_t<typename Base::source_type> sources,
        Output                                                                      output,
        Real other_alpha) const
    {
        assert(other_alpha > Real{});
        evaluate_derivatives_tile<MaxOrder, true>(displacements, sources, output, other_alpha);
    }

   private:
    template <std::size_t MaxOrder, bool Difference, class Output>
    void evaluate_derivatives_tile(
        TensorFieldView<const Real, 3>                                              displacements,
        libewald::detail::const_field_view_for_tensor_t<typename Base::source_type> sources,
        Output                                                                      output,
        Real other_alpha) const
    {
        assert(displacements.size() == sources.size());
        constexpr auto PreparedRank = R + MaxOrder;
        const auto     coordinates  = component_spans(displacements);
        const auto     input        = component_spans(sources);
        const Tag      d;
        const auto     width      = hn::Lanes(d);
        const auto     one        = hn::Set(d, Real(1));
        const auto     inv_sqrtpi = hn::Set(d, std::numbers::inv_sqrtpi_v<Real>);
        const Real     source_sign =
            this->options().source_convention == MultipoleKernelConvention::raw_derivative
                ? Real(1)
                : (M % 2 == 0 ? Real(1) : Real(-1));
        const auto  sign = hn::Set(d,
                                   source_sign * (this->options().result_convention ==
                                                          MultipoleResultConvention::electric_field
                                                      ? Real(-1)
                                                      : Real(1)));
        std::size_t pair = 0;
        for (; sources.size() - pair >= width; pair += width)
        {
            VectorScratch<PreparedRank + 1, Tag>       radial;
            VectorScratch<3 * (PreparedRank + 1), Tag> powers;
            auto                                       radius_squared = hn::Zero(d);
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const auto coordinate = hn::LoadU(d, coordinates[axis].data() + pair);
                radius_squared        = hn::Add(radius_squared, hn::Mul(coordinate, coordinate));
                auto power            = one;
                powers.store(axis * (PreparedRank + 1), power);
                for (std::size_t n = 1; n <= PreparedRank; ++n)
                {
                    power = hn::Mul(power, coordinate);
                    powers.store(axis * (PreparedRank + 1) + n, power);
                }
            }
            const auto radius         = hn::Sqrt(radius_squared);
            const auto prepare_radial = [&](Real alpha, auto& destination)
            {
                const auto scaled         = hn::Mul(hn::Set(d, alpha), radius);
                const auto scaled_squared = hn::Mul(scaled, scaled);
                const auto gaussian       = hn::Exp(d, hn::Neg(scaled_squared));
                const auto screened       = erfc_nonnegative(d, scaled, gaussian);
                destination.store(0, hn::Div(screened, radius));
                auto gamma        = hn::Div(screened, inv_sqrtpi);
                auto scaled_power = scaled;
                auto radius_power = radius;
                for (std::size_t n = 1; n <= PreparedRank; ++n)
                {
                    gamma        = hn::Add(hn::Mul(hn::Set(d, Real(n) - Real(0.5)), gamma),
                                           hn::Mul(scaled_power, gaussian));
                    radius_power = hn::Mul(radius_power, radius_squared);
                    auto value   = hn::Div(hn::Mul(gamma, inv_sqrtpi), radius_power);
                    destination.store(n, n % 2 == 0 ? value : hn::Neg(value));
                    scaled_power = hn::Mul(scaled_power, scaled_squared);
                }
            };
            prepare_radial(this->alpha(), radial);
            if constexpr (Difference)
            {
                VectorScratch<PreparedRank + 1, Tag> correction;
                prepare_radial(other_alpha, correction);
                for (std::size_t n = 0; n <= PreparedRank; ++n)
                    radial.store(n, hn::Sub(radial.load(n), correction.load(n)));
            }

            VectorScratch<source_count, Tag> packed;
            if constexpr (Basis == MultipoleBasis::cartesian)
            {
                for (std::size_t i = 0; i < source_count; ++i) packed.store(i, hn::Zero(d));
                for (std::size_t i = 0; i < Base::source_type::size; ++i)
                {
                    const auto component = SymmetricCartesianLayout<M>::from_cartesian(i);
                    packed.store(
                        component,
                        hn::Add(packed.load(component), hn::LoadU(d, input[i].data() + pair)));
                }
            }
            else
            {
                constexpr auto weights = multipole::detail::packed_source_multiplicities<M, Real>();
                for (std::size_t i = 0; i < source_count; ++i)
                {
                    auto value = hn::Zero(d);
                    if constexpr (Basis == MultipoleBasis::symmetric)
                        value = hn::LoadU(d, input[i].data() + pair);
                    else
                    {
                        constexpr auto basis =
                            multipole::detail::tesseral_basis_coefficients<M, Real>();
                        for (std::size_t j = 0; j < Base::source_type::size; ++j)
                            value =
                                hn::Add(value,
                                        hn::Mul(hn::Set(d, basis[i * Base::source_type::size + j]),
                                                hn::LoadU(d, input[j].data() + pair)));
                    }
                    packed.store(i, hn::Mul(hn::Set(d, weights[i]), value));
                }
            }
            const auto contract = [&]<std::size_t Order>()
            {
                using Derivative         = spatial_derivative_kernel<Order>;
                constexpr auto FieldRank = F + Order;
                constexpr auto Rank      = M + FieldRank;
                VectorScratch<SymmetricCartesianLayout<Rank>::component_count, Tag> derivatives;
                [&]<std::size_t... I>(std::index_sequence<I...>)
                {
                    (derivatives.store(I, derivative<Rank, I, PreparedRank>(d, radial, powers)),
                     ...);
                }(std::make_index_sequence<SymmetricCartesianLayout<Rank>::component_count>{});
                VectorScratch<SymmetricCartesianLayout<FieldRank>::component_count, Tag> field;
                for (std::size_t f = 0; f < SymmetricCartesianLayout<FieldRank>::component_count;
                     ++f)
                {
                    const auto a     = libewald::kernels::symmetric_counts<FieldRank>(f);
                    auto       value = hn::Zero(d);
                    for (std::size_t s = 0; s < source_count; ++s)
                    {
                        const auto b     = libewald::kernels::symmetric_counts<M>(s);
                        const auto index = SymmetricCartesianLayout<Rank>::component_for(
                            a[0] + b[0], a[1] + b[1], a[2] + b[2]);
                        value = hn::Add(
                            value, hn::Mul(hn::Mul(sign, derivatives.load(index)), packed.load(s)));
                    }
                    field.store(f, value);
                }
                for (std::size_t i = 0; i < Derivative::result_type::size; ++i)
                {
                    const auto component =
                        Basis == MultipoleBasis::cartesian
                            ? SymmetricCartesianLayout<FieldRank>::from_cartesian(i)
                            : i;
                    const auto destination = output.template operator()<Order>(i);
                    if (!destination.empty())
                        hn::StoreU(field.load(component), d, destination.data() + pair);
                }
            };
            [&]<std::size_t... Order>(std::index_sequence<Order...>)
            {
                (contract.template operator()<Order>(), ...);
            }(std::make_index_sequence<MaxOrder + 1>{});
        }
        // Scalar remainder reads only active pairs, including for tiny tiles.
        for (; pair < sources.size(); ++pair)
        {
            typename Base::coordinate_type r;
            for (std::size_t axis = 0; axis < 3; ++axis) r(axis) = coordinates[axis][pair];
            auto prepared = this->template prepare_real_space<MaxOrder>(r);
            if constexpr (Difference)
            {
                const Real radius_squared = tensor_dot(r, r);
                const auto correction =
                    libewald::kernels::short_range_radial_derivatives<PreparedRank>(other_alpha,
                                                                                    radius_squared);
                for (std::size_t n = 0; n <= PreparedRank; ++n) prepared.radial[n] -= correction[n];
            }
            const auto source   = this->prepare_real_space_source(sources[pair]);
            const auto contract = [&]<std::size_t Order>()
            {
                const auto value =
                    this->template spatial_derivative<Order>().contract_real_space_prepared(
                        prepared, source);
                for (std::size_t i = 0; i < decltype(value)::size; ++i)
                {
                    const auto destination = output.template operator()<Order>(i);
                    if (!destination.empty()) destination[pair] = value.data()[i];
                }
            };
            [&]<std::size_t... Order>(std::index_sequence<Order...>)
            {
                (contract.template operator()<Order>(), ...);
            }(std::make_index_sequence<MaxOrder + 1>{});
        }
    }
};
}  // namespace libewald::kernels::simd

namespace libewald::kernels
{
template <std::size_t M, std::size_t D = 0, std::floating_point Real = double>
using SimdCartesianMultipoleKernel =
    libewald::kernels::simd::MultipoleKernel<CartesianMultipoleKernel<M, D, Real>,
                                             libewald::kernels::simd::MultipoleBasis::cartesian>;
template <std::size_t M, std::size_t D = 0, std::floating_point Real = double>
using SimdSymmetricMultipoleKernel =
    libewald::kernels::simd::MultipoleKernel<SymmetricMultipoleKernel<M, D, Real>,
                                             libewald::kernels::simd::MultipoleBasis::symmetric>;
template <std::size_t M, std::size_t D = 0, std::floating_point Real = double>
using SimdTesseralMultipoleKernel =
    libewald::kernels::simd::MultipoleKernel<TesseralMultipoleKernel<M, D, Real>,
                                             libewald::kernels::simd::MultipoleBasis::tesseral>;
static_assert(RealSpaceTileKernel<SimdCartesianMultipoleKernel<2>>);
static_assert(RealSpaceTileKernel<SimdSymmetricMultipoleKernel<2>>);
static_assert(RealSpaceTileKernel<SimdTesseralMultipoleKernel<2>>);
}  // namespace libewald::kernels
// Preserve the established application-facing names.
namespace libewald
{
using kernels::SimdCartesianMultipoleKernel;
using kernels::SimdSymmetricMultipoleKernel;
using kernels::SimdTesseralMultipoleKernel;
}  // namespace libewald
