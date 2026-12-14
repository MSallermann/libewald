#pragma once
// Independent, materialized tensor oracle for direct multipole contraction tests.
// These routines deliberately live outside the library's kernel API.
#include <libewald/kernels/tesseral_multipole.hpp>
namespace kernel_test::reference
{
using namespace libewald;
using namespace libewald::detail;
using namespace libewald::multipole::detail;
template <std::size_t Rank, std::size_t MaximumRank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE CartesianTensor<Rank, Real> short_range_cartesian_derivative(
    const libewald::detail::ShortRangePreparation<MaximumRank, Real>& prepared,
    Real                                                              scale = Real{1}) noexcept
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
/**
 * @brief Build sign*d^(FieldRank+SourceRank)[erfc(alpha*r)/r] in packed form.
 *
 * Reuse prepared radial derivatives through at least FieldRank+SourceRank.
 * Source multiplicities are included; field rows are unweighted. sign is a
 * caller-supplied convention factor, not inferred from either rank.
 *
 * Symmetric multipole kernels use this to build only independent Cartesian derivatives,
 * avoiding a redundant full Cartesian operator. The prepared overload also shares radial work
 * across derivative orders.
 *
 * @tparam FieldRank Physical Cartesian rank of the output field; its independent components
 * form the operator rows.
 * @tparam SourceRank Physical multipole rank of the input moment; its chosen representation
 * forms the operator columns.
 * @tparam MaximumRank Highest radial derivative order and coordinate power available in the
 * shared preparation.
 * @tparam Real Scalar arithmetic type used by the returned coefficients or operator.
 * @param prepared Radial derivatives and coordinate powers for the displacement being
 * evaluated; must cover the requested total derivative rank.
 * @param sign Caller-supplied multiplicative kernel-convention factor (normally +1 or -1); no
 * rank-dependent sign is inferred here.
 * @return A packed field-by-source operator, with source columns weighted for direct
 * contraction.
 */
template <std::size_t         FieldRank,
          std::size_t         SourceRank,
          std::size_t         MaximumRank,
          std::floating_point Real>
LIBEWALD_HOST_DEVICE auto packed_short_range_operator(
    const libewald::detail::ShortRangePreparation<MaximumRank, Real>& prepared, Real sign)
    -> PackedSymmetricOperator<FieldRank, SourceRank, Real>
{
    constexpr auto indices        = packed_derivative_indices<FieldRank, SourceRank>();
    constexpr auto multiplicities = packed_source_multiplicities<SourceRank, Real>();
    const auto     derivatives    = unique_short_range_derivatives<FieldRank + SourceRank>(
        prepared, std::make_index_sequence<symmetric_component_count<FieldRank + SourceRank>>{});
    PackedSymmetricOperator<FieldRank, SourceRank, Real> result;
    for (std::size_t i = 0; i < result.size; ++i)
        result.data()[i] = sign * multiplicities[i % symmetric_component_count<SourceRank>] *
                           derivatives[indices[i]];
    return result;
}
/**
 * @brief Build a screened-Coulomb operator with tesseral source columns.
 *
 * Fuse the source basis transformation with the prepared Cartesian derivatives;
 * field rows remain packed symmetric Cartesian values. The preparation must
 * cover FieldRank+SourceRank. sign is the caller's kernel convention factor.
 *
 * Tesseral kernels need the same Cartesian field derivatives as symmetric kernels. Fusing
 * their source-basis transformation into construction avoids a second temporary field/source
 * matrix.
 *
 * @tparam FieldRank Physical Cartesian rank of the output field; its independent components
 * form the operator rows.
 * @tparam SourceRank Physical multipole rank of the input moment; its chosen representation
 * forms the operator columns.
 * @tparam MaximumRank Highest radial derivative order and coordinate power available in the
 * shared preparation.
 * @tparam Real Scalar arithmetic type used by the returned coefficients or operator.
 * @param prepared Radial derivatives and coordinate powers for the displacement being
 * evaluated; must cover the requested total derivative rank.
 * @param sign Caller-supplied multiplicative kernel-convention factor (normally +1 or -1); no
 * rank-dependent sign is inferred here.
 * @return A packed Cartesian-field/tesseral-source real-space operator ready for contraction.
 */
template <std::size_t         FieldRank,
          std::size_t         SourceRank,
          std::size_t         MaximumRank,
          std::floating_point Real>
LIBEWALD_HOST_DEVICE auto tesseral_short_range_operator(
    const libewald::detail::ShortRangePreparation<MaximumRank, Real>& prepared, Real sign)
    -> TesseralOperator<FieldRank, SourceRank, Real>
{
    TesseralOperator<FieldRank, SourceRank, Real> result;
    constexpr std::size_t basis_count    = SourceRank == 0 ? 1 : 2 * SourceRank + 1;
    constexpr auto        coefficients   = tesseral_basis_coefficients<SourceRank, Real>();
    constexpr auto        indices        = packed_derivative_indices<FieldRank, SourceRank>();
    constexpr auto        multiplicities = packed_source_multiplicities<SourceRank, Real>();
    const auto            derivatives    = unique_short_range_derivatives<FieldRank + SourceRank>(
        prepared, std::make_index_sequence<symmetric_component_count<FieldRank + SourceRank>>{});
    // Retain the fused transform: only the unique derivatives, not a second
    // field/source operator, need temporary storage.
    for (std::size_t output = 0; output < symmetric_component_count<FieldRank>; ++output)
        for (std::size_t source = 0; source < symmetric_component_count<SourceRank>; ++source)
        {
            const Real value =
                sign * multiplicities[source] *
                derivatives[indices[output * symmetric_component_count<SourceRank> + source]];
            for (std::size_t basis = 0; basis < basis_count; ++basis)
                result.data()[output * basis_count + basis] +=
                    value * coefficients[source * basis_count + basis];
        }
    return result;
}
/**
 * @brief Pack a full Cartesian operator and weight its source columns.
 *
 * Select canonical field and source entries and multiply each source column
 * by its permutation multiplicity. For rank two, the xy column is doubled,
 * whereas the xy field row is not. Contract with an unweighted SymmetricSource.
 * @pre full has contiguous row-major field axes followed by source axes,
 * and is separately symmetric within each group. No symmetry check is made.
 *
 * This adapts an existing full Cartesian operator to packed sources and results, for example
 * when comparing a specialized builder with a Cartesian reference implementation.
 *
 * @tparam FieldRank Physical Cartesian rank of the output field; its independent components
 * form the operator rows.
 * @tparam SourceRank Physical multipole rank of the input moment; its chosen representation
 * forms the operator columns.
 * @tparam Full Full Cartesian tensor or view type supplying scalar values and dimensions.
 * @param full Contiguous Cartesian operator with FieldRank field axes followed by SourceRank
 * source axes, each of length three.
 * @return A packed operator whose ordinary contraction with a symmetric source reproduces the
 * selected Cartesian field components.
 */
template <std::size_t FieldRank, std::size_t SourceRank, libewald::detail::TensorArgument Full>
LIBEWALD_HOST_DEVICE auto pack_symmetric_operator(const Full& full)
    -> PackedSymmetricOperator<FieldRank,
                               SourceRank,
                               typename std::remove_cvref_t<Full>::value_type>
{
    using Real   = typename std::remove_cvref_t<Full>::value_type;
    using Result = PackedSymmetricOperator<FieldRank, SourceRank, Real>;
    Result                result{};
    constexpr std::size_t full_source_size =
        libewald::detail::CartesianTensor<SourceRank, Real>::size;
    for (std::size_t output = 0; output < symmetric_component_count<FieldRank>; ++output)
        for (std::size_t packed = 0; packed < symmetric_component_count<SourceRank>; ++packed)
        {
            const auto  indices = canonical_symmetric_indices<SourceRank>(packed);
            std::size_t linear  = 0;
            for (const auto axis : indices) linear = 3 * linear + axis;
            result.data()[output * symmetric_component_count<SourceRank> + packed] =
                full.data()[canonical_cartesian_offset<FieldRank>(output) * full_source_size +
                            linear] *
                static_cast<Real>(symmetric_multiplicity<SourceRank>(packed));
        }
    return result;
}
/**
 * @brief Pack Cartesian field rows and transform source columns to the tesseral basis.
 *
 * Equivalent to packing a symmetric operator and then applying
 * tesseral_from_packed_operator(). Field traces are retained.
 * @pre full has contiguous row-major field axes followed by source axes,
 * and is separately symmetric within each group.
 *
 * This adapts a Cartesian reference operator to tesseral inputs without changing the
 * representation of the output field.
 *
 * @tparam FieldRank Physical Cartesian rank of the output field; its independent components
 * form the operator rows.
 * @tparam SourceRank Physical multipole rank of the input moment; its chosen representation
 * forms the operator columns.
 * @tparam Full Full Cartesian tensor or view type supplying scalar values and dimensions.
 * @param full Contiguous Cartesian operator with FieldRank field axes followed by SourceRank
 * source axes, each of length three.
 * @return A packed Cartesian-field/tesseral-source operator with the source transformation
 * already applied.
 */
template <std::size_t FieldRank, std::size_t SourceRank, libewald::detail::TensorArgument Full>
LIBEWALD_HOST_DEVICE auto pack_tesseral_operator(const Full& full)
    -> TesseralOperator<FieldRank, SourceRank, typename std::remove_cvref_t<Full>::value_type>
{
    using Real   = typename std::remove_cvref_t<Full>::value_type;
    using Result = TesseralOperator<FieldRank, SourceRank, Real>;
    Result                result{};
    constexpr std::size_t basis_count = SourceRank == 0 ? 1 : 2 * SourceRank + 1;
    constexpr std::size_t full_source_size =
        libewald::detail::CartesianTensor<SourceRank, Real>::size;
    for (std::size_t output = 0; output < symmetric_component_count<FieldRank>; ++output)
        for (std::size_t packed = 0; packed < symmetric_component_count<SourceRank>; ++packed)
        {
            const auto  indices = canonical_symmetric_indices<SourceRank>(packed);
            std::size_t linear  = 0;
            for (const auto axis : indices) linear = 3 * linear + axis;
            const Real value =
                full.data()[canonical_cartesian_offset<FieldRank>(output) * full_source_size +
                            linear] *
                static_cast<Real>(symmetric_multiplicity<SourceRank>(packed));
            for (std::size_t basis = 0; basis < basis_count; ++basis)
                result.data()[output * basis_count + basis] +=
                    value * tesseral_basis_coefficient<SourceRank, Real>(indices, basis);
        }
    return result;
}
}  // namespace kernel_test::reference
