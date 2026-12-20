#pragma once

/** @file kernels/mesh_decomposition.hpp
 * @brief Coulomb reciprocal core and differential factors for built-in multipoles.
 *
 * Maps use continuum derivatives +(i k)^m. Source maps include the physical
 * (-1)^m convention when requested; particle-weight differentiation supplies
 * its own scatter sign. Field signs belong exclusively to the result map.
 */

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <libewald/core/reciprocal_operator.hpp>
#include <libewald/core/symmetric_cartesian.hpp>
#include <libewald/ewald/mesh/differential.hpp>
#include <numbers>

namespace libewald::detail::multipole_mesh
{
/** @brief Scalar Gaussian Coulomb core, without particle or boundary operations.
 * The mesh evaluator omits k=0 and supplies its own volume normalization.
 */
template <class Real>
struct CoulombCore
{
    using coordinate_type = Tensor<Real, 3>;
    using source_type     = Tensor<Real>;
    using result_type     = Tensor<Real>;

    Real alpha;  ///< Positive Gaussian splitting parameter.

    /// Prepare 4*pi*exp(-k^2/(4*alpha^2))/k^2 at a nonzero wavevector.
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_reciprocal_space(
        const coordinate_type& k) const noexcept
    {
        Real k2{};
        for (std::size_t axis = 0; axis < 3; ++axis) k2 += k(axis) * k(axis);
        assert(alpha > Real{0} && k2 > Real{0});
        DenseReciprocalOperator<result_type, result_type> result{};
        result.real() =
            Real{4} * std::numbers::pi_v<Real> * std::exp(-k2 / (Real{4} * alpha * alpha)) / k2;
        return result;
    }
};

/** @brief Full Cartesian contraction or expansion, with one term per component.
 * Source tensors store every permutation, so no multiplicities are added.
 */
template <std::size_t Rank, bool Source, class Real>
[[nodiscard]] auto cartesian_map(Real sign) noexcept
{
    constexpr auto count = SymmetricCartesianLayout<Rank>::cartesian_component_count();
    DifferentialMap<Real, Source ? count : 1, Source ? 1 : count, Rank, count> map{};
    for (std::size_t component = 0; component < count; ++component)
    {
        std::array<std::size_t, 3> orders{};
        auto                       index = component;
        for (std::size_t axis = 0; axis < Rank; ++axis)
        {
            ++orders[index % 3];
            index /= 3;
        }
        map.add(Source ? component : 0, Source ? 0 : component, orders, sign);
    }
    return map;
}

/// Expand a scalar potential into unweighted packed physical field derivatives.
template <std::size_t Rank, class Real>
[[nodiscard]] auto symmetric_result_map(Real sign) noexcept
{
    constexpr auto count = SymmetricCartesianLayout<Rank>::component_count;
    DifferentialMap<Real, 1, count, Rank, count> map{};
    std::size_t                                  component = 0;
    for (std::size_t yz = 0; yz <= Rank; ++yz)
        for (std::size_t z = 0; z <= yz; ++z) map.add(0, component++, {Rank - yz, yz - z, z}, sign);
    return map;
}
}  // namespace libewald::detail::multipole_mesh
