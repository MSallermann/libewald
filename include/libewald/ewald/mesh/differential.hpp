#pragma once

/** @file ewald/mesh/differential.hpp
 * @brief Sparse Cartesian differential maps and differentiated mesh weights.
 *
 * A mesh decomposition separates a kernel into source derivatives, a core
 * reciprocal operator, and result derivatives. The maps describe components
 * and derivatives without assuming a multipole representation. They can act
 * on Fourier coefficients through powers of i*k, or on assignment/interpolation
 * weights after prepare_fractional converts them to grid coordinates.
 *
 * Maps are assembled and validated on the host. Particle and mode operations
 * then use fixed-capacity, allocation-free objects on either CPU or device;
 * those hot paths deliberately do not repeat preparation-time checks.
 */

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/core/tensor_operations.hpp>
#include <libewald/ewald/mesh/interpolation.hpp>
#include <stdexcept>

namespace libewald::mesh
{
/** @brief Identify which side of the mesh operator supplies differentiated weights.
 * The distinction determines integration-by-parts parity, not the physical
 * sign of the kernel. Keeping it explicit prevents applying source parity a
 * second time when the same map is evaluated spectrally.
 */
enum class DifferentialSide
{
    source,  ///< Particle sources assigned to mesh channels; odd derivatives change sign.
    target   ///< Mesh channels interpolated to particle results; no parity correction.
};

/** @brief Source assignment transfers derivatives to the particle weight by parts.
 * Stencil derivatives are with respect to the particle's grid coordinates.
 * Target interpolation uses these derivatives directly; source assignment
 * multiplies them by (-1)^total_order. Physical signs belong in the map's
 * coefficients, independently of this assignment convention.
 * Only the parity of the three orders is needed, so this also avoids summing
 * potentially large unsigned orders. No cell or grid factors enter this sign.
 */
template <std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE constexpr Real differential_weight_sign(
    DifferentialSide side, const std::array<std::size_t, 3>& orders) noexcept
{
    const bool odd = ((orders[0] ^ orders[1] ^ orders[2]) & 1) != 0;
    return side == DifferentialSide::source && odd ? Real{-1} : Real{1};
}

/** @brief Fixed-capacity sparse differential operator from input to output components.
 * Each term denotes coefficient * d_x^orders[0] d_y^orders[1] d_z^orders[2].
 * MaxOrder bounds the total derivative order. Duplicate terms add, and an
 * empty map is the zero operator. This aggregate owns no memory dynamically
 * and is trivially copyable. Validate host-built aggregates before device use;
 * evaluation assumes valid indices, orders and term_count.
 *
 * Input/output components are flat logical channels, not necessarily Cartesian
 * tensor entries. The fixed bounds let kernels supply sparse operators without
 * a dense derivative tensor or per-particle allocation. A Cartesian map and
 * its prepared grid-coordinate map have the same structure; their coefficients
 * and the coordinates with respect to which they differentiate differ.
 */
template <std::floating_point Real,
          std::size_t         InputComponents,
          std::size_t         OutputComponents,
          std::size_t         MaxOrder,
          std::size_t         MaxTerms>
struct DifferentialMap
{
    static_assert(InputComponents > 0 && OutputComponents > 0);
    using scalar_type                              = Real;
    static constexpr std::size_t input_components  = InputComponents;
    static constexpr std::size_t output_components = OutputComponents;
    static constexpr std::size_t max_order         = MaxOrder;
    static constexpr std::size_t max_terms         = MaxTerms;

    /** @brief One component-to-component derivative contribution.
     * The multiindex stores derivative counts rather than an ordered sequence
     * of axes because Cartesian partial derivatives commute. Multiple terms
     * may feed the same output, including identical input/output multiindices.
     */
    struct Term
    {
        std::size_t                input{};   ///< Logical input component.
        std::size_t                output{};  ///< Logical output component receiving the sum.
        std::array<std::size_t, 3> orders{};  ///< Derivative counts along the three map axes.
        Real coefficient{};  ///< Coupling in this coordinate basis, including signs.
    };
    using term_type = Term;

    std::array<Term, MaxTerms> terms{};  ///< Fixed storage; only the active prefix is evaluated.
    std::size_t                term_count{};  ///< Number of active entries in terms.

    /** @brief Append one checked contribution without merging or reordering terms.
     * Host-side construction checks component bounds, total order, coefficient
     * finiteness and available capacity. Keeping insertion simple lets callers
     * assemble maps incrementally; duplicate contributions remain additive.
     * Throws invalid_argument or length_error, leaving the map unchanged.
     */
    void add(std::size_t                input,
             std::size_t                output,
             std::array<std::size_t, 3> orders,
             Real                       coefficient)
    {
        const Term term{input, output, orders, coefficient};
        validate_term(term);
        if (term_count >= MaxTerms)
            throw std::length_error("Differential map term capacity exceeded");
        terms[term_count++] = term;
    }

    /** @brief Validate the active prefix, including maps built by aggregate initialization.
     * Public storage permits kernel authors to construct maps without add().
     * This is the preparation-time boundary that makes unchecked host/device
     * evaluation safe. Inactive storage is ignored and the map is not modified.
     */
    void validate() const
    {
        if (term_count > MaxTerms)
            throw std::length_error("Differential map term capacity exceeded");
        for (std::size_t t = 0; t < term_count; ++t) validate_term(terms[t]);
    }

    /** @brief Require continuous derivatives through the map's maximum order.
     * A degree-(order-1) B-spline is C^(order-2). Call during host plan
     * preparation, before dispatching any fixed-order stencil routine.
     * The requirement uses the declared MaxOrder, even if the current active
     * terms have lower order, so the supported operator type has one consistent
     * smoothness contract as terms change. This prevents knot discontinuities
     * in the requested particle derivatives; it is not an accuracy estimate.
     */
    void validate_spline_order(std::size_t order) const
    {
        validate();
        if (order < 2 || MaxOrder > order - 2)
            throw std::invalid_argument(
                "Continuous mesh derivatives require spline order >= max_order + 2");
    }

    /** @brief Apply the map to a complex spectrum, overwriting the outputs.
     * k is a Cartesian angular wavevector for a Cartesian map. With forward
     * phase exp(-i k.r), each derivative contributes +i k, for both source
     * density and target field operators. Source weight parity is already
     * accounted for by integration by parts; it must not be added here.
     * Input and output may alias. Real/imaginary output arrays must be disjoint.
     * Each input array contains InputComponents entries and each output array
     * contains OutputComponents entries. Local output sums defer all writes
     * until every input has been consumed, which enables in-place application
     * and explicitly zeros components with no contributing terms.
     * This applies only the differential map, not a core kernel or FFT scaling.
     */
    LIBEWALD_HOST_DEVICE void apply_spectral(const Tensor<Real, 3>& k,
                                             const Real*            input_real,
                                             const Real*            input_imag,
                                             Real*                  output_real,
                                             Real*                  output_imag) const noexcept
    {
        std::array<Real, OutputComponents> real{}, imag{};
        for (std::size_t t = 0; t < term_count; ++t)
        {
            const auto& term = terms[t];
            Real        r    = term.coefficient * input_real[term.input];
            Real        i    = term.coefficient * input_imag[term.input];
            for (std::size_t axis = 0; axis < 3; ++axis)
                for (std::size_t d = 0; d < term.orders[axis]; ++d)
                {
                    const Real next_r = -k(axis) * i;
                    i                 = k(axis) * r;
                    r                 = next_r;
                }
            real[term.output] += r;
            imag[term.output] += i;
        }
        for (std::size_t c = 0; c < OutputComponents; ++c)
        {
            output_real[c] = real[c];
            output_imag[c] = imag[c];
        }
    }

    /** @brief Visit contributions of a prepared fractional map to a stencil.
     * Callback receives (flat_point, input, output, weight). Repeated periodic
     * points and different terms are separate additive contributions. Use a
     * map returned by prepare_fractional with the same cell/grid as stencil.
     * Source parity is applied here once; consumers simply accumulate weights.
     * The callback controls storage and synchronization: this traversal neither
     * clears a mesh nor resolves collisions between particles. Visiting terms
     * separately preserves sparse maps and repeated indices on grids smaller
     * than the stencil without introducing an intermediate dense operator.
     */
    template <class Stencil, class Callback>
    LIBEWALD_HOST_DEVICE void for_each_weight(DifferentialSide side,
                                              const Stencil&   stencil,
                                              const GridShape& grid,
                                              Callback&&       callback) const
    {
        static_assert(Stencil::max_derivative >= MaxOrder);
        for (std::size_t t = 0; t < term_count; ++t)
        {
            const auto& term = terms[t];
            const Real  coefficient =
                term.coefficient * differential_weight_sign<Real>(side, term.orders);
            for (std::size_t x = 0; x < Stencil::order; ++x)
                for (std::size_t y = 0; y < Stencil::order; ++y)
                    for (std::size_t z = 0; z < Stencil::order; ++z)
                        callback(libewald::mesh::grid_offset(grid,
                                                             stencil.indices[0][x],
                                                             stencil.indices[1][y],
                                                             stencil.indices[2][z]),
                                 term.input,
                                 term.output,
                                 coefficient * stencil.weight(term.orders, x, y, z));
        }
    }

   private:
    /** @brief Enforce the invariants needed by all unchecked term evaluators.
     * Subtracting each axis order from the remaining budget checks total order
     * without overflowing an unsigned sum. Finite coefficients are required
     * so invalid maps fail during host preparation rather than contaminating
     * a mesh with NaNs or infinities. Shared by insertion and aggregate checks.
     */
    static void validate_term(const Term& term)
    {
        if (term.input >= InputComponents || term.output >= OutputComponents)
            throw std::invalid_argument("Differential map component out of range");
        std::size_t remaining = MaxOrder;
        for (const auto order : term.orders)
        {
            if (order > remaining)
                throw std::invalid_argument("Differential map total order exceeded");
            remaining -= order;
        }
        if (!std::isfinite(term.coefficient))
            throw std::invalid_argument("Differential map coefficient must be finite");
    }
};

/** @brief Factor a mesh kernel into source derivatives, a reciprocal core, and result derivatives.
 * source maps particle source components to core input channels; result maps
 * core output channels to particle result components. The core supplies the
 * reciprocal interaction between those channels. Separating these roles lets
 * weight differentiation move derivatives to the particle stencils while
 * retaining the same core physics, including non-multipole kernels.
 * This aggregate describes the factorization; it performs no preparation,
 * validation, memory transfer, or evaluation itself.
 */
template <class SourceMap, class Core, class ResultMap>
struct MeshDecomposition
{
    SourceMap source;
    Core      core;
    ResultMap result;
};

/// @brief Infer the three factor types so kernels can return a decomposition by value.
template <class SourceMap, class Core, class ResultMap>
MeshDecomposition(SourceMap, Core, ResultMap) -> MeshDecomposition<SourceMap, Core, ResultMap>;

/** @brief Expand Cartesian derivatives into particle grid-coordinate derivatives.
 * With u = diag(N) A^-1 r, d/dr_j = sum_a J(a,j) d/du_a. Prepare once for
 * each map, cell and grid, before particle loops. The returned map has the
 * same API, with room for at most (MaxOrder+1)(MaxOrder+2)/2 monomials per
 * input term. Equal component/multiindex terms are combined; exact zeros
 * are removed. No source/target parity is inserted during preparation.
 *
 * This chain-rule expansion accounts for both mesh spacing and tilted cells:
 * one Cartesian derivative can involve all three grid axes. Combining equal
 * monomials after each expansion keeps the fixed storage bounded rather than
 * retaining every ordered sequence of axis choices. The monomial bound is
 * the number of degree-M monomials in three variables, not 3^M sequences.
 *
 * The input is unchanged. Reprepare when the cell or grid changes, but reuse
 * the result across particle positions. Invalid maps/grids and non-finite
 * Jacobians or expansion coefficients throw on the host before device use.
 */
template <std::floating_point Real, std::size_t I, std::size_t O, std::size_t M, std::size_t T>
[[nodiscard]] auto prepare_fractional(const DifferentialMap<Real, I, O, M, T>& map,
                                      const PeriodicCell<Real>&                cell,
                                      const GridShape&                         grid)
{
    map.validate();
    (void)grid.point_count();
    constexpr std::size_t monomials = (M + 1) * (M + 2) / 2;
    using Prepared                  = DifferentialMap<Real, I, O, M, T * monomials>;
    using Term                      = typename Prepared::Term;
    Prepared          result;
    Real              jacobian[3][3]{};
    const std::size_t extents[3]{grid.x, grid.y, grid.z};
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t j = 0; j < 3; ++j)
        {
            jacobian[a][j] = static_cast<Real>(extents[a]) * cell.inverse_lattice()(a, j);
            if (!std::isfinite(jacobian[a][j]))
                throw std::overflow_error("Differential map Jacobian is not finite");
        }

    for (std::size_t t = 0; t < map.term_count; ++t)
    {
        const auto&                 source = map.terms[t];
        std::array<Term, monomials> current{};
        current[0]        = {source.input, source.output, {}, source.coefficient};
        std::size_t count = 1;
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t d = 0; d < source.orders[j]; ++d)
            {
                std::array<Term, monomials> next{};
                std::size_t                 next_count = 0;
                for (std::size_t p = 0; p < count; ++p)
                    for (std::size_t a = 0; a < 3; ++a)
                    {
                        auto term = current[p];
                        ++term.orders[a];
                        term.coefficient *= jacobian[a][j];
                        if (!std::isfinite(term.coefficient))
                            throw std::overflow_error("Differential map expansion is not finite");
                        if (term.coefficient == Real{0}) continue;
                        std::size_t q = 0;
                        while (q < next_count && next[q].orders != term.orders) ++q;
                        if (q == next_count)
                            next[next_count++] = term;
                        else
                            next[q].coefficient += term.coefficient;
                        if (!std::isfinite(next[q].coefficient))
                            throw std::overflow_error("Differential map expansion is not finite");
                    }
                current = next;
                count   = next_count;
            }
        for (std::size_t p = 0; p < count; ++p)
        {
            const auto& term = current[p];
            if (term.coefficient == Real{0}) continue;
            std::size_t q = 0;
            while (q < result.term_count &&
                   (result.terms[q].input != term.input || result.terms[q].output != term.output ||
                    result.terms[q].orders != term.orders))
                ++q;
            if (q == result.term_count)
                result.add(term.input, term.output, term.orders, term.coefficient);
            else
            {
                result.terms[q].coefficient += term.coefficient;
                if (!std::isfinite(result.terms[q].coefficient))
                    throw std::overflow_error("Differential map expansion is not finite");
            }
        }
    }
    std::size_t count = 0;
    for (std::size_t t = 0; t < result.term_count; ++t)
        if (result.terms[t].coefficient != Real{0}) result.terms[count++] = result.terms[t];
    result.term_count = count;
    return result;
}

/** @brief Separable B-spline weights differentiated in particle grid coordinates.
 * weights[axis][derivative][point] excludes cell/grid scaling and source parity.
 * Derivatives are piecewise polynomial: orders above the degree vanish, and
 * knot values use the same floor-selected branch as BSplineMeshInterpolation.
 * Distributional derivatives at knots are not represented.
 * The three one-dimensional tables are shared by all map terms at a particle.
 * Storing these separable factors instead of a full three-dimensional table
 * avoids duplicating weights for every component and mixed derivative.
 */
template <std::size_t Order, std::size_t MaxDerivative, std::floating_point Real = double>
struct DerivativeStencil
{
    static_assert(Order > 0);
    using scalar_type                           = Real;
    static constexpr std::size_t order          = Order;
    static constexpr std::size_t max_derivative = MaxDerivative;
    /// @brief Periodically wrapped grid indices for each axis and stencil slot.
    std::array<std::array<std::size_t, Order>, 3> indices{};
    /// @brief Separable factors indexed by axis, derivative order, and stencil slot.
    std::array<std::array<std::array<Real, Order>, MaxDerivative + 1>, 3> weights{};

    /** @brief Multiply the three axis factors for one mixed derivative and stencil point.
     * orders selects a derivative table per axis; x/y/z are stencil slots,
     * not wrapped grid indices. All slots must be below Order and each
     * derivative at most MaxDerivative. No bounds checks, source parity, or
     * coordinate scaling are applied here: those belong to map preparation
     * and the source/target traversal that consumes this reusable stencil.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE Real weight(const std::array<std::size_t, 3>& orders,
                                                   std::size_t                       x,
                                                   std::size_t                       y,
                                                   std::size_t z) const noexcept
    {
        return weights[0][orders[0]][x] * weights[1][orders[1]][y] * weights[2][orders[2]][z];
    }
};

/** @brief Build a differentiated fixed-order stencil without allocation.
 * DynamicBSplineInterpolation::visit can dispatch to this overload on the
 * host before launching a fixed-order device routine. Grid extents must have
 * been validated during plan preparation, and position must be finite.
 *
 * Positions are Cartesian. Wrapping and the odd-order half-grid shift match
 * ordinary B-spline assignment, so the zeroth-derivative weights use the same
 * stencil. Derivatives are with respect to dimensionless particle grid
 * coordinates; prepare_fractional supplies the Cartesian chain-rule factors.
 *
 * Lower-degree spline weights are saved during the ordinary recurrence, then
 * differentiated by exact backward differences. This avoids differentiating
 * every recurrence step for every requested order, while reusing polynomial
 * values across all derivative tables. Orders above the degree remain zero;
 * this low-level builder does not enforce the stronger continuity condition
 * checked by DifferentialMap::validate_spline_order during plan preparation.
 */
template <std::size_t                      MaxDerivative,
          std::size_t                      Order,
          std::floating_point              Real,
          libewald::detail::TensorArgument Position>
[[nodiscard]] LIBEWALD_HOST_DEVICE auto derivative_stencil(
    const BSplineMeshInterpolation<Order, Real>&,
    const PeriodicCell<Real>& cell,
    const GridShape&          grid,
    const Position&           position)
{
    static_assert(Position::rank == 1 && Position::size == 3);
    DerivativeStencil<Order, MaxDerivative, Real> result;
    const std::size_t                             extents[3]{grid.x, grid.y, grid.z};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const TensorView<const Real, 3> inverse_row(cell.inverse_lattice().data() + 3 * axis);
        Real                            fractional{};
        if constexpr (std::same_as<typename Position::value_type, Real>)
            fractional = tensor_dot(inverse_row, position);
        else
            // Preserve per-term conversion for mixed-precision positions.
            for (std::size_t column = 0; column < 3; ++column)
                fractional += inverse_row(column) * position(column);
        fractional -= std::floor(fractional);
        Real scaled = fractional * static_cast<Real>(extents[axis]);
        if constexpr (Order % 2 == 1) scaled += Real{0.5};
        const Real base_value = std::floor(scaled);
        auto       base       = static_cast<std::size_t>(base_value);
        if (base >= extents[axis]) base -= extents[axis];
        const Real offset = scaled - base_value;

        const std::size_t left  = ((Order - 1) / 2) % extents[axis];
        std::size_t       index = base >= left ? base - left : extents[axis] - (left - base);
        for (std::size_t p = 0; p < Order; ++p)
        {
            result.indices[axis][p] = index;
            if (++index == extents[axis]) index = 0;
        }

        auto& weights = result.weights[axis];
        weights[0][0] = Real{1};
        // The d-th derivative of B_Order is the d-th backward difference
        // of B_(Order-d). This is an exact spline identity, not a finite-step
        // approximation to a particle-position derivative.
        // Save the required lower-order weights while raising the degree,
        // then form those differences. Unlike differentiating every step of
        // the recurrence, this computes each lower-degree polynomial once.
        for (std::size_t n = 1; n <= Order; ++n)
        {
            if (n > 1)
            {
                const Real denominator = static_cast<Real>(n - 1);
                weights[0][n - 1]      = offset * weights[0][n - 2] / denominator;
                for (std::size_t reverse = 1; reverse <= n - 2; ++reverse)
                {
                    const std::size_t p = n - reverse - 1;
                    weights[0][p] = ((offset + static_cast<Real>(reverse)) * weights[0][p - 1] +
                                     (static_cast<Real>(n - reverse) - offset) * weights[0][p]) /
                                    denominator;
                }
                weights[0][0] = (Real{1} - offset) * weights[0][0] / denominator;
            }
            const std::size_t d = Order - n;
            if (d > 0 && d <= MaxDerivative)
                for (std::size_t p = 0; p < n; ++p) weights[d][p] = weights[0][p];
        }
        // Derivatives above the polynomial degree retain their initial zero.
        for (std::size_t d = 1; d <= MaxDerivative && d < Order; ++d)
            for (std::size_t step = 0; step < d; ++step)
            {
                for (std::size_t p = Order - d + step; p > 0; --p)
                    weights[d][p] = weights[d][p - 1] - weights[d][p];
                weights[d][0] = -weights[d][0];
            }
    }
    return result;
}

}  // namespace libewald::mesh
// Preserve the established application-facing names.
namespace libewald
{
using mesh::derivative_stencil;
using mesh::DerivativeStencil;
using mesh::differential_weight_sign;
using mesh::DifferentialMap;
using mesh::DifferentialSide;
using mesh::MeshDecomposition;
using mesh::prepare_fractional;
}  // namespace libewald
