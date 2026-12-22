#pragma once
/** @file ewald/mesh/dynamic_interpolation.hpp
 * @brief B-spline policy with order selected at preparation time.
 */
#include <libewald/ewald/mesh/interpolation.hpp>
namespace libewald::mesh
{
/** @brief Runtime selection of the existing B-spline stencils; usable on CPU and CUDA. */
// Only the interpolation policy dispatches on spline order. This avoids eight
// copies of every entire kernel/plan/executor specialization in the extension.
template <std::floating_point Real = double>
struct DynamicBSplineInterpolation
{
    /// @brief Scalar precision of coordinates and interpolation weights.
    using scalar_type = Real;
    /// @brief Select a B-spline order between one and eight.
    explicit DynamicBSplineInterpolation(std::size_t order = 4) : order_(order)
    {
        if (order < 1 || order > 8)
            throw std::invalid_argument("spline_order must be between 1 and 8");
    }
    /// @brief Return the selected spline order (degree plus one).
    [[nodiscard]] std::size_t order() const noexcept { return order_; }
    /// @brief Whether two policies assign and gather with the same spline order.
    bool operator==(const DynamicBSplineInterpolation&) const = default;

    /// @brief Identify the exact policy for optimized CPU gather dispatch.
    using dispatched_interpolation = DynamicBSplineInterpolation;

    /// @brief Apply a visitor to the selected fixed-order interpolation policy.
    template <class Visitor>
    LIBEWALD_HOST_DEVICE void visit(Visitor visitor) const
    {
        switch (order_)
        {
            case 1:
                visitor(BSplineMeshInterpolation<1, Real>{});
                break;
            case 2:
                visitor(BSplineMeshInterpolation<2, Real>{});
                break;
            case 3:
                visitor(BSplineMeshInterpolation<3, Real>{});
                break;
            case 4:
                visitor(BSplineMeshInterpolation<4, Real>{});
                break;
            case 5:
                visitor(BSplineMeshInterpolation<5, Real>{});
                break;
            case 6:
                visitor(BSplineMeshInterpolation<6, Real>{});
                break;
            case 7:
                visitor(BSplineMeshInterpolation<7, Real>{});
                break;
            case 8:
                visitor(BSplineMeshInterpolation<8, Real>{});
                break;
        }
    }

    /// @brief Visit periodic stencil points with their interpolation weights.
    template <class Position, class Visitor>
    LIBEWALD_HOST_DEVICE void for_each_point(const PeriodicCell<Real>& cell,
                                             GridShape                 grid,
                                             const Position&           position,
                                             Visitor                   visitor) const
    {
        switch (order_)
        {
            case 1:
                BSplineMeshInterpolation<1, Real>{}.for_each_point(cell, grid, position, visitor);
                break;
            case 2:
                BSplineMeshInterpolation<2, Real>{}.for_each_point(cell, grid, position, visitor);
                break;
            case 3:
                BSplineMeshInterpolation<3, Real>{}.for_each_point(cell, grid, position, visitor);
                break;
            case 4:
                BSplineMeshInterpolation<4, Real>{}.for_each_point(cell, grid, position, visitor);
                break;
            case 5:
                BSplineMeshInterpolation<5, Real>{}.for_each_point(cell, grid, position, visitor);
                break;
            case 6:
                BSplineMeshInterpolation<6, Real>{}.for_each_point(cell, grid, position, visitor);
                break;
            case 7:
                BSplineMeshInterpolation<7, Real>{}.for_each_point(cell, grid, position, visitor);
                break;
            case 8:
                BSplineMeshInterpolation<8, Real>{}.for_each_point(cell, grid, position, visitor);
                break;
        }
    }
    /// @brief Assignment window for reciprocal deconvolution at a grid frequency.
    LIBEWALD_HOST_DEVICE Real fourier_window(GridFrequency frequency, GridShape grid) const
    {
        switch (order_)
        {
            case 1:
                return BSplineMeshInterpolation<1, Real>{}.fourier_window(frequency, grid);
            case 2:
                return BSplineMeshInterpolation<2, Real>{}.fourier_window(frequency, grid);
            case 3:
                return BSplineMeshInterpolation<3, Real>{}.fourier_window(frequency, grid);
            case 4:
                return BSplineMeshInterpolation<4, Real>{}.fourier_window(frequency, grid);
            case 5:
                return BSplineMeshInterpolation<5, Real>{}.fourier_window(frequency, grid);
            case 6:
                return BSplineMeshInterpolation<6, Real>{}.fourier_window(frequency, grid);
            case 7:
                return BSplineMeshInterpolation<7, Real>{}.fourier_window(frequency, grid);
            case 8:
                return BSplineMeshInterpolation<8, Real>{}.fourier_window(frequency, grid);
        }
        return Real{0};
    }

   private:
    std::size_t order_;
};

}  // namespace libewald::mesh
// Preserve the established application-facing names.
namespace libewald
{
using mesh::DynamicBSplineInterpolation;
}  // namespace libewald
