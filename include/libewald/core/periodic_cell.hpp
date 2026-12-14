#pragma once

/**
 * @file core/periodic_cell.hpp
 * @brief Three-dimensional periodic simulation-cell geometry.
 */

#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/core/tensor.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <numbers>
#include <stdexcept>

namespace libewald
{

/**
 * @brief Geometry and coordinate transformations for a periodic cell.
 *
 * The columns of the lattice matrix ``A`` are the three real-space lattice
 * vectors. Fractional coordinates ``s`` and Cartesian coordinates ``r`` obey
 *
 * @f[
 *   \mathbf r = A\mathbf s.
 * @f]
 *
 * The reciprocal lattice matrix is
 *
 * @f[
 *   B = 2\pi (A^T)^{-1},
 * @f]
 *
 * with reciprocal lattice vectors stored as its columns. Consequently,
 *
 * @f[
 *   \mathbf b_i \mathbin{\cdot} \mathbf a_j = 2\pi\delta_{ij}.
 * @f]
 */
template <std::floating_point Real = double>
class PeriodicCell
{
   public:
    /// @brief Scalar used for cell geometry and coordinates.
    using scalar_type = Real;
    /// Three-dimensional matrix with Cartesian components along its rows.
    using matrix_type = Tensor<Real, 3, 3>;
    /// Three-dimensional Cartesian or fractional coordinate.
    using vector_type = Tensor<Real, 3>;

    /**
     * @brief Construct a periodic cell from three real-space lattice vectors.
     * @param lattice Matrix whose columns are the lattice vectors.
     * @throws std::invalid_argument If a component is non-finite, the matrix is
     * singular, or its inverse cannot be represented by finite values of the selected scalar type.
     */
    explicit PeriodicCell(const matrix_type& lattice) : lattice_(lattice)
    {
        if (!all_finite(lattice_))
        {
            throw std::invalid_argument("Periodic-cell lattice components must be finite");
        }

        const Real determinant = determinant_of(lattice_);
        if (!std::isfinite(determinant) || determinant == Real{0})
        {
            throw std::invalid_argument("Periodic-cell lattice matrix must be nonsingular");
        }

        volume_          = std::abs(determinant);
        inverse_lattice_ = inverse_of(lattice_, determinant);
        if (!all_finite(inverse_lattice_))
        {
            throw std::invalid_argument("Periodic-cell inverse must have finite components");
        }

        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                reciprocal_lattice_(row, column) =
                    Real{2} * std::numbers::pi_v<Real> * inverse_lattice_(column, row);
            }
        }
    }

    /// @brief Return the matrix whose columns are the real-space lattice vectors.
    /// @return Read-only reference to the cell's lattice matrix.
    [[nodiscard]] LIBEWALD_HOST_DEVICE const matrix_type& lattice() const noexcept
    {
        return lattice_;
    }

    /// @brief Return the inverse real-space lattice matrix.
    /// @return Read-only reference to ``A^{-1}``.
    [[nodiscard]] LIBEWALD_HOST_DEVICE const matrix_type& inverse_lattice() const noexcept
    {
        return inverse_lattice_;
    }

    /// @brief Return the matrix whose columns are the reciprocal lattice vectors.
    /// @return Read-only reference to ``2 * pi * inverse(transpose(A))``.
    [[nodiscard]] LIBEWALD_HOST_DEVICE const matrix_type& reciprocal_lattice() const noexcept
    {
        return reciprocal_lattice_;
    }

    /// @brief Return the positive cell volume.
    /// @return Absolute value of the lattice determinant.
    [[nodiscard]] LIBEWALD_HOST_DEVICE Real volume() const noexcept { return volume_; }

    /**
     * @brief Convert fractional coordinates to Cartesian coordinates.
     * @param fractional Coordinates in the lattice-vector basis.
     * @return ``lattice() * fractional``.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE vector_type
    fractional_to_cartesian(const vector_type& fractional) const noexcept
    {
        return transform(lattice_, fractional);
    }

    /**
     * @brief Convert Cartesian coordinates to fractional coordinates.
     * @param cartesian Coordinates in the Cartesian basis.
     * @return ``inverse_lattice() * cartesian``.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE vector_type
    cartesian_to_fractional(const vector_type& cartesian) const noexcept
    {
        return transform(inverse_lattice_, cartesian);
    }

   private:
    // These are always contiguous 3x3 matrix-vector products. Express their
    // fixed indices directly instead of passing an indirect contraction layout
    // through every periodic-image calculation. Preserve accumulation order.
    [[nodiscard]] LIBEWALD_HOST_DEVICE static vector_type transform(
        const matrix_type& matrix, const vector_type& vector) noexcept
    {
        vector_type result;
        for (std::size_t row = 0; row < 3; ++row)
        {
            result(row) += matrix(row, 0) * vector(0);
            result(row) += matrix(row, 1) * vector(1);
            result(row) += matrix(row, 2) * vector(2);
        }
        return result;
    }

    [[nodiscard]] static bool all_finite(const matrix_type& matrix) noexcept
    {
        for (std::size_t component = 0; component < matrix_type::size; ++component)
        {
            if (!std::isfinite(matrix.data()[component]))
            {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] static Real determinant_of(const matrix_type& matrix) noexcept
    {
        return matrix(0, 0) * (matrix(1, 1) * matrix(2, 2) - matrix(1, 2) * matrix(2, 1)) -
               matrix(0, 1) * (matrix(1, 0) * matrix(2, 2) - matrix(1, 2) * matrix(2, 0)) +
               matrix(0, 2) * (matrix(1, 0) * matrix(2, 1) - matrix(1, 1) * matrix(2, 0));
    }

    [[nodiscard]] static matrix_type inverse_of(const matrix_type& matrix,
                                                Real               determinant) noexcept
    {
        matrix_type result;
        result(0, 0) = (matrix(1, 1) * matrix(2, 2) - matrix(1, 2) * matrix(2, 1)) / determinant;
        result(0, 1) = (matrix(0, 2) * matrix(2, 1) - matrix(0, 1) * matrix(2, 2)) / determinant;
        result(0, 2) = (matrix(0, 1) * matrix(1, 2) - matrix(0, 2) * matrix(1, 1)) / determinant;
        result(1, 0) = (matrix(1, 2) * matrix(2, 0) - matrix(1, 0) * matrix(2, 2)) / determinant;
        result(1, 1) = (matrix(0, 0) * matrix(2, 2) - matrix(0, 2) * matrix(2, 0)) / determinant;
        result(1, 2) = (matrix(0, 2) * matrix(1, 0) - matrix(0, 0) * matrix(1, 2)) / determinant;
        result(2, 0) = (matrix(1, 0) * matrix(2, 1) - matrix(1, 1) * matrix(2, 0)) / determinant;
        result(2, 1) = (matrix(0, 1) * matrix(2, 0) - matrix(0, 0) * matrix(2, 1)) / determinant;
        result(2, 2) = (matrix(0, 0) * matrix(1, 1) - matrix(0, 1) * matrix(1, 0)) / determinant;
        return result;
    }

    matrix_type lattice_;
    matrix_type inverse_lattice_;
    matrix_type reciprocal_lattice_;
    Real        volume_ = Real{0};
};

/// @brief Infer cell precision from the lattice tensor.
template <std::floating_point Real>
PeriodicCell(const Tensor<Real, 3, 3>&) -> PeriodicCell<Real>;

}  // namespace libewald
